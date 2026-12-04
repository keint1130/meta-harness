"""Fill missing LawBench val predictions and reroute without changing a frozen run."""

import argparse
import os
import shutil
import subprocess
from uuid import uuid4

from adaptive_portfolio import observed_correct, validation_ids
from adaptive_portfolio_routing import select_routing, selection_path, validation_evidence
from adaptive_split import (
    BASELINE_FILES, InvalidHarness, data_path, extended_path, files_hash, history, read_json,
    run_lock, run_path, write_json,
)
from adaptive_split_backend import Backend


def missing_predictions(folder, iteration):
    rounds = [snapshot for snapshot in history(folder) if snapshot["iteration"] <= iteration]
    if not rounds or rounds[-1]["iteration"] != iteration:
        raise ValueError(f"No completed iteration {iteration}.")
    available = set(BASELINE_FILES)
    jobs = []
    for snapshot in rounds:
        available.update(f"{candidate['name']}.py" for candidate in snapshot["candidates"])
        for candidate in snapshot["candidates"]:
            name = candidate["name"]
            job = folder / "evaluations" / name
            saved = {path.stem for path in (job / "val").glob("*.json")}
            missing = [row for row in validation_ids() if row not in saved]
            recorded = set(candidate.get("evaluated_rows", validation_ids())) if "correct" in candidate else set()
            extra = [row for row in validation_ids() if row not in recorded]
            if missing or extra:
                jobs.append({"name": name, "iteration": snapshot["iteration"], "missing": missing,
                             "extra": extra,
                             "trained": (job / "trained.json").exists(), "sources": sorted(available)})
    return rounds[-1], jobs


def copy_saved(source, destination):
    source = extended_path(source)
    destination = extended_path(destination)
    if destination.exists():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{uuid4().hex[:16]}.tmp")
    try:
        shutil.copyfile(source, temporary)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def supplement_predictions(folder, output, backend, settings, jobs):
    additional = {}
    failures = {}
    for entry in jobs:
        name = entry["name"]
        source = folder / "evaluations" / name
        job = output / "evaluations" / name
        identity_path = source / "identity.json"
        if identity_path.exists():
            identity = read_json(identity_path)
        else:
            if entry["trained"]:
                raise ValueError(f"The saved training state has no source identity for {name}.")
            identity = {"sources": files_hash(folder / "agents" / name for name in entry["sources"]),
                        "settings": settings}
        for filename in identity["sources"]:
            copy_saved(folder / "agents" / filename, output / "agents" / filename)
        if not (job / "identity.json").exists():
            write_json(job / "identity.json", identity)
        if entry["trained"]:
            copy_saved(source / "trained.json", job / "trained.json")
        for path in (source / "val").glob("*.json"):
            copy_saved(path, job / "val" / path.name)
        try:
            rows = backend.evaluate(output, name, "val", validation_ids(), settings, "search")
        except InvalidHarness as exc:
            failures[name] = str(exc)
            print(f"  {name}: invalid harness ({exc})", flush=True)
            continue
        additional[name] = {row: rows[row] for row in entry["extra"]}
        print(f"  {name}: {len(rows)}/50 evaluated, {len(observed_correct(rows))}/50 correct", flush=True)
    return additional, failures


def copy_routing_cache(folder, output):
    for dirname, pattern in (("embeddings/val", "*.npz"), ("router/portfolio/selection/val", "*/*.json")):
        source = folder / dirname
        for path in source.glob(pattern):
            copy_saved(path, output / dirname / path.relative_to(source))


def run_supplement(folder, output, iteration, settings, snapshot, jobs):
    before = read_json(selection_path(folder, iteration))
    if before["status"] != "complete":
        raise ValueError("Complete routing selection for the source checkpoint first.")
    scope = {"iteration": iteration, "settings": settings, "jobs": jobs,
             "source_selection_evidence": before["evidence_hash"]}
    plan = output / "plan.json"
    if plan.exists() and read_json(plan) != scope:
        raise ValueError("The supplemental evaluation inputs changed.")
    write_json(plan, scope)
    backend = Backend([], 0)
    additional, failures = supplement_predictions(folder, output, backend, settings, jobs)
    evidence = validation_evidence(folder, iteration, supplemental=additional)
    predictions = evidence[0]
    observed_before = {
        row for name, rows in predictions.items() for row in observed_correct(rows)
        if row not in additional.get(name, {})
    }
    observed_after = set().union(*(observed_correct(rows) for rows in predictions.values()))
    if not failures and any(len(rows) != len(validation_ids()) for rows in predictions.values()):
        raise ValueError("At least one candidate still lacks full validation predictions.")
    summary_path = output / "summary.json"
    summary = {
        "status": "validation_complete", "iteration": iteration, "failed_harnesses": failures,
        "before": {"best_single": snapshot["best_single"]["correct"], "observed_oracle": len(observed_before),
                   "routed_correct": before["validation"]["correct"], "selected": before["accepted"]},
        "after": {"best_single": max(len(observed_correct(rows)) for rows in predictions.values()),
                  "observed_oracle": len(observed_after), "additionally_covered_rows":
                  sorted(observed_after - observed_before, key=int)},
        "supplemented_harnesses": [
            {"name": name, "added_rows": len(rows), "new_correct": len(observed_correct(rows)),
             "full_correct": len(observed_correct(predictions[name]))}
            for name, rows in additional.items()
        ],
    }
    write_json(summary_path, summary)
    print(f"Val oracle: {len(observed_before)}/50 -> {len(observed_after)}/50", flush=True)
    copy_routing_cache(folder, output)
    result = select_routing(output, backend, settings, iteration, evidence=evidence)
    validation = result["validation"]
    baseline_validation = before["validation"]
    new_hits, old_hits = set(validation["correct_rows"]), set(baseline_validation["correct_rows"])
    summary["after"].update(routed_correct=validation["correct"],
                            routed_oracle=result["observed_oracle_correct"], selected=result["accepted"],
                            jev_usage=result["jev_usage"],
                            changed_assignments=sum(name != baseline_validation["assignments"][row]
                                                    for row, name in validation["assignments"].items()),
                            rescued_vs_original=len(new_hits - old_hits), lost_vs_original=len(old_hits - new_hits))
    summary["status"] = "complete_with_failures" if failures else "complete"
    write_json(summary_path, summary)
    print(f"Val routing: {summary['before']['routed_correct']}/50 -> {result['validation']['correct']}/50")
    print(f"Saved {summary_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--at-iteration", required=True, type=int)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        folder = run_path(args.run_name)
        run = read_json(folder / "run.json")
        if run["mode"] != "portfolio":
            raise ValueError("Select a LawBench adaptive portfolio run.")
        settings = run["settings"]
        if settings["train_val_hashes"] != files_hash(data_path(split) for split in ("train", "val")):
            raise ValueError("The frozen train or validation file changed.")
        snapshot, jobs = missing_predictions(folder, args.at_iteration)
        output = folder / "supplemental_val" / f"{args.at_iteration:06d}"
        print(f"{len(jobs)} harnesses, {sum(len(job['missing']) for job in jobs)} original missing predictions "
              f"and {sum(not job['trained'] for job in jobs)} new training jobs.")
        if args.dry_run:
            for job in jobs:
                print(f"  {job['name']}: {len(job['missing'])} missing")
            return
        if not os.environ.get("OPENROUTER_API_KEY"):
            raise RuntimeError("Set OPENROUTER_API_KEY before running the supplemental evaluation.")
        with run_lock(output):
            run_supplement(folder, output, args.at_iteration, settings, snapshot, jobs)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
