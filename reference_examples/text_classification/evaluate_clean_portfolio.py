"""Reevaluate a frozen main-clean LawBench run and compare routing selection rules."""

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import yaml
from adaptive_portfolio import observed_correct
from adaptive_portfolio_routing import (
    HarnessScorer, fingerprint, select_routing,
)
from adaptive_split import (
    aggregate, data_path, files_hash, read_json, read_predictions, run_lock, write_json,
)
from adaptive_split_backend import Backend, JEV_MODEL, JEV_SERVED_MODEL
import evaluate_portfolio_followup as followup


PROJECT = Path(__file__).resolve().parent
DEFAULT_SOURCE = PROJECT.parents[2] / "meta-harness-main-clean/reference_examples/text_classification"
DEFAULT_OUTPUT = PROJECT / "logs/lawbench-main-clean-reeval/main-clean-lawbench-01"


def prepare(source, source_run, output):
    """Freeze inputs without importing historical predictions."""
    run = source / "logs" / source_run
    records = [json.loads(line) for line in (run / "evolution_summary.jsonl").read_text(
        encoding="utf-8").splitlines() if line.strip()]
    names = sorted({entry["system"] for entry in records} | {"no_memory", "fewshot_all"})
    sources = files_hash(sorted((source / "agents").glob("*.py")))
    if any(f"{name}.py" not in sources for name in names):
        raise ValueError("A harness listed in the source run is missing its code.")
    config = yaml.safe_load((source / "config.yaml").read_text(encoding="utf-8"))
    model = "openrouter/openai/gpt-oss-120b"
    model_config = next(entry for entry in config["models"] if entry["model"] == model)
    settings = {
        "model": model, "api_base": model_config.get("api_base"), "seed": 42,
        "inner_loop": {key: config["inner_loop"][key] for key in
                       ("mode", "num_epochs", "batch_size", "temperature")},
        "jev_model": JEV_MODEL, "jev_served_model": JEV_SERVED_MODEL,
        "train_val_hashes": files_hash(data_path(split) for split in ("train", "val")),
    }
    if settings["inner_loop"]["mode"] != "offline" or settings["inner_loop"]["num_epochs"] != 1:
        raise ValueError("Expected the original offline one-epoch memory setup.")
    if config["benchmark"]["seeds"] != [42]:
        raise ValueError("Expected the original seed 42 setup.")
    for split in ("train", "val", "test"):
        if files_hash([source / "data/crime_prediction" / f"{split}.jsonl"]) != files_hash([data_path(split)]):
            raise ValueError(f"The source and current {split} files differ.")
    descriptions = {entry["system"]: entry.get("hypothesis", entry["system"]) for entry in records}
    state_files = {name: run / "LawBench" / name / "gpt-oss-120b/memory.json" for name in names}
    identity = {
        "source": str(source), "source_run": source_run, "names": names,
        "sources": sources, "settings": settings, "iteration": max(entry["iteration"] for entry in records),
        "descriptions": {name: descriptions.get(name, name) for name in names},
        "states": {name: files_hash([path])["memory.json"] if path.exists() else None
                   for name, path in state_files.items()},
        "data_hashes": files_hash(data_path(split) for split in ("train", "val", "test")),
    }
    followup.save_plan(output / "experiment.json", identity)
    for filename in sources:
        followup.copy_saved(source / "agents" / filename, output / "agents" / filename)
    if files_hash((output / "agents").glob("*.py")) != sources:
        raise ValueError("The archived harness code changed.")
    for name in names:
        job = output / "evaluations" / name
        followup.save_plan(job / "identity.json", {"settings": settings, "sources": sources})
        if identity["states"][name] is not None and not (job / "trained.json").exists():
            state = state_files[name].read_text(encoding="utf-8")
            # A saved memory is a JSON-encoded state string consumed by set_state.
            write_json(job / "trained.json", {"state": state, "usage": {}})
    return identity


def pool_plan(output, experiment):
    settings = experiment["settings"]
    predictions = {name: read_predictions(output / "evaluations" / name, "val")
                   for name in experiment["names"]}
    ids = set(map(str, range(1, 51)))
    if any(rows.keys() != ids for rows in predictions.values()):
        raise ValueError("Complete all harness validation evaluations first.")
    scores = {name: aggregate(rows) for name, rows in predictions.items()}
    if any(score["memory_context_chars"] is None for score in scores.values()):
        raise ValueError("A validation result lacks context length.")
    frontier = sorted(
        (name for name, score in scores.items() if not any(
            other["correct"] >= score["correct"]
            and other["memory_context_chars"] <= score["memory_context_chars"]
            and (other["correct"] > score["correct"]
                 or other["memory_context_chars"] < score["memory_context_chars"])
            for other in scores.values())),
        key=lambda name: (-scores[name]["correct"], scores[name]["memory_context_chars"], name),
    )
    hits = {name: observed_correct(rows) for name, rows in predictions.items()}
    covered = set().union(*(hits[name] for name in frontier))
    frontier_oracle = len(covered)
    target = set().union(*hits.values())
    contributors = []
    while covered != target:
        name = min(hits, key=lambda name: (-len(hits[name] - covered), name))
        contributors.append({"name": name, "additional_val_rows": sorted(hits[name] - covered, key=int)})
        covered.update(hits[name])
    names = frontier + [entry["name"] for entry in contributors]
    descriptions = experiment["descriptions"]
    candidates = followup.archived_candidates(output, settings, names, descriptions)
    plan = {"iteration": experiment["iteration"], "settings": settings, "names": names,
            "frontier": frontier, "contributors": contributors, "candidates": candidates,
            "frontier_val_oracle": frontier_oracle, "pool_val_oracle": len(target)}
    followup.save_plan(output / "pool.json", plan)
    write_json(output / "frontier_val.json", {
        "_pareto": [{"system": name, **scores[name]} for name in frontier]})
    write_json(output / "val_summary.json", {
        "scores": scores, "frontier": frontier, "contributors": contributors,
        "frontier_oracle": frontier_oracle, "pool_oracle": len(target),
    })
    print(f"Frontier {len(frontier)}; oracle contributors {len(contributors)}; "
          f"val oracle {frontier_oracle} -> {len(target)}/50", flush=True)
    return plan, {name: predictions[name] for name in names}


def validation_routing(output, backend, plan, predictions):
    descriptions = {name: plan["candidates"][name]["description"] for name in plan["names"]}
    domains = {name: set(rows) for name, rows in predictions.items()}
    identity = fingerprint([plan, predictions])
    for prefer in (False, True):
        selected = select_routing(
            output, backend, plan["settings"], plan["iteration"], prefer_improvement=prefer,
            evidence=(predictions, descriptions, domains, identity),
            scorer=HarnessScorer(output, backend, plan["settings"], "val", predictions,
                                 descriptions, f"clean-val-{prefer}"),
        )
        test_plan = {**plan, "names": selected["accepted"], "selection": selected}
        suffix = "prefer-improvement" if prefer else "strict"
        destination = output / "followup" / f"{plan['iteration']:06d}-routing-test-{suffix}"
        followup.save_plan(destination / "plan.json", test_plan)
        followup.routing_test(output, destination, backend, test_plan, predictions, descriptions)


def execute(output, experiment, action):
    backend = Backend([], 0)
    if action in ("all", "val"):
        for name in experiment["names"]:
            result = backend.evaluate(output, name, "val", list(map(str, range(1, 51))),
                                      experiment["settings"], "search")
            print(f"{name}: {aggregate(result)['correct']}/50", flush=True)
    plan, predictions = pool_plan(output, experiment)
    if action in ("all", "pool-test"):
        destination = output / "followup" / f"{plan['iteration']:06d}-frontier-test-core"
        followup.save_plan(destination / "plan.json", plan)
        followup.frontier_test(output, destination, backend, plan)
    if action in ("all", "routing-test"):
        validation_routing(output, backend, plan, predictions)
    if action in ("all", "holdout-route", "holdout-test"):
        destination = output / "followup" / f"{plan['iteration']:06d}-holdout-42-core"
        raw, train_ids, val_ids = followup.held_out_rows(42)
        held_plan = {**plan, "train_source_rows": train_ids, "val_source_rows": val_ids, "val_seed": 42}
        followup.save_plan(destination / "plan.json", held_plan)
        if action in ("all", "holdout-route"):
            train, val = followup.materialize_split(destination, raw, train_ids, val_ids)
            followup.holdout_route(output, destination, backend, held_plan, train, val)
        if action in ("all", "holdout-test"):
            for prefer in (False, True):
                followup.holdout_test(output, destination, backend, held_plan, prefer_improvement=prefer)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("all", "val", "pool-test", "routing-test",
                                          "holdout-route", "holdout-test"))
    parser.add_argument("--source-project", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--source-run", default="lawbench-all-01")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        output = args.output.resolve()
        with run_lock(output):
            experiment = prepare(args.source_project.resolve(), args.source_run, output)
            print(f"Frozen {len(experiment['names'])} harnesses; "
                  f"{sum(state is None for state in experiment['states'].values())} need memory rebuilding.\n"
                  f"Output: {output}", flush=True)
            if not args.dry_run:
                execute(output, experiment, args.action)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
