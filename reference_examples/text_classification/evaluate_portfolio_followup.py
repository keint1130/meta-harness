"""LawBench portfolio diagnostics on a frozen candidate pool."""

import argparse
import hashlib
import json
import random
import subprocess
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path

from adaptive_portfolio import observed_correct
from adaptive_portfolio_routing import (
    BGE_MAX_LENGTH, BGE_MODEL, BGE_REVISION, ROUTING_INSTRUCTIONS, ROUTING_POLICY, ROUTING_TASK,
    HarnessScorer, fingerprint, print_routing_counts, routing_counts, routing_order, select_routing,
    selection_path, selection_with_routing_counts, validation_evidence,
)
from adaptive_split import (
    SIZES, aggregate, atomic_text, data_path, extended_path, files_hash, history, read_json, read_predictions,
    run_lock, run_path, write_json,
)
from adaptive_split_backend import Backend
from data import get_evaluator
from supplement_portfolio_val import copy_saved


def candidate_plan(folder, iteration, include_winner):
    if history(folder)[-1]["iteration"] != iteration:
        raise ValueError("Use the completed iteration that the run's validation frontier represents.")
    settings = read_json(folder / "run.json")["settings"]
    if settings["train_val_hashes"] != files_hash(data_path(split) for split in ("train", "val")):
        raise ValueError("The source train or validation file changed.")
    frontier = [item["system"] for item in read_json(folder / "frontier_val.json")["_pareto"]]
    supplemental = folder / "supplemental_val" / f"{iteration:06d}"
    extension = {}
    if (supplemental / "summary.json").exists():
        summary = read_json(supplemental / "summary.json")
        for item in summary["supplemented_harnesses"]:
            name = item["name"]
            extension[name] = read_predictions(supplemental / "evaluations" / name, "val")
    predictions, descriptions, _, evidence = validation_evidence(folder, iteration, supplemental=extension)
    truth = {name: observed_correct(rows) for name, rows in predictions.items()}
    coverage = set().union(*(truth[name] for name in frontier))
    target = set().union(*truth.values())
    contributors = []
    first = {name: rank for rank, name in enumerate(truth)}
    discovered = {candidate["name"]: set(candidate.get("newly_covered_rows", []))
                  for snapshot in history(folder) for candidate in snapshot["candidates"]}
    while coverage != target:
        name = min(truth, key=lambda n: (-len(truth[n] - coverage),
                                         -len(discovered[n] - coverage), first[n], n))
        new = truth[name] - coverage
        contributors.append({"name": name, "additional_val_rows": sorted(new, key=int)})
        coverage.update(new)
    names = frontier + [item["name"] for item in contributors]
    if include_winner:
        if not extension or summary["status"] != "complete":
            raise ValueError("The supplemental selection must be complete before including its winner.")
        names = list(dict.fromkeys([*names, *summary["after"]["selected"]]))

    candidates = archived_candidates(folder, settings, names, descriptions, supplemental, extension)
    return {"iteration": iteration, "settings": settings, "selection_evidence": evidence,
            "frontier": frontier, "contributors": contributors, "names": names, "candidates": candidates,
            "frontier_val_oracle": len(set().union(*(truth[name] for name in frontier))),
            "pool_val_oracle": len(set().union(*(truth[name] for name in names)))}


def archived_candidates(folder, settings, names, descriptions, supplemental=None, extension=()):
    candidates = {}
    archived_sources = files_hash((folder / "agents").glob("*.py"))
    for name in names:
        root = supplemental if name in extension else folder
        job = root / "evaluations" / name
        identity = read_json(job / "identity.json")
        actual_sources = {filename: archived_sources.get(filename) for filename in identity["sources"]}
        if identity["settings"] != settings or actual_sources != identity["sources"]:
            raise ValueError(f"Archived harness identity changed for {name}.")
        candidates[name] = {
            "job": str(job), "identity": identity, "description": descriptions[name],
            "training_hash": files_hash([job / "trained.json"])["trained.json"],
        }
    return candidates


def read_rows(path):
    return [json.loads(line) for line in extended_path(path).read_text(encoding="utf-8").splitlines()]


def randomized_ids(path, seed):
    rows = read_rows(path)
    random.Random(seed).shuffle(rows)
    return {str(i): row for i, row in enumerate(rows, 1)}


def held_out_rows(seed):
    rows = read_rows(data_path("train"))
    if len(rows) != SIZES["train"] or SIZES["val"] >= len(rows):
        raise ValueError("Unexpected LawBench train size for the holdout experiment.")
    held = set(random.Random(seed).sample(range(1, len(rows) + 1), SIZES["val"]))
    train_ids = [i for i in range(1, len(rows) + 1) if i not in held]
    val_ids = sorted(held)
    key = lambda row: " ".join(row["question"].split())
    known = {key(rows[i - 1]) for i in train_ids} | {key(row) for row in read_rows(data_path("val"))}
    if any(key(rows[i - 1]) in known for i in val_ids):
        raise ValueError("A new val question also appears in the retained train or search split.")
    return rows, train_ids, val_ids


def save_plan(path, plan, *, test_routing_counts=None):
    saved = read_json(path) if path.exists() else None
    frozen = saved.copy() if saved is not None else None
    if "selection" in plan:
        plan = {**plan, "selection": selection_with_routing_counts(plan["selection"])}
        if frozen is not None and "selection" in frozen:
            frozen["selection"] = selection_with_routing_counts(frozen["selection"])
            saved_counts = frozen.pop("test_routing_counts", None)
            if saved_counts is not None:
                if test_routing_counts is not None and test_routing_counts != saved_counts:
                    raise ValueError(f"Test routing counts changed for {path.parent.name}.")
                test_routing_counts = saved_counts
    if frozen is not None and frozen != plan:
        raise ValueError(f"Frozen inputs changed for {path.parent.name}.")
    if test_routing_counts is not None:
        plan = {**plan, "test_routing_counts": test_routing_counts}
    if saved != plan:
        write_json(path, plan)


def materialize_split(output, rows, train_ids, val_ids):
    train, val = output / "data" / "train.jsonl", output / "data" / "val.jsonl"
    for path, ids in ((train, train_ids), (val, val_ids)):
        contents = "".join(json.dumps(rows[i - 1], ensure_ascii=False) + "\n" for i in ids)
        digest = hashlib.sha256(contents.encode("utf-8")).hexdigest()
        if path.exists() and files_hash([path])[path.name] != digest:
            raise ValueError(f"Frozen split file changed: {path}")
        if not path.exists():
            atomic_text(path, contents)
    return train, val


def sources_for(folder, plan, name):
    return [folder / "agents" / filename for filename in plan["candidates"][name]["identity"]["sources"]]


def train_memory(folder, output, backend, plan, name, train):
    job = extended_path(output / "memory" / name)
    path = job / "trained.json"
    if not path.exists():
        job.mkdir(parents=True, exist_ok=True)
        backend.run_worker(job, sources_for(folder, plan, name), {
            "name": name, "split": "val", "rows": [], "phase": "train",
            "settings": plan["settings"], "train_only": True, "train_size": len(plan["train_source_rows"]),
        }, sources={"train": train})
    return path


def evaluate_rows(folder, output, backend, plan, name, role, data, rows, ids, memory, *, reuse=()):
    job = extended_path(output / role / "evaluations" / name)
    job.mkdir(parents=True, exist_ok=True)
    copy_saved(memory, job / "trained.json")
    if files_hash([job / "trained.json"]) != files_hash([memory]):
        raise ValueError(f"The evaluation memory changed for {name} ({role}).")
    for row in ids:
        destination = job / "test" / f"{row}.json"
        if destination.exists():
            continue
        for directory in reuse:
            path = extended_path(directory / destination.name)
            if path.exists():
                saved = read_json(path)
                if {"target", "was_correct", "metrics"} & saved.keys():
                    raise ValueError(f"Cached prediction for {name} is not blinded.")
                copy_saved(path, destination)
                break
    saved = read_predictions(job, "test")
    missing = [row for row in ids if row not in saved]
    if missing:
        backend.run_worker(job, sources_for(folder, plan, name), {
            "name": name, "split": "test", "evaluation_size": len(rows),
            "rows": missing, "phase": role, "settings": plan["settings"],
        }, sources={"test": data})
        saved = read_predictions(job, "test")
    evaluator = get_evaluator("LawBench")
    graded = {}
    for row in ids:
        target = rows[row]["answer"].split("罪名:")[-1].strip()
        graded[row] = {**saved[row], "target": target, **evaluator(saved[row]["prediction"], target)}
        write_json(output / role / "predictions" / name / f"{row}.json", graded[row])
    print(f"  {role} {name}: {len(observed_correct(graded))}/{len(ids)}", flush=True)
    return graded


def test_rows(folder, output, settings):
    test = data_path("test")
    current = files_hash([test])
    frozen = folder / "finalized.json"
    if frozen.exists() and read_json(frozen).get("test_hash", current) != current:
        raise ValueError("The test data differs from the original frozen run.")
    save_plan(output / "test-data.json", current)
    return test, randomized_ids(test, settings["seed"])


def frontier_test(folder, output, backend, plan):
    test, rows = test_rows(folder, output, plan["settings"])
    results = {}
    for name in plan["names"]:
        job = folder / "evaluations" / name
        memory = plan["candidates"][name]["job"]
        results[name] = evaluate_rows(folder, output, backend, plan, name, "test", test, rows, list(rows),
                                      Path(memory) / "trained.json", reuse=[job / "test"])
    correct_sets = {name: observed_correct(predictions) for name, predictions in results.items()}
    write_json(output / "summary.json", {
        "test_total": len(rows), "test_scores": {name: aggregate(predictions) for name, predictions in results.items()},
        "frontier_oracle": len(set().union(*(correct_sets[name] for name in plan["frontier"]))),
        "pool_oracle": len(set().union(*correct_sets.values())),
    })
    print(f"Saved test scores and oracles to {output / 'summary.json'}")


def routing_test_plan(folder, iteration, *, prefer_improvement=False, backend=None):
    selected_path = selection_path(folder, iteration, prefer_improvement=prefer_improvement)
    settings = read_json(folder / "run.json")["settings"]
    if settings["train_val_hashes"] != files_hash(data_path(split) for split in ("train", "val")):
        raise ValueError("The source train or validation file changed.")
    predictions, descriptions, domains, evidence = validation_evidence(folder, iteration)
    if prefer_improvement and backend is not None:
        selected = select_routing(folder, backend, settings, iteration, prefer_improvement=True,
                                  evidence=(predictions, descriptions, domains, evidence))
    else:
        if not selected_path.exists():
            raise ValueError("Run --select-routing at the requested iteration before routing-test.")
        selected = read_json(selected_path)
    if selected["status"] != "complete" or selected["iteration"] != iteration:
        raise ValueError("Finish routing selection at the requested iteration before routing-test.")
    if evidence != selected["evidence_hash"]:
        raise ValueError("Validation evidence or the Jev prompt changed after routing selection.")
    names = selected["accepted"]
    return {"iteration": iteration, "settings": settings, "names": names, "selection": selected,
            "candidates": archived_candidates(folder, settings, names, descriptions)}, predictions, descriptions


def routing_test_caches(folder, plan, name, test):
    candidate = plan["candidates"][name]
    test_hash = files_hash([test])
    for experiment in ("frontier-test-core", "frontier-test-with-winner", "routing-test"):
        source = folder / "followup" / f"{plan['iteration']:06d}-{experiment}"
        if not (source / "plan.json").exists() or not (source / "test-data.json").exists():
            continue
        frozen = read_json(source / "plan.json")
        job = extended_path(source / "test" / "evaluations" / name)
        memory = job / "trained.json"
        if (frozen["settings"] == plan["settings"]
                and read_json(source / "test-data.json") == test_hash
                and frozen["candidates"].get(name) == candidate
                and memory.exists()
                and files_hash([memory])["trained.json"] == candidate["training_hash"]):
            yield job / "test"
    yield Path(candidate["job"]) / "test"


def routing_test(folder, output, backend, plan, predictions, descriptions):
    settings = plan["settings"]
    names = plan["names"]
    anchor = plan["selection"]["anchor"]
    test, rows = test_rows(folder, output, settings)
    origin = f"routing-followup-test-{plan['iteration']}"
    if output.name.endswith("-prefer-improvement"):
        origin += "-prefer-improvement"
    scorer = HarnessScorer(folder, backend, settings, "test", predictions, descriptions,
                           origin)
    ranked = routing_order(names, rows, scorer)
    assignments = {row: order[0] for row, order in ranked.items()}
    counts = routing_counts(assignments, names)
    save_plan(output / "plan.json", plan, test_routing_counts=counts)
    print_routing_counts(counts)
    groups = defaultdict(list)
    for row, name in assignments.items():
        groups[name].append(row)

    evaluated = {}
    for name in names:
        ids = list(rows) if name == anchor else groups[name]
        evaluated[name] = evaluate_rows(
            folder, output, backend, plan, name, "test", test, rows, ids,
            Path(plan["candidates"][name]["job"]) / "trained.json",
            reuse=tuple(routing_test_caches(folder, plan, name, test)),
        ) if ids else {}
    single = evaluated[anchor]
    routed = {row: evaluated[name][row] for row, name in assignments.items()}
    single_correct, routed_correct = observed_correct(single), observed_correct(routed)
    summary = {"iteration": plan["iteration"], "selected": names, "anchor_name": anchor,
               "anchor": aggregate(single), "routed": aggregate(routed), "assignments": assignments,
               "routing_counts": counts,
               "rescued": sorted(routed_correct - single_correct, key=int),
               "lost": sorted(single_correct - routed_correct, key=int),
               "by_harness": {name: aggregate({row: routed[row] for row in groups[name]}) for name in names},
               "jev_usage": scorer.usage()}
    write_json(output / "test_summary.json", summary)
    print(f"Anchor: {len(single_correct)}/{len(rows)}; routed: {len(routed_correct)}/{len(rows)}")
    print(f"Saved test scores to {output / 'test_summary.json'}")


class HoldoutScorer(HarnessScorer):
    def __init__(self, folder, backend, settings, split, predictions, descriptions, reference, targets):
        super().__init__(folder, backend, settings, split, predictions, descriptions, f"train-holdout-{split}")
        self.reference = reference
        self.targets = targets

    def question_sets(self):
        return self.reference, self.targets


def question_items(rows):
    return {row: {"question": item["question"], "instruction": item.get("instruction", "")} for row, item in rows.items()}


def holdout_routing_identity(plan, search_results, val_results):
    return fingerprint([plan, search_results, val_results, BGE_MODEL, BGE_REVISION, BGE_MAX_LENGTH,
                        ROUTING_TASK, ROUTING_POLICY, ROUTING_INSTRUCTIONS])


def holdout_route(folder, output, backend, plan, train, val):
    settings = plan["settings"]
    search = data_path("val")
    search_rows = randomized_ids(search, settings["seed"])
    val_rows = randomized_ids(val, settings["seed"])
    search_results, val_results = {}, {}
    for name in plan["names"]:
        memory = train_memory(folder, output, backend, plan, name, train)
        search_results[name] = evaluate_rows(folder, output, backend, plan, name, "search", search, search_rows,
                                             list(search_rows), memory)
        val_results[name] = evaluate_rows(folder, output, backend, plan, name, "val", val, val_rows,
                                           list(val_rows), memory)
    descriptions = {name: plan["candidates"][name]["description"] for name in plan["names"]}
    domains = {name: set(val_rows) for name in plan["names"]}
    routing_identity = holdout_routing_identity(plan, search_results, val_results)
    save_plan(output / "routing-inputs.json", {
        "evidence_hash": routing_identity,
        "search_evidence": {name: fingerprint(results) for name, results in search_results.items()},
        "trained_hashes": {name: files_hash([output / "memory" / name / "trained.json"])["trained.json"]
                           for name in plan["names"]},
    })
    scorer = HoldoutScorer(output, backend, settings, "val", search_results, descriptions,
                           question_items(search_rows), question_items(val_rows))
    selected = select_routing(output, backend, settings, plan["iteration"],
                              evidence=(val_results, descriptions, domains, routing_identity), scorer=scorer)
    counts = routing_counts(selected["validation"]["assignments"], selected["accepted"])
    write_json(output / "summary.json", {
        "val_total": len(val_rows), "val_scores": {name: aggregate(rows) for name, rows in val_results.items()},
        "val_pool_oracle": len(set().union(*(observed_correct(rows) for rows in val_results.values()))),
        "selected": selected["accepted"], "val_routed": selected["validation"]["correct"],
        "routing_counts": counts,
        "val_selected_oracle": selected["observed_oracle_correct"],
    })
    print(f"Selected {', '.join(selected['accepted'])} on the new val split.")
    print_routing_counts(counts)


def select_improvement_first_holdout(output, backend, plan, recorded_inputs):
    names, settings = plan["names"], plan["settings"]
    search_rows = randomized_ids(data_path("val"), settings["seed"])
    val_file = output / "data" / "val.jsonl"
    original_train = read_rows(data_path("train"))
    if read_rows(val_file) != [original_train[row - 1] for row in plan["val_source_rows"]]:
        raise ValueError("The saved holdout validation split differs from the frozen plan.")
    val_rows = randomized_ids(val_file, settings["seed"])
    search, val = (
        {name: read_predictions(output / role / "predictions", name) for name in names}
        for role in ("search", "val")
    )
    identity = holdout_routing_identity(plan, search, val)
    if (identity != recorded_inputs["evidence_hash"]
            or any(search[name].keys() != search_rows.keys() or val[name].keys() != val_rows.keys()
                   for name in names)):
        raise ValueError("Saved holdout evidence changed or is incomplete. Complete holdout-route first.")
    descriptions = {name: plan["candidates"][name]["description"] for name in names}
    domains = {name: set(val_rows) for name in names}
    scorer = HoldoutScorer(output, backend, settings, "val", search, descriptions,
                           question_items(search_rows), question_items(val_rows))
    return select_routing(output, backend, settings, plan["iteration"], prefer_improvement=True,
                          evidence=(val, descriptions, domains, identity), scorer=scorer)


def holdout_test(folder, output, backend, plan, *, prefer_improvement=False):
    source = output
    selection = selection_path(source, plan["iteration"])
    if not selection.exists():
        raise ValueError("Complete holdout-route before testing its selected configuration.")
    selected = read_json(selection)
    if selected["status"] != "complete":
        raise ValueError("Complete holdout-route before testing its selected configuration.")
    recorded_inputs = read_json(source / "routing-inputs.json")
    if prefer_improvement:
        selected = select_improvement_first_holdout(source, backend, plan, recorded_inputs)
        output = source / "prefer-improvement"
    settings = plan["settings"]
    names = selected["accepted"]
    anchor = selected["anchor"]
    evidence = {name: read_predictions(source / "search" / "predictions", name) for name in names}
    memories = {name: source / "memory" / name / "trained.json" for name in names}
    trained_hashes = {name: files_hash([memory])["trained.json"] for name, memory in memories.items()}
    if (recorded_inputs["evidence_hash"] != selected["evidence_hash"]
            or any(recorded_inputs["search_evidence"][name] != fingerprint(evidence[name])
                   or recorded_inputs["trained_hashes"][name] != trained_hashes[name] for name in names)):
        raise ValueError("The rebuilt memory or Jev reference evidence differs from validation selection.")
    frozen_path = output / "frozen_test_selection.json"
    frozen_plan = {
        "selection": selected, "search_evidence": fingerprint(evidence),
        "trained_hashes": trained_hashes,
    }
    save_plan(frozen_path, frozen_plan)
    print(f"Selected {', '.join(names)} on the new val split.", flush=True)
    test, rows = test_rows(folder, output, settings)
    descriptions = {name: plan["candidates"][name]["description"] for name in names}
    scorer = HoldoutScorer(source, backend, settings, "test", evidence, descriptions,
                           question_items(randomized_ids(data_path("val"), settings["seed"])), question_items(rows))
    ranked = routing_order(names, rows, scorer)
    assignments = {row: order[0] for row, order in ranked.items()}
    counts = routing_counts(assignments, names)
    save_plan(frozen_path, frozen_plan, test_routing_counts=counts)
    print_routing_counts(counts)
    groups = defaultdict(list)
    for row, name in assignments.items():
        groups[name].append(row)
    cached_test_data = source / "test-data.json"
    reuse_strict = (prefer_improvement and cached_test_data.exists()
                    and read_json(cached_test_data) == files_hash([test]))
    if reuse_strict:
        reuse = {}
        for name in names:
            job = extended_path(source / "test" / "evaluations" / name)
            memory = job / "trained.json"
            reuse[name] = [job / "test"] if (memory.exists() and files_hash([memory])["trained.json"]
                                             == trained_hashes[name]) else []
    else:
        reuse = dict.fromkeys(names, ())
    single = evaluate_rows(folder, output, backend, plan, anchor, "test", test, rows, list(rows), memories[anchor],
                           reuse=reuse[anchor])
    routed = {}
    for name, ids in groups.items():
        scored = (single if name == anchor else
                  evaluate_rows(folder, output, backend, plan, name, "test", test, rows, ids, memories[name],
                                reuse=reuse[name]))
        routed.update({row: scored[row] for row in ids})
    write_json(output / "test_summary.json", {"selected": names, "anchor": aggregate(single),
                                             "routed": aggregate(routed), "assignments": assignments,
                                             "routing_counts": counts})
    print(f"Saved test scores to {output / 'test_summary.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("frontier-test", "routing-test", "holdout-route", "holdout-test"))
    parser.add_argument("--run-name", default="law-portfolio-1")
    parser.add_argument("--at-iteration", type=int, default=20)
    parser.add_argument("--val-seed", type=int, default=42)
    parser.add_argument("--include-supplemental-winner", action="store_true")
    parser.add_argument("--prefer-improvement", action="store_true",
                        help="Test the selection that considers ties after positive gains are exhausted.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.prefer_improvement and args.action not in ("routing-test", "holdout-test"):
        parser.error("--prefer-improvement applies to routing-test and holdout-test.")
    try:
        folder = run_path(args.run_name)
        if args.action == "routing-test":
            if args.include_supplemental_winner:
                raise ValueError("routing-test uses the saved selection at the requested iteration.")
            suffix = "-prefer-improvement" if args.prefer_improvement else ""
            output = folder / "followup" / f"{args.at_iteration:06d}-routing-test{suffix}"
            backend = None if args.dry_run else Backend([], 0)
            with (run_lock(output) if backend is not None else nullcontext()):
                plan, predictions, descriptions = routing_test_plan(
                    folder, args.at_iteration, prefer_improvement=args.prefer_improvement, backend=backend)
                print(f"Saved selection: {', '.join(plan['names'])}\n{output}", flush=True)
                if backend is not None:
                    save_plan(output / "plan.json", plan)
                    routing_test(folder, output, backend, plan, predictions, descriptions)
            return
        plan = candidate_plan(folder, args.at_iteration, args.include_supplemental_winner)
        version = "with-winner" if args.include_supplemental_winner else "core"
        is_frontier_test = args.action == "frontier-test"
        experiment = "frontier-test" if is_frontier_test else f"holdout-{args.val_seed}"
        output = folder / "followup" / f"{args.at_iteration:06d}-{experiment}-{version}"
        print(f"Candidate pool ({len(plan['names'])}): {', '.join(plan['names'])}")
        print(f"Observed val oracle: frontier {plan['frontier_val_oracle']}/50, pool {plan['pool_val_oracle']}/50")
        if is_frontier_test:
            missing = sum(SIZES["test"] - len(list((folder / "evaluations" / name / "test").glob("*.json")))
                          for name in plan["names"])
            print(f"Original missing test predictions: {missing}")
        else:
            rows, train_ids, val_ids = held_out_rows(args.val_seed)
            plan.update(train_source_rows=train_ids, val_source_rows=val_ids, val_seed=args.val_seed)
            print(f"New split: train {len(train_ids)}, search {SIZES['val']}, val {len(val_ids)}")
        print(output, flush=True)
        if args.dry_run:
            return
        backend = Backend([], 0)
        with run_lock(output):
            save_plan(output / "plan.json", plan)
            if is_frontier_test:
                frontier_test(folder, output, backend, plan)
            elif args.action == "holdout-route":
                train, val = materialize_split(output, rows, train_ids, val_ids)
                holdout_route(folder, output, backend, plan, train, val)
            else:
                holdout_test(folder, output, backend, plan, prefer_improvement=args.prefer_improvement)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
