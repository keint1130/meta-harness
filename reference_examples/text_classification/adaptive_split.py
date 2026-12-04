"""Resumable, paired LawBench search with optional problem-text routing."""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import sys
import time
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from uuid import uuid4

PROJECT = Path(__file__).resolve().parent
SIZES = {"train": 200, "val": 50, "test": 100}
BASELINES = ("no_memory", "fewshot_all")
BASELINE_FILES = ("__init__.py", "no_memory.py", "fewshot_memory.py", "fewshot_all.py")
DIRECTIONS = {"global", "complement"}
PATIENCE = 3
NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_-]{0,79}")
MODULE = re.compile(r"[a-z_][a-z0-9_]{0,79}")
INVALID_HARNESS_EXIT = 65


class InvalidHarness(RuntimeError):
    """A candidate could not be loaded with the existing MemorySystem interface."""


def read_json(path):
    return json.loads(extended_path(path).read_text(encoding="utf-8"))


def extended_path(path):
    if os.name != "nt":
        return path
    absolute = str(path.absolute())
    if absolute.startswith("\\\\?\\"):
        return path
    if absolute.startswith("\\\\"):
        return Path("\\\\?\\UNC\\" + absolute[2:])
    return Path("\\\\?\\" + absolute)


def atomic_text(path, value):
    path = extended_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{uuid4().hex[:16]}.tmp")
    try:
        temporary.write_text(value, encoding="utf-8", newline="\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, value):
    atomic_text(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))


def files_hash(paths):
    return {path.name: hashlib.sha256(extended_path(path).read_bytes()).hexdigest() for path in paths}


def run_path(name):
    if not name or not NAME.fullmatch(name):
        raise ValueError("Use a --run-name made of letters, numbers, underscores, or hyphens.")
    return extended_path(PROJECT / "logs" / "lawbench-adaptive-split" / name)


@contextmanager
def run_lock(folder):
    # OS file locks are released even if the orchestrator is terminated.
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "run.lock").open("a+b") as lock:
        lock.seek(0)
        if lock.read(1) == b"":
            lock.write(b"\0")
            lock.flush()
        lock.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def data_path(split):
    return PROJECT / "data" / "crime_prediction" / f"{split}.jsonl"


def problem_items(split, seed):
    rows = [json.loads(line) for line in data_path(split).read_text(
        encoding="utf-8").splitlines()]
    if len(rows) != SIZES[split]:
        raise ValueError(f"Expected {SIZES[split]} LawBench {split} rows, got {len(rows)}.")
    random.Random(seed).shuffle(rows)
    return {str(index): {"question": row["question"], "instruction": row.get("instruction", "")}
            for index, row in enumerate(rows, 1)}


def problem_texts(split, seed):
    return {row: item["question"] for row, item in problem_items(split, seed).items()}


def snapshot_path(folder, iteration):
    return folder / "rounds" / f"{iteration:06d}.json"


def history(folder):
    return [read_json(path) for path in sorted((folder / "rounds").glob("*.json"))]


def normalize_rule(text):
    return " ".join(text.casefold().split())


def round_context(previous, iteration, mode, tried_foci, tried_rules):
    paused = set(previous["paused"])
    new_focus = None
    if mode == "adaptive" and iteration > 1:
        if previous["global_stale"] >= PATIENCE:
            if previous["focus"] is None or previous["complement_stale"] >= PATIENCE:
                new_focus = "rotate" if previous["focus"] else "open"
                paused.clear()
                previous = {**previous, "paused": []}
    active = ["global"]
    if mode == "adaptive" and previous["focus"] is not None:
        active.append("complement")
    return {
        "iteration": iteration,
        "mode": "control" if iteration == 1 else mode,
        "active": [direction for direction in active if direction not in paused],
        "state": previous,
        "required_new_focus": new_focus,
        "tried_foci": tried_foci,
        "tried_rules": tried_rules,
    }


def validate_proposal(proposal, context, existing):
    if (not isinstance(proposal, dict) or type(proposal.get("iteration")) is not int
            or proposal["iteration"] != context["iteration"]):
        raise ValueError("Proposal must target the current iteration.")
    candidates = proposal.get("candidates")
    pauses = proposal.get("pause", {})
    focus = proposal.get("focus")
    if not isinstance(candidates, list) or not isinstance(pauses, dict):
        raise ValueError("Expected candidates and a pause object.")
    if any(direction not in context["active"] or not isinstance(reason, str) or not reason.strip()
           for direction, reason in pauses.items()):
        raise ValueError("A pause must name an active direction and provide a reason.")
    control = context["mode"] == "control"
    required = context["required_new_focus"]
    if (control or required) and pauses:
        raise ValueError("A control or required transition round cannot pause directions.")
    if control and focus is not None:
        raise ValueError("The control proposes full-validation candidates only.")
    if focus is not None and (not isinstance(focus, str) or not focus.strip()):
        raise ValueError("Focus must describe a failure pattern.")
    if focus and (context["state"]["focus"] and required != "rotate"):
        raise ValueError("Keep the current focus until a rotation is scheduled.")
    if focus and normalize_rule(focus) in context["tried_foci"]:
        raise ValueError("A new focus must differ from every archived focus.")
    if required and not focus:
        raise ValueError("This iteration requires a new complement focus.")
    active = set(context["active"]) - pauses.keys()
    if focus:
        active.add("complement")
    if len(candidates) != (3 if active else 0):
        raise ValueError("An active iteration must submit exactly three new harnesses.")
    by_direction = {direction: 0 for direction in DIRECTIONS}
    existing = set(existing)
    names = set(existing)
    for candidate in candidates:
        if not isinstance(candidate, dict):
            raise ValueError("Each candidate must be an object.")
        name = candidate.get("name")
        direction = "global" if control else candidate.get("direction")
        if not isinstance(name, str) or not MODULE.fullmatch(name) or name in names:
            raise ValueError(f"Invalid or already used harness name: {name!r}.")
        if candidate.get("file") != f"agents/{name}.py":
            raise ValueError(f"Invalid source path for {name}.")
        if not isinstance(direction, str) or direction not in active:
            raise ValueError(f"{name} is assigned to an inactive direction.")
        parent = candidate.get("base_system")
        if not control and (not isinstance(parent, str) or parent not in existing or parent == "__init__"):
            raise ValueError(f"{name} needs a previously archived base_system.")
        source = candidate.get("code")
        if not isinstance(source, str) or not source.strip():
            raise ValueError(f"Missing source for {name}.")
        try:
            compile(source, f"agents/{name}.py", "exec")
        except SyntaxError as exc:
            raise ValueError(f"Invalid Python in {name}: {exc.msg}") from exc
        if direction == "complement":
            rule = candidate.get("routing_condition")
            if not isinstance(rule, str) or not rule.strip():
                raise ValueError(f"{name} requires a question-text routing condition.")
            if focus and normalize_rule(rule) in context["tried_rules"]:
                raise ValueError("A new focus must use a new routing condition.")
            if not isinstance(candidate.get("hypothesis"), str) or not candidate["hypothesis"].strip():
                raise ValueError(f"{name} requires a failure hypothesis.")
        names.add(name)
        by_direction[direction] += 1
    if any(by_direction[direction] == 0 for direction in active):
        raise ValueError("Each active direction needs at least one proposal.")
    if required and by_direction != {"global": 1, "complement": 2}:
        raise ValueError("A required focus change needs one global and two complement proposals.")


def correct(rows):
    return sum(row["was_correct"] for row in rows.values())


def mean_context_chars(rows):
    lengths = [row.get("context_len") for row in rows.values()]
    if not lengths or any(length is None for length in lengths):
        return None
    return int(sum(lengths) / len(lengths))


def aggregate(rows):
    return {"correct": correct(rows), "total": len(rows),
            "accuracy": correct(rows) / len(rows) if rows else None,
            "memory_context_chars": mean_context_chars(rows)}


def routed_result(anchor, complement, selected):
    chosen = set(selected)
    if not chosen <= anchor.keys() or not chosen <= complement.keys():
        raise ValueError("Incomplete evaluation for one or more routed rows.")
    groups = {label: {} for label in ("A", "B")}
    paired = {label: {} for label in groups}
    for row, prediction in anchor.items():
        label = "B" if row in chosen else "A"
        groups[label][row] = complement[row] if label == "B" else prediction
        if row in complement:
            paired[label][row] = prediction["was_correct"], complement[row]["was_correct"]
    return {
        **aggregate(groups["A"] | groups["B"]),
        "groups": {
            label: {
                **aggregate(group),
                "paired_total": len(paired[label]),
                "rescued": sum(not a and b for a, b in paired[label].values()),
                "lost": sum(a and not b for a, b in paired[label].values()),
                "both_correct": sum(a and b for a, b in paired[label].values()),
            }
            for label, group in groups.items()
        },
        "gain": correct(groups["A"] | groups["B"]) - correct(anchor),
    }


def control_rows(anchor, routed, seed):
    rng = random.Random(seed)
    selected = set(routed)
    for outcome in (False, True):
        candidates = [row for row, value in anchor.items()
                      if row not in routed and value["was_correct"] == outcome]
        selected.update(rng.sample(candidates, min(3, len(candidates))))
    return sorted(selected, key=int)


def initial_state():
    return {"paused": [], "focus": None, "global_stale": 0,
            "complement_stale": 0, "complement_best": None}


def update_round(previous, proposal, results):
    state = deepcopy(previous["state"])
    state["paused"] = sorted(set(state["paused"]) | proposal.get("pause", {}).keys())
    anchor = previous["best_single"]
    best_single = anchor
    best_pair = previous["best_pair"]
    if proposal.get("focus"):
        state.update(focus=proposal["focus"], complement_stale=0, complement_best=anchor["correct"])
    global_results = [result for result in results
                      if result["direction"] == "global" and "correct" in result]
    if global_results:
        best_single = max([anchor, *global_results], key=lambda result: result["correct"])
        state["global_stale"] = (0 if best_single["correct"] > anchor["correct"]
                                 else state["global_stale"] + 1)
    complements = [result for result in results
                   if result["direction"] == "complement" and "correct" in result]
    if complements:
        current = max(complements, key=lambda result: result["correct"])
        if best_pair is None or current["correct"] > best_pair["correct"]:
            best_pair = current
        if current["correct"] > state["complement_best"]:
            state.update(complement_best=current["correct"], complement_stale=0)
        else:
            state["complement_stale"] += 1
    elif any(result.get("status") == "invalid_route_size" for result in results):
        # Successful router evaluations outside the size bounds are unsuccessful trials.
        state["complement_stale"] += 1
    return state, best_single, best_pair


def selected_at(snapshot):
    single, pair = snapshot["best_single"], snapshot["best_pair"]
    return pair if pair is not None and pair["correct"] > single["correct"] else single


def write_search_views(folder, rounds):
    """Export completed search checkpoints to the original log layout."""
    if not rounds:
        return
    from adaptive_split_logs import write_validation_logs
    from benchmark import print_frontier, update_summary
    from meta_harness import evolution_summary_row

    settings = read_json(folder / "run.json")["settings"]
    summaries = []
    best_val = 0
    for snapshot in rounds:
        scores = {}
        for candidate in snapshot["candidates"]:
            accuracy = candidate.get("accuracy")
            if accuracy is not None:
                if not candidate.get("group"):
                    scores[candidate["name"]] = accuracy * 100
                write_validation_logs(folder, settings, candidate)
        best_val = max(best_val, *scores.values()) if scores else best_val
        for index, candidate in enumerate(snapshot.get("proposal", {}).get("candidates", [])):
            row = evolution_summary_row(
                snapshot["iteration"], candidate, scores.get(candidate["name"], 0), best_val,
                snapshot.get("timing_s") if index == 0 else None,
            )
            if candidate.get("group") not in (None, "global"):
                result = next(item for item in snapshot["candidates"] if item["name"] == candidate["name"])
                row["outcome"] = (f"group {result['correct']}/{result['total']}"
                                  if "correct" in result else result["status"])
                row["delta"] = 0.0
            summaries.append(row)
    atomic_text(folder / "evolution_summary.jsonl",
                "".join(json.dumps(row) + "\n" for row in summaries))
    update_summary(folder)
    print_frontier(folder, folder / "results")


def read_predictions(folder, split):
    root = extended_path(folder / split)
    return {file.stem: read_json(file) for file in sorted(root.glob("*.json"),
                                                         key=lambda file: int(file.stem))}


def saved_context_chars(evaluations, candidate):
    """Recover context lengths for checkpoints written before the metric was saved."""
    rows = read_predictions(evaluations / candidate["name"], "val")
    if "anchor" in candidate:
        anchor = read_predictions(evaluations / candidate["anchor"], "val")
        routed = set(candidate["routed_rows"])
        if len(anchor) != candidate["total"] or not routed <= anchor.keys() & rows.keys():
            return None
        return routed_result(anchor, rows, routed)["memory_context_chars"]
    if len(rows) == candidate["total"]:
        return mean_context_chars(rows)
    return None


def evaluate_candidate(backend, folder, candidate, anchor, settings):
    name = candidate["name"]
    job = folder / "evaluations" / name
    ids = [str(index) for index in range(1, SIZES["val"] + 1)]
    if candidate.get("direction", "global") == "global":
        rows = backend.evaluate(folder, name, "val", ids, settings, "search")
        return {"name": name, "direction": "global", **aggregate(rows)}
    condition = candidate["routing_condition"]
    routed = backend.route(job, "val", condition, settings)
    if not 10 <= len(routed) <= 30:
        return {"name": name, "direction": "complement", "anchor": anchor["name"],
                "condition": condition, "routed_rows": routed, "status": "invalid_route_size"}
    anchor_rows = read_predictions(folder / "evaluations" / anchor["name"], "val")
    ids = control_rows(anchor_rows, routed, settings["seed"])
    rows = backend.evaluate(folder, name, "val", ids, settings, "search")
    return {"name": name, "direction": "complement", "anchor": anchor["name"],
            "condition": condition, "routed_rows": routed, "evaluated_rows": ids,
            **routed_result(anchor_rows, rows, routed)}


def initialize_run(folder, settings, mode, warmup):
    manifest = folder / "run.json"
    if manifest.exists():
        saved = read_json(manifest)
        if saved != {"mode": mode, "settings": settings, "warmup": saved["warmup"]}:
            raise ValueError("Run settings changed. Use the original options or a different run name.")
        if warmup is not None and warmup != saved["warmup"]:
            raise ValueError("The existing run has a different warmup source.")
        return
    source = run_path(warmup) if warmup else None
    if source == folder:
        raise ValueError("Use a different run as the shared warmup source.")
    if source is not None:
        if not snapshot_path(source, 1).exists():
            raise ValueError("The warmup source needs a completed first iteration.")
        if read_json(source / "run.json")["settings"] != settings:
            raise ValueError("The warmup source used different settings.")
        for iteration in (0, 1):
            snapshot = read_json(snapshot_path(source, iteration))
            for item in snapshot["candidates"]:
                name = item["name"]
                old = source / "evaluations" / name
                new = folder / "evaluations" / name
                for file in [old / "identity.json", old / "trained.json", *old.glob("val/*.json"),
                             *old.glob("usage/search-*.json")]:
                    atomic_text(new / file.relative_to(old), file.read_text(encoding="utf-8"))
                training_log = old / "training_log.jsonl"
                if training_log.exists():
                    atomic_text(new / training_log.name, training_log.read_text(encoding="utf-8"))
                atomic_text(folder / "agents" / f"{name}.py",
                            (source / "agents" / f"{name}.py").read_text(encoding="utf-8"))
            write_json(snapshot_path(folder, iteration), snapshot)
        for file in (source / "proposer_usage").glob("000001-*.json"):
            atomic_text(folder / "proposer_usage" / file.name, file.read_text(encoding="utf-8"))
    for name in BASELINE_FILES:
        path = folder / "agents" / name
        if not path.exists():
            atomic_text(path, (PROJECT / "agents" / name).read_text(encoding="utf-8"))
    write_json(manifest, {"mode": mode, "settings": settings, "warmup": warmup})


def prepare_baselines(folder, backend, settings):
    path = snapshot_path(folder, 0)
    if path.exists():
        return read_json(path)
    baselines = [evaluate_candidate(backend, folder, {"name": name}, None, settings)
                 for name in BASELINES]
    snapshot = {
        "iteration": 0, "state": initial_state(), "candidates": baselines,
        "best_single": max(baselines, key=lambda result: result["correct"]), "best_pair": None,
        "usage": backend.usage(folder),
    }
    write_json(path, snapshot)
    return snapshot


def run_search(folder, backend, settings, mode, iterations, resume_pending):
    pending_path = folder / "pending_eval.json"
    rounds = history(folder)
    write_search_views(folder, rounds)
    if pending_path.exists() and rounds:
        pending = read_json(pending_path)
        if pending["proposal"]["iteration"] <= rounds[-1]["iteration"]:
            pending_path.unlink()
            if resume_pending:
                iterations = max(0, iterations - 1)
                resume_pending = False
    if pending_path.exists() != resume_pending:
        raise ValueError("Use --resume-pending only when an unfinished pending_eval.json exists.")
    if iterations == 0:
        return
    if not rounds:
        rounds = [prepare_baselines(folder, backend, settings)]
        write_search_views(folder, rounds)
    if mode == "portfolio":
        import adaptive_portfolio as portfolio

        predictions = portfolio.observed_predictions(folder, rounds)
        portfolio.write_coverage_views(folder, rounds, predictions)
    previous = rounds[-1]
    state = {**previous["state"], "paused": []}
    for _ in range(iterations):
        started = time.monotonic()
        propose_time = 0.0
        iteration = previous["iteration"] + 1
        grouped = mode == "portfolio" and iteration > 1
        if grouped:
            context = portfolio.round_context(state, iteration, rounds)
        else:
            tried_foci = [normalize_rule(r["proposal"]["focus"]) for r in rounds
                          if r.get("proposal", {}).get("focus")]
            tried_rules = [normalize_rule(c["routing_condition"]) for r in rounds
                           for c in r.get("proposal", {}).get("candidates", []) if c.get("routing_condition")]
            context = round_context(state, iteration, mode, tried_foci, tried_rules)
        if not context["active"]:
            break
        if pending_path.exists():
            pending = read_json(pending_path)
            context = pending["context"]
            if context["iteration"] != iteration:
                raise ValueError("Pending proposal does not follow the latest checkpoint.")
        else:
            proposal, usage = backend.propose(folder, context, rounds)
            propose_time = time.monotonic() - started
            existing = [p.stem for p in (folder / "agents").glob("*.py")]
            validator = portfolio.validate_proposal if grouped else validate_proposal
            validator(proposal, context, existing)
            proposal["candidates"] = [
                {**candidate, "direction": ("global" if candidate["group"] == "global" else "complement")
                 if grouped else ("global" if context["mode"] == "control" else candidate["direction"])}
                for candidate in proposal["candidates"]
            ]
            pending = {"context": context, "proposal": proposal, "usage": usage}
            write_json(pending_path, pending)
        proposal = pending["proposal"]
        if not proposal["candidates"]:
            write_json(folder / "last_pause.json", pending)
            backend.record_proposer_usage(folder, pending["usage"])
            pending_path.unlink()
            print("Both directions paused. Reuse --run-name to resume.")
            return
        bench_started = time.monotonic()
        for candidate in proposal["candidates"]:
            path = folder / "agents" / f"{candidate['name']}.py"
            if path.exists() and path.read_text(encoding="utf-8") != candidate["code"]:
                raise ValueError(f"Source changed for pending harness {candidate['name']}.")
            if not path.exists():
                atomic_text(path, candidate["code"])
        anchor = previous["best_single"]
        results = []
        if grouped:
            groups = deepcopy(context["state"]["groups"])
            group_attempt, opened = portfolio.open_group(folder, backend, proposal, settings, predictions)
            if opened:
                groups[opened["id"]] = opened
        for candidate in proposal["candidates"]:
            name = candidate["name"]
            group = candidate.get("group") if grouped else None
            try:
                if grouped and group != "global":
                    result = {"name": name, "direction": "complement", "group": group}
                    if group in groups:
                        ids = groups[group]["rows"]
                        rows = backend.evaluate(folder, name, "val", ids, settings, "search")
                        result.update(evaluated_rows=ids, **aggregate(rows))
                    else:
                        result["status"] = "invalid_route_size"
                else:
                    result = evaluate_candidate(backend, folder, candidate, anchor, settings)
            except InvalidHarness as exc:
                result = {"name": name, "direction": candidate["direction"],
                          "status": "invalid_harness", "error": str(exc)}
                if grouped and group != "global":
                    result["group"] = group
            if grouped and "correct" in result:
                if result["direction"] == "global":
                    rows = read_predictions(folder / "evaluations" / name, "val")
                result["correct_rows"] = sorted(portfolio.observed_correct(rows), key=int)
            results.append(result)
        state, best_single, best_pair = update_round(
            {**previous, "state": context["state"]}, proposal,
            [result for result in results if result["direction"] == "global"] if grouped else results,
        )
        extra = {}
        if grouped:
            state["groups"] = groups
            state["replacement_pending"] = context["required_new_group"] and not opened
            portfolio.add_novelty(results, predictions)
            extra = {"group_attempt": group_attempt, "retired_groups": context["retired_groups"],
                     "group_updates": portfolio.update_groups(groups, results, predictions, iteration)}
        # Keep source in agents/, not in the history shown to the proposer.
        summary = {**proposal, "candidates": [
            {key: value for key, value in c.items() if key != "code"} for c in proposal["candidates"]
        ]}
        backend.record_proposer_usage(folder, pending["usage"])
        previous = {"iteration": iteration, "state": state, "best_single": best_single,
                    "best_pair": best_pair, "proposal": summary, "candidates": results,
                    **extra,
                    "usage": backend.usage(folder),
                    "timing_s": {"propose": propose_time, "bench": time.monotonic() - bench_started,
                                 "wall": time.monotonic() - started}}
        write_json(snapshot_path(folder, iteration), previous)
        rounds.append(previous)
        write_search_views(folder, rounds)
        if mode == "portfolio":
            portfolio.observed_predictions(folder, [previous], predictions)
            portfolio.write_coverage_views(folder, rounds, predictions)
        pending_path.unlink()
        label = "best full-validation harness" if mode == "portfolio" else "best routed or single"
        print(f"Iteration {iteration}: {selected_at(previous)['correct']}/50 {label}.",
              flush=True)


def assess_pair(backend, folder, pair, settings):
    anchor, name = pair["anchor"], pair["name"]
    jobs = folder / "evaluations"
    val_ids = list(problem_texts("val", settings["seed"]))
    val_b = backend.evaluate(folder, name, "val", val_ids, settings, "val_finalize")
    val_a = read_predictions(jobs / anchor, "val")
    result = {"val": {**routed_result(val_a, val_b, pair["routed_rows"]),
                     "complement_alone": aggregate(val_b),
                     "oracle_correct": sum(val_a[row]["was_correct"] or val_b[row]["was_correct"]
                                           for row in val_ids)}}
    test_ids = list(problem_texts("test", settings["seed"]))
    routed = backend.route(jobs / name, "test", pair["condition"], settings)
    selected = set(routed)
    remaining = [row for row in test_ids if row not in selected]
    backend.evaluate(folder, anchor, "test", remaining, settings, "test_selected")
    backend.evaluate(folder, name, "test", routed, settings, "test_selected")
    test_a = backend.evaluate(folder, anchor, "test", test_ids, settings, "test_oracle")
    test_b = backend.evaluate(folder, name, "test", test_ids, settings, "test_oracle")
    result["test"] = {
        **routed_result(test_a, test_b, routed),
        "routed_rows": routed,
        "anchor_alone": aggregate(test_a),
        "complement_alone": aggregate(test_b),
        "oracle_correct": sum(test_a[row]["was_correct"] or test_b[row]["was_correct"] for row in test_ids),
        "matched_random_expected_correct": (
            len(remaining) * correct(test_a) + len(routed) * correct(test_b)) / len(test_ids),
    }
    return result


def finalize(folder, backend, settings, iteration):
    path = folder / "finalized.json"
    if path.exists():
        final = read_json(path)
        if iteration is not None and iteration != final["iteration"]:
            raise ValueError("This run is already frozen at a different iteration.")
        if final["status"] == "complete":
            return final
    else:
        if (folder / "pending_eval.json").exists():
            raise ValueError("Finish the pending iteration with --resume-pending before test.")
        rounds = history(folder)
        chosen = rounds[-1]["iteration"] if rounds and iteration is None else iteration
        if chosen is None or not snapshot_path(folder, chosen).exists():
            raise ValueError("No completed checkpoint at the requested iteration.")
        snapshot = read_json(snapshot_path(folder, chosen))
        final = {"status": "in_progress", "iteration": chosen, "single": snapshot["best_single"],
                 "pair": snapshot["best_pair"], "selected": selected_at(snapshot)}
        # Freeze before loading any test cases, even if a subsequent evaluation fails.
        write_json(path, final)
    test_hash = files_hash([data_path("test")])
    if "test_hash" not in final:
        final["test_hash"] = test_hash
        write_json(path, final)
    if final["test_hash"] != test_hash:
        raise ValueError("The held-out file changed since this run was frozen.")
    if final["pair"] is not None:
        final["pair_results"] = assess_pair(backend, folder, final["pair"], settings)
    ids = list(problem_texts("test", settings["seed"]))
    single = backend.evaluate(folder, final["single"]["name"], "test", ids, settings, "test_single")
    final.update(single_test=aggregate(single), status="complete", test_usage=backend.usage(folder, test=True))
    from adaptive_split_logs import write_test_logs

    write_test_logs(folder, settings, final)
    write_json(path, final)
    return final


def compare_runs(control, adaptive):
    if read_json(control / "run.json")["mode"] != "control":
        raise ValueError(f"Expected control run: {control.name}.")
    adaptive_mode = read_json(adaptive / "run.json")["mode"]
    if adaptive_mode not in ("adaptive", "portfolio"):
        raise ValueError(f"Expected adaptive or portfolio run: {adaptive.name}.")
    if read_json(snapshot_path(control, 1)) != read_json(snapshot_path(adaptive, 1)):
        raise ValueError("Comparison requires the same first iteration. Use --warmup-from.")
    rows = []
    for iteration in range(1, 21):
        paths = [snapshot_path(folder, iteration) for folder in (control, adaptive)]
        if not all(path.exists() for path in paths):
            break
        snapshots = [read_json(path) for path in paths]
        rows.append({"iteration": iteration, **{
            mode: {"correct": selected_at(snapshot)["correct"], "usage": snapshot["usage"]}
            for mode, snapshot in zip(("control", "adaptive"), snapshots)
        }})
        if adaptive_mode == "portfolio":
            path = adaptive / "routing_selections" / f"{iteration:06d}.json"
            if path.exists():
                selection = read_json(path)
                if selection["status"] == "complete":
                    rows[-1]["portfolio"] = selection
    result = {"comparison": rows}
    if adaptive_mode == "portfolio":
        result["portfolio_mode"] = True
    final_paths = [folder / "finalized.json" for folder in (control, adaptive)]
    if all(path.exists() for path in final_paths):
        control_test, adaptive_test = [read_json(path) for path in final_paths]
        if (control_test["iteration"] == adaptive_test["iteration"] <= 20
                and control_test["status"] == adaptive_test["status"] == "complete"):
            result["test"] = {"control": control_test, "adaptive": adaptive_test}
    return result


def show_comparison(result):
    def cost(summary):
        amounts = [part["cost_usd"] for part in summary.values()]
        return f"${sum(amounts):.4f}" if all(value is not None for value in amounts) else "n/a"

    portfolio_mode = result.get("portfolio_mode", False)
    header = "| Iteration | Control correct / 50 | Adaptive correct / 50 | Control search | Adaptive search |"
    divider = "|---:|---:|---:|---:|---:|"
    if portfolio_mode:
        header += " Portfolio correct / 50 (lower bound) | Selection Jev |"
        divider += "---:|---:|"
    print(header)
    print(divider)
    for row in result["comparison"]:
        control, adaptive = row["control"], row["adaptive"]
        line = (f"| {row['iteration']} | {control['correct']} | {adaptive['correct']} | "
                f"{cost(control['usage'])} | {cost(adaptive['usage'])} |")
        if portfolio_mode:
            selection = row.get("portfolio")
            line += (f" {selection['validation']['correct']} | {cost({'jev': selection['jev_usage']})} |"
                     if selection else " — | — |")
        print(line)
        for label, metrics in (("control", control), ("adaptive", adaptive)):
            breakdown = ", ".join(
                f"{name} {part['calls']} calls ({cost({name: part})})"
                for name, part in metrics["usage"].items()
            )
            print(f"  {label} usage: {breakdown}", file=sys.stderr)
        if "portfolio" in row:
            portfolio = row["portfolio"]
            validation = portfolio["validation"]
            usage = portfolio["jev_usage"]
            print(f"  Portfolio iteration {row['iteration']}: {validation['correct']}/50 correct, "
                  f"{validation['unevaluated']} unevaluated assignments, "
                  f"{len(portfolio['accepted'])} harnesses; selection Jev {usage['calls']} calls "
                  f"({cost({'jev': usage})}, {usage['reused_requests']} reused).", file=sys.stderr)
    if "test" in result:
        for label, final in result["test"].items():
            print(f"{label} test (iteration {final['iteration']}): "
                  f"single {final['single_test']['correct']}/100")
            if "pair_results" in final:
                pair = final["pair_results"]["test"]
                print(f"  routed {pair['correct']}/100, oracle {pair['oracle_correct']}/100, "
                      f"matched random {pair['matched_random_expected_correct']:.2f}/100")
            if "routed_test" in final:
                print(f"  portfolio {final['routed_test']['correct']}/100")


def run_experiment(args, config, tools):
    from adaptive_split_backend import Backend, JEV_MODEL, JEV_SERVED_MODEL

    folder = run_path(args.run_name)
    mode = "portfolio" if getattr(args, "adaptive_portfolio", False) else (
        "adaptive" if args.adaptive_split else "control"
    )
    model_config = next((entry for entry in config["models"] if entry["model"] == args.model), None)
    if model_config is None:
        raise ValueError(f"Unknown model in config.yaml: {args.model}")
    inner = config["inner_loop"]
    if inner["mode"] != "offline" or inner["num_epochs"] != 1:
        raise ValueError("The paired LawBench experiment expects the clean one-epoch offline setup.")
    settings = {
        "model": args.model,
        "api_base": model_config.get("api_base"),
        "seed": config["benchmark"]["seeds"][0],
        "inner_loop": {key: inner[key] for key in ("mode", "num_epochs", "batch_size", "temperature")},
        "jev_model": args.jev_model or JEV_MODEL,
        "jev_served_model": args.jev_served_model or JEV_SERVED_MODEL,
        "train_val_hashes": files_hash(data_path(split) for split in ("train", "val")),
    }
    backend = Backend(tools, args.propose_timeout)
    selecting = getattr(args, "select_routing", False)
    with run_lock(folder):
        if (args.test or selecting) and not (folder / "run.json").exists():
            raise ValueError("Run the named experiment before using a completed checkpoint.")
        initialize_run(folder, settings, mode, args.warmup_from)
        if selecting:
            from adaptive_portfolio_routing import print_routing_counts, routing_counts, select_routing, selection_path

            selection = select_routing(folder, backend, settings, args.at_iteration)
            validation = selection["validation"]
            print(f"Selected {', '.join(selection['accepted'])}: {validation['correct']}/50 correct "
                  f"({validation['unevaluated']} unevaluated assignments).")
            print_routing_counts(routing_counts(validation["assignments"], selection["accepted"]))
            print(f"Saved {selection_path(folder, args.at_iteration)}")
        elif args.test:
            if mode == "portfolio":
                from adaptive_portfolio_routing import finalize_portfolio

                final = finalize_portfolio(folder, backend, settings, args.at_iteration)
            else:
                final = finalize(folder, backend, settings, args.at_iteration)
            print(json.dumps(final, indent=2))
        elif args.baseline_only:
            baseline = prepare_baselines(folder, backend, settings)
            if not (folder / "frontier_val.json").exists():
                write_search_views(folder, history(folder))
            if mode == "portfolio":
                from adaptive_portfolio import observed_predictions, write_coverage_views

                rounds = history(folder)
                write_coverage_views(folder, rounds, observed_predictions(folder, rounds))
            print(f"Saved baselines: {snapshot_path(folder, 0)}")
            for result in baseline["candidates"]:
                print(f"  {result['name']}: {result['correct']}/{result['total']} "
                      f"({result['accuracy']:.1%})")
        else:
            if (folder / "finalized.json").exists():
                raise ValueError("Run is frozen for test. Use a different run name for further exploration.")
            run_search(folder, backend, settings, mode, args.iterations, args.resume_pending)
