"""State and feedback for adaptive search on fixed validation groups."""

from copy import deepcopy

from adaptive_split import (
    MODULE, PATIENCE, SIZES, atomic_text, correct, normalize_rule, read_predictions, write_json,
)


def validation_ids():
    return [str(index) for index in range(1, SIZES["val"] + 1)]


def observed_predictions(folder, rounds, predictions=None):
    """Read only the rows part of completed snapshots, including partial evaluations."""
    predictions = {} if predictions is None else predictions
    for snapshot in rounds:
        for candidate in snapshot["candidates"]:
            name = candidate["name"]
            if "correct" not in candidate or name in predictions:
                continue
            rows = candidate.get("evaluated_rows", validation_ids())
            saved = read_predictions(folder / "evaluations" / name, "val")
            if any(row not in saved for row in rows):
                raise ValueError(f"Saved validation rows are missing for {name}.")
            predictions[name] = {row: saved[row] for row in rows}
    return predictions


def observed_correct(rows):
    return {row for row, prediction in rows.items() if prediction["was_correct"]}


def coverage_by_question(predictions):
    coverage = {}
    for row in validation_ids():
        evaluated = [name for name, rows in predictions.items() if row in rows]
        successful = [name for name in evaluated if predictions[name][row]["was_correct"]]
        coverage[row] = {"correct": len(successful), "evaluated": len(evaluated),
                         "correct_harnesses": successful}
    return coverage


def round_context(previous, iteration, rounds):
    paused = set(previous["paused"])
    groups = deepcopy(previous.get("groups", {}))
    retired = []
    for name, group in groups.items():
        if group["active"] and group["stale"] >= PATIENCE:
            group["active"] = False
            retired.append(name)
    live_groups = [name for name, group in groups.items() if group["active"]]
    required = bool(retired or previous.get("replacement_pending")
                    or (not live_groups and previous["global_stale"] >= PATIENCE))
    if required:
        paused.clear()
    attempted = [entry["group_attempt"] for entry in rounds if entry.get("group_attempt")]
    return {
        "iteration": iteration, "mode": "portfolio",
        "active": [name for name in ["global", *live_groups] if name not in paused],
        "state": {**previous, "paused": sorted(paused), "groups": groups},
        "required_new_group": required, "retired_groups": retired,
        "tried_groups": [{key: entry[key] for key in ("id", "focus", "condition", "status", "count")}
                         for entry in attempted],
    }


def validate_proposal(proposal, context, existing):
    if (not isinstance(proposal, dict) or type(proposal.get("iteration")) is not int
            or proposal["iteration"] != context["iteration"]):
        raise ValueError("Proposal must target the current iteration.")
    candidates, pause = proposal.get("candidates"), proposal.get("pause", {})
    new_group = proposal.get("new_group")
    active = set(context["active"])
    if not isinstance(candidates, list) or not isinstance(pause, dict):
        raise ValueError("Expected candidates and a pause object.")
    if any(name not in active or not isinstance(reason, str) or not reason.strip()
           for name, reason in pause.items()):
        raise ValueError("A pause must name an active direction and give a reason.")
    if context["required_new_group"] and (new_group is None or pause):
        raise ValueError("Propose a new group before pausing.")
    active -= pause.keys()
    if new_group is not None:
        validate_new_group(new_group, context)
        active.add(new_group["id"])
    if len(candidates) != (3 if active else 0):
        raise ValueError("An active iteration must submit exactly three new harnesses.")
    names = set(existing)
    assigned = set()
    for candidate in candidates:
        if not isinstance(candidate, dict):
            raise ValueError("Each candidate must be an object.")
        name = candidate.get("name")
        group = candidate.get("group")
        if (not isinstance(name, str) or not MODULE.fullmatch(name)
                or name in names or candidate.get("file") != f"agents/{name}.py"):
            raise ValueError(f"Invalid harness name or file: {name}.")
        if not isinstance(group, str) or group not in active:
            raise ValueError(f"{name} must target an active group or global.")
        if candidate.get("base_system") not in existing or candidate["base_system"] == "__init__":
            raise ValueError(f"{name} needs an archived base_system.")
        for key in ("description", "hypothesis", "code"):
            value = candidate.get(key)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} requires {key}.")
        try:
            compile(candidate["code"], candidate["file"], "exec")
        except SyntaxError as exc:
            raise ValueError(f"Invalid Python in {name}: {exc.msg}") from exc
        names.add(name)
        assigned.add(group)
    if active != assigned:
        raise ValueError("Each active direction needs at least one proposal.")


def validate_new_group(group, context):
    if not isinstance(group, dict):
        raise ValueError("new_group must describe one group.")
    for key in ("id", "focus", "condition"):
        if not isinstance(group.get(key), str) or not group[key].strip():
            raise ValueError(f"new_group needs {key}.")
    if not MODULE.fullmatch(group["id"]) or group["id"] == "global":
        raise ValueError("Use a distinct snake_case group ID.")
    if sum(group["active"] for group in context["state"]["groups"].values()) >= 2:
        raise ValueError("At most two complement groups may be active.")
    for previous in context["tried_groups"]:
        if group["id"] == previous["id"]:
            raise ValueError("Use a new group ID.")
        if (normalize_rule(group["condition"]) == normalize_rule(previous["condition"])
                or (previous["status"] == "opened"
                    and normalize_rule(group["focus"]) == normalize_rule(previous["focus"]))):
            raise ValueError("Use a new condition and target a different failure pattern from opened groups.")


def open_group(folder, backend, proposal, settings, predictions):
    group = proposal.get("new_group")
    if group is None:
        return None, None
    descriptions = [candidate["description"] for candidate in proposal["candidates"]
                    if candidate["group"] == group["id"]]
    scores = backend.score_group(folder, group["condition"], descriptions, settings)
    rows = [row for row in validation_ids() if scores[row] > 0.4]
    attempt = {**group, "count": len(rows), "rows": rows, "scores": scores}
    if not 10 <= len(rows) <= 30:
        return {**attempt, "status": "out_of_range"}, None
    best_name, best = min(((name, correct({row: predictions[name][row] for row in rows}))
                           for name, saved in predictions.items() if set(rows) <= saved.keys()),
                          key=lambda result: (-result[1], result[0]))
    return {**attempt, "status": "opened"}, {
        **group, "active": True, "rows": rows, "best_name": best_name, "best_correct": best,
        "stale": 0, "evaluated_iterations": [],
    }


def update_groups(groups, results, predictions, iteration):
    updates = {}
    for name, group in groups.items():
        evaluated = [result for result in results if result.get("group") == name and "correct" in result]
        if not evaluated:
            continue
        baseline = observed_correct(predictions[group["best_name"]]) & set(group["rows"])
        best = min(evaluated, key=lambda result: (-result["correct"], result["name"]))
        improvement = max(0, best["correct"] - group["best_correct"])
        for result in evaluated:
            hits = set(result["correct_rows"])
            result.update(group_baseline=group["best_name"], rescued=len(hits - baseline),
                          lost=len(baseline - hits))
        if improvement:
            group.update(best_name=best["name"], best_correct=best["correct"])
        group["stale"] = 0 if improvement else group["stale"] + 1
        group["evaluated_iterations"].append(iteration)
        updates[name] = {"best_name": group["best_name"], "best_correct": group["best_correct"],
                         "size": len(group["rows"]), "improvement": improvement, "stale": group["stale"]}
    return updates


def add_novelty(results, predictions):
    covered = set().union(*(observed_correct(rows) for rows in predictions.values()))
    for result in results:
        if "correct" in result:
            result["newly_covered_rows"] = sorted(set(result["correct_rows"]) - covered, key=int)


def write_coverage_views(folder, rounds, predictions):
    write_json(folder / "question_coverage.json", coverage_by_question(predictions))
    lines = ["# Validation coverage progress", "",
             "New coverage is relative to all observations before each iteration.", ""]
    for snapshot in rounds:
        lines += [f"## Iteration {snapshot['iteration']}", ""]
        retired = snapshot.get("retired_groups", [])
        if retired:
            lines += [f"Retired after stagnation: {', '.join(retired)}.", ""]
        attempt = snapshot.get("group_attempt")
        if attempt:
            lines += [f"Group `{attempt['id']}` — {attempt['status']} ({attempt['count']}/50 questions).",
                      f"Focus: {attempt['focus']}", f"Rule: {attempt['condition']}", ""]
        updates = snapshot.get("group_updates", {})
        groups = snapshot["state"].get("groups", {})
        if groups:
            lines += ["| Group | State | Best harness | Correct / size | Change | Stale |",
                      "| --- | --- | --- | ---: | ---: | ---: |"]
            for name, group in groups.items():
                change = updates.get(name, {}).get("improvement")
                delta = f"+{change}" if change is not None else "—"
                state = ("retired" if not group["active"] else
                         "paused" if name in snapshot["state"]["paused"] else "active")
                lines.append(f"| {name} | {state} | {group['best_name']} | "
                             f"{group['best_correct']}/{len(group['rows'])} | {delta} | {group['stale']} |")
            lines.append("")
        lines += ["| Harness | Group | Correct / evaluated | New coverage | Question IDs |",
                  "| --- | --- | ---: | ---: | --- |"]
        for candidate in snapshot["candidates"]:
            rows = candidate.get("newly_covered_rows")
            if rows is None and candidate["name"] in predictions:
                earlier = set().union(*(observed_correct(predictions[item["name"]])
                                        for entry in rounds if entry["iteration"] < snapshot["iteration"]
                                        for item in entry["candidates"] if item["name"] in predictions))
                rows = sorted(observed_correct(predictions[candidate["name"]]) - earlier, key=int)
            group = candidate.get("group", "global")
            if rows is None:
                lines.append(f"| {candidate['name']} | {group} | {candidate['status']} | — | — |")
                continue
            ids = ", ".join(rows) or "—"
            lines.append(f"| {candidate['name']} | {group} | {candidate['correct']}/{candidate['total']} "
                         f"| {len(rows)} | {ids} |")
        lines.append("")
    atomic_text(folder / "coverage_progress.md", "\n".join(lines))
