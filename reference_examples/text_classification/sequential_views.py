"""Derived reports and the temporary, allow-listed proposer view."""

from __future__ import annotations

import json
import shutil
from fractions import Fraction
from statistics import mean

from adaptive_split import PROJECT, atomic_text, write_json
from benchmark import compute_pareto_frontier, get_model_short_name

DATASETS = ("LawBench", "Symptom2Disease", "USPTO")
PREFIXES = dict(zip(DATASETS, ("Law", "S2D", "USPTO")))
OVERALL = "Average"
METRICS = (OVERALL, *DATASETS)


def json_lines(rows):
    return "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows)


def question_id(dataset, index):
    return f"{PREFIXES[dataset]}-Q{index + 1:03}"


def summarize(candidates):
    history = []
    by_id = {}
    seen = set()
    correct_counts = {}
    for candidate in candidates:
        rows = candidate["rows"]
        indexed = {row["id"]: row for row in rows}
        parent_id = candidate["proposal"].get("parent_id")
        parent = by_id[parent_id]["indexed"] if parent_id else {}
        scores = {}
        changes = []
        for row in rows:
            qid = row["id"]
            old = correct_counts.get(qid, 0)
            new = row["was_correct"]
            if qid in parent and parent[qid]["was_correct"] != new:
                changes.append({
                    "id": qid, "dataset": row["dataset"], "parent_correct": not new,
                    "child_correct": new, "previous_correct": old,
                    "previous_evaluated": len(history),
                })
            correct_counts[qid] = old + new
        for dataset in DATASETS:
            items = [row for row in rows if row["dataset"] == dataset]
            solved = {row["id"] for row in items if row["was_correct"]}
            seen.update(solved)
            scores[dataset] = {
                "correct": len(solved), "total": len(items),
                "context": mean(row["context_len"] for row in items),
                "gains": sum(change["dataset"] == dataset and change["child_correct"] for change in changes),
                "losses": sum(change["dataset"] == dataset and change["parent_correct"] for change in changes),
                "first_correct": sum(correct_counts[qid] == 1 for qid in solved),
                "oracle": sum(row["id"] in seen for row in items),
            }
        rates = {dataset: Fraction(score["correct"], score["total"])
                 for dataset, score in scores.items()}
        rates[OVERALL] = mean(rates.values())
        item = {
            **candidate, "indexed": indexed, "scores": scores, "rates": rates,
            "context": mean(score["context"] for score in scores.values()),
            "changes": changes, "counts": correct_counts.copy(),
        }
        history.append(item)
        by_id[item["id"]] = item
    return history


def percent(rate):
    return f"{float(rate):.2%}"


def best_for(history, metric):
    best = max(item["rates"][metric] for item in history)
    return [item for item in history if item["rates"][metric] == best]


def score_text(item, metric):
    if metric == OVERALL:
        return percent(item["rates"][metric])
    score = item["scores"][metric]
    return f"{score['correct']}/{score['total']}"


def breakdown(item, field):
    return "/".join(str(item["scores"][dataset][field]) for dataset in DATASETS)


def write_reports(folder, history):
    if not history:
        return
    by_id = {item["id"]: item for item in history}
    result = [
        "# Candidate results", "",
        "Breakdown order: LawBench / Symptom2Disease / USPTO.",
        "",
        "| Candidate | Parent | LawBench | Symptom2Disease | USPTO | Average | Δ vs parent (pp) | "
        "Wrong → correct | Correct → wrong | First correct | Cumulative oracle | "
        "Context by dataset (chars) | Average context (chars) |",
        "|---|---|---:|---:|---:|---:|---:|---|---|---|---|---|---:|",
    ]
    for item in history:
        parent_id = item["proposal"].get("parent_id")
        delta = "—"
        if parent_id:
            delta = f"{float(item['rates'][OVERALL] - by_id[parent_id]['rates'][OVERALL]) * 100:+.2f}"
        contexts = "/".join(f"{item['scores'][dataset]['context']:.1f}" for dataset in DATASETS)
        cells = [
            item["id"], parent_id or "—", *(score_text(item, dataset) for dataset in DATASETS),
            score_text(item, OVERALL), delta,
            breakdown(item, "gains") if parent_id else "—",
            breakdown(item, "losses") if parent_id else "—",
            breakdown(item, "first_correct"), breakdown(item, "oracle"), contexts, f"{item['context']:.1f}",
        ]
        result.append("| " + " | ".join(cells) + " |")
    atomic_text(folder / "candidate_results.md", "\n".join(result) + "\n")

    lines = [
        "# Best scores", "",
        "| Metric | Candidate | Score | LawBench | Symptom2Disease | USPTO |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for metric in METRICS:
        for item in best_for(history, metric):
            cells = [metric, item["id"], score_text(item, metric),
                     *(score_text(item, dataset) for dataset in DATASETS)]
            lines.append("| " + " | ".join(cells) + " |")
    lines.extend(["", "## Record improvements", "",
                  "| Candidate | Metric | New record |", "|---|---|---:|"])
    records = {}
    for item in history:
        for metric in METRICS:
            rate = item["rates"][metric]
            if metric not in records or rate > records[metric]:
                records[metric] = rate
                lines.append(f"| {item['id']} | {metric} | {score_text(item, metric)} |")
    atomic_text(folder / "best.md", "\n".join(lines) + "\n")


def latest_report(history, iteration):
    seed = best_for(history, OVERALL)[0]
    current = next((item for item in reversed(history) if item["iteration"]), seed)
    parent_id = current["proposal"].get("parent_id")
    lines = [
        f"# Iteration {iteration}", "",
        f"Default parent: {current['id']}. Best overall: {score_text(seed, OVERALL)} "
        f"({', '.join(item['id'] for item in best_for(history, OVERALL))}).",
    ]
    if parent_id:
        parent = next(item for item in history if item["id"] == parent_id)
        lines.extend([
            f"Previous candidate: {current['id']}; evaluated parent: {parent_id}.",
            "", "Previous proposal: " + json.dumps(current["proposal"], ensure_ascii=False),
        ])
    else:
        parent = None
        lines.append("Seed evaluation. No parent–child comparison yet.")
    lines.extend([
        "", "| Dataset | Parent | Current | Best | Wrong → correct | Correct → wrong | First correct | Oracle |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for dataset in DATASETS:
        score = current["scores"][dataset]
        lines.append(
            f"| {dataset} | {score_text(parent, dataset) if parent else '—'} | "
            f"{score_text(current, dataset)} | {score_text(best_for(history, dataset)[0], dataset)} | "
            f"{score['gains']} | {score['losses']} | {score['first_correct']} | {score['oracle']}/{score['total']} |"
        )
    lines.append(f"\nCurrent average: {score_text(current, OVERALL)}"
                 + (f"; parent average: {score_text(parent, OVERALL)}." if parent else "."))
    lines.extend(["", "## Correctness changes", ""])
    if not current["changes"]:
        lines.append("No observed parent–child flips.")
    for change in current["changes"]:
        qid = change["id"]
        old = change["previous_correct"]
        count = change["previous_evaluated"]
        flip = "wrong → correct" if change["child_correct"] else "correct → wrong"
        lines.append(f"- [{qid}](questions/{change['dataset']}/{qid}.json): {flip}; "
                     f"{old}/{count} → {old + change['child_correct']}/{count + 1}.")
    for dataset in DATASETS:
        ids = [row["id"] for row in current["rows"] if row["dataset"] == dataset]
        counts = history[-1]["counts"]
        missed = [qid for qid in ids if not current["indexed"][qid]["was_correct"]]
        known = [f"{qid} ({counts[qid]}/{len(history)})" for qid in missed if counts[qid]]
        unsolved = [qid for qid in missed if not counts[qid]]
        lines.extend(["", f"## {dataset}", "",
                      f"- Previously solved, missed now ({len(known)}): " + (", ".join(known) or "—"),
                      f"- Never solved ({len(unsolved)}): " + (", ".join(unsolved) or "—")])
    return "\n".join(lines) + "\n"


def populate_proposer(workspace, history, datasets, iteration):
    shutil.copyfile(PROJECT / "sequential_instructions.md", workspace / "instructions.md")
    shutil.copyfile(PROJECT / "memory_system.py", workspace / "memory_system.py")
    (workspace / "runtime").mkdir()
    shutil.copyfile(PROJECT / "agents" / "fewshot_memory.py", workspace / "runtime" / "fewshot_memory.py")
    atomic_text(workspace / "latest.md", latest_report(history, iteration))
    proposal_history = []
    for item in history:
        destination = workspace / "candidates" / item["id"]
        destination.mkdir(parents=True)
        shutil.copyfile(item["source"], destination / "harness.py")
        write_json(destination / "proposal.json", item["proposal"])
        proposal_history.append({
            "id": item["id"], "iteration": item["iteration"], **item["proposal"],
            "scores": item["scores"], "average_accuracy": float(item["rates"][OVERALL]),
            "context_chars": item["context"], "proposal_file": f"candidates/{item['id']}/proposal.json",
        })
    atomic_text(workspace / "history.jsonl", json_lines(proposal_history))
    question_stats = []
    for dataset, splits in datasets.items():
        train = ({"input": row["input"], "label": row["target"]} for row in splits["train"])
        atomic_text(workspace / "training" / f"{dataset}.jsonl", json_lines(train))
        for index, row in enumerate(splits["val"]):
            qid = question_id(dataset, index)
            question_stats.append({
                "dataset": dataset, "id": qid, "correct": history[-1]["counts"][qid],
                "evaluated": len(history),
            })
            write_json(workspace / "questions" / dataset / f"{qid}.json", {
                "id": qid, "question": row.get("raw_question", row["input"]),
                "solver_answers": [
                    {"candidate": item["id"], "answer": item["indexed"][qid]["prediction"],
                     "was_correct": item["indexed"][qid]["was_correct"]}
                    for item in history
                ],
            })
    atomic_text(workspace / "question_stats.jsonl", json_lines(question_stats))


def export_compatibility(folder, history, model):
    if not history:
        return
    model_name = get_model_short_name(model)
    summary = {
        dataset: {
            item["id"]: {"accuracy": float(item["rates"][dataset]),
                         "memory_context_chars": item["scores"][dataset]["context"],
                         "model": model_name}
            for item in history
        }
        for dataset in DATASETS
    }
    write_json(folder / "summary.json", summary)
    best = 0.0
    evolution = []
    for item in history:
        acc = float(item["rates"][OVERALL]) * 100
        if item["iteration"]:
            evolution.append({
                "iteration": item["iteration"], "system": item["id"],
                "avg_val": round(acc, 1), "hypothesis": item["proposal"]["hypothesis"],
                "delta": round(acc - best, 1), "outcome": f"{acc:.1f}% ({acc - best:+.1f})",
            })
        best = max(best, acc)
    atomic_text(folder / "evolution_summary.jsonl", json_lines(evolution))
    frontier = {}
    for dataset in DATASETS:
        best = min(best_for(history, dataset), key=lambda item: item["scores"][dataset]["context"])
        frontier[dataset] = {
            "best_system": best["id"], "accuracy": float(best["rates"][dataset]) * 100,
            "ctx_len": best["scores"][dataset]["context"],
        }
    frontier["_pareto"] = [
        {"system": name, "val_accuracy": round(float(acc) * 100, 1), "ctx_len": context}
        for name, acc, context in compute_pareto_frontier([
            (item["id"], item["rates"][OVERALL], item["context"]) for item in history
        ])
    ]
    write_json(folder / "frontier_val.json", frontier)


def write_pareto_plots(folder, history):
    from plot_pareto import plot_pareto

    if not history:
        return
    for metric in METRICS:
        dataset = None if metric == OVERALL else metric
        points = [
            {"system": item["id"], "iteration": item["iteration"],
             "accuracy": float(item["rates"][metric]) * 100,
             "context_len": item["scores"][dataset]["context"] if dataset else item["context"],
             "baseline": item["iteration"] == 0, "complete": True}
            for item in history
        ]
        filename = "accuracy_context_pareto" + (f"_{dataset.lower()}" if dataset else "") + ".svg"
        plot_pareto(points, folder / filename, show=False, dataset=dataset)
