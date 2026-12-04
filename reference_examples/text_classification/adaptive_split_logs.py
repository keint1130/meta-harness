"""Export adaptive search artifacts in the original benchmark log layout."""

import json
from collections import defaultdict

from adaptive_split import SIZES, aggregate, atomic_text, read_json, read_predictions, saved_context_chars, write_json
from benchmark import get_model_short_name, print_frontier, run_dir


def result_record(folder, settings, name, scores, split, context_chars, *, usage_parts=None):
    job = folder / "evaluations" / name
    state = job / "trained.json"
    trained = read_json(state) if state.exists() else {}
    if usage_parts is not None:
        parts = usage_parts
    elif split == "val":
        parts = [trained.get("usage", {}), *(read_json(p) for p in (job / "usage").glob("search-*.json"))]
    else:
        parts = [read_json(p) for p in (job / "usage").glob("test_*-*.json")]
    record = {
        **{key: scores[key] for key in ("accuracy", "correct", "total")},
        "dataset": "LawBench",
        "memory": f"agents/{name}.py",
        "model": settings["model"],
        "seed": settings["seed"],
        "mode": settings["inner_loop"]["mode"],
        "num_epochs": settings["inner_loop"]["num_epochs"],
        "memory_context_chars": context_chars,
    }
    timestamps = [item["timestamp"] for item in parts if "timestamp" in item]
    if timestamps:
        record["timestamp"] = max(timestamps)
    runtimes = [item["runtime_seconds"] for item in parts if "runtime_seconds" in item]
    if runtimes:
        record["runtime_seconds"] = round(sum(runtimes), 2)
    for key in ("calls", "input_tokens", "output_tokens"):
        record[f"llm_{key}"] = sum(item.get(key, 0) for item in parts)
    record["llm_total_tokens"] = record["llm_input_tokens"] + record["llm_output_tokens"]
    return record, trained


def write_validation_logs(folder, settings, candidate):
    name = candidate["name"]
    destination = run_dir(folder, "LawBench", name, get_model_short_name(settings["model"]), settings["seed"])
    result_file = destination / ("group_val.json" if candidate.get("group") else "val.json")
    if result_file.exists():
        return
    ctx = candidate.get("memory_context_chars")
    if ctx is None:
        ctx = saved_context_chars(folder / "evaluations", candidate)
    if ctx is None:
        return
    record, trained = result_record(folder, settings, name, candidate, "val", ctx)
    if candidate.get("group"):
        record["group"] = candidate["group"]
    if "state" in trained:
        atomic_text(destination / "memory.json", trained["state"])
    job = folder / "evaluations" / name
    training_log = job / "training_log.jsonl"
    if training_log.exists():
        trace = training_log.read_text(encoding="utf-8").splitlines()
    else:
        meta = {"type": "meta", "t": 0.0, "memory": name}
        meta.update({key: record[key] for key in ("dataset", "model", "seed", "mode", "num_epochs")})
        trace = [json.dumps(meta)]
    predictions = read_predictions(job, "val")
    rows = candidate.get("evaluated_rows", predictions)
    for row in rows:
        prediction = predictions[row]
        trace.append(json.dumps({
            "type": "val_prediction", "row": row, "pred": prediction["prediction"],
            "tgt": prediction["target"], "ok": prediction["was_correct"],
            "context_len": prediction.get("context_len"), "prompt_text": prediction.get("prompt_text"),
        }))
    timing = {"t": record["runtime_seconds"]} if "runtime_seconds" in record else {}
    trace.append(json.dumps({
        "type": "val_epoch", **timing, "epoch": record["num_epochs"] - 1,
        "val_acc": record["accuracy"], "val_correct": record["correct"], "val_total": record["total"],
    }))
    trace.append(json.dumps({
        "type": "done", **timing, "train_acc": 0.0, "train_correct": 0, "train_total": SIZES["train"],
        "val_acc": record["accuracy"], "test_acc": None,
        **{key: value for key, value in record.items()
           if key in ("runtime_seconds", "memory_context_chars", "llm_calls", "llm_input_tokens", "llm_output_tokens")},
    }))
    atomic_text(destination / "log.jsonl", "\n".join(trace) + "\n")
    write_json(result_file, record)


def write_test_logs(folder, settings, final):
    results = folder / "results"
    single = final["single"]["name"]
    scores = {single: final["single_test"]}
    if final["pair"] is not None:
        pair = final["pair"]
        test = final["pair_results"]["test"]
        scores[pair["name"]] = test
        scores.setdefault(pair["anchor"], test["anchor_alone"])
    for name, result in scores.items():
        context = result.get("memory_context_chars")
        if context is None:
            continue
        record, _ = result_record(folder, settings, name, result, "test", context)
        destination = run_dir(results, "LawBench", name, get_model_short_name(settings["model"]), settings["seed"])
        write_json(destination / "test.json", record)
    if "routed_test" in final:
        write_portfolio_test_log(folder, settings, final)
    print_frontier(folder, results, metric="test")


def write_portfolio_test_log(folder, settings, final):
    from adaptive_portfolio_routing import routing_counts

    name = "portfolio-routed"
    routed = final["routed_test"]
    predictions = folder / "test_predictions"
    anchor = read_predictions(predictions, final["single"]["name"])
    assignments = defaultdict(list)
    for row, harness in routed["assignments"].items():
        assignments[harness].append(row)

    groups = {}
    for harness, ids in assignments.items():
        observed = anchor if harness == final["single"]["name"] else read_predictions(predictions, harness)
        rows = {row: observed[row] for row in ids}
        groups[harness] = {
            **aggregate(rows),
            "rescued": sum(not anchor[row]["was_correct"] and rows[row]["was_correct"] for row in ids),
            "lost": sum(anchor[row]["was_correct"] and not rows[row]["was_correct"] for row in ids),
        }
    if (sum(group["total"] for group in groups.values()) != routed["total"]
            or sum(group["correct"] for group in groups.values()) != routed["correct"]):
        raise ValueError("Saved test predictions do not match the frozen routed result.")

    usage = final["test_usage"]
    record, _ = result_record(folder, settings, name, routed, "test", routed["memory_context_chars"],
                              usage_parts=[usage["test_selected"]])
    members = final["portfolio"]["accepted"]
    counts = routing_counts(routed["assignments"], members)
    record.update(memory=name, members=members, routing_counts=counts, routed_groups=groups,
                  rescued=sum(group["rescued"] for group in groups.values()),
                  lost=sum(group["lost"] for group in groups.values()), jev_usage=usage["jev"])
    destination = run_dir(folder / "results", "LawBench", name,
                          get_model_short_name(settings["model"]), settings["seed"])
    write_json(destination / "test.json", record)
    print(f"Portfolio routed test: {record['correct']}/{record['total']} "
          f"(rescued {record['rescued']}, lost {record['lost']} vs {final['single']['name']}).")
    for harness, count in counts.items():
        print(f"  {harness}: {count} assigned questions, {groups.get(harness, {}).get('correct', 0)} correct")
