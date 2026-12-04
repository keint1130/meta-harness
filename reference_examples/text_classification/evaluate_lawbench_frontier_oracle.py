"""Re-evaluate the saved lawbench-all-01 frontier and report its test oracle."""

import argparse
import hashlib
import json
import os
import random
from pathlib import Path


PROJECT = Path(__file__).resolve().parent
RUN = PROJECT / "logs" / "lawbench-all-01"
BASELINES = {"no_memory", "fewshot_all"}
MODEL_DIR = "gpt-oss-120b"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, result):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RUN / "frontier-test-oracle")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    frontier = read_json(RUN / "frontier_val.json")["_pareto"]
    names = [entry["system"] for entry in frontier if entry["system"] not in BASELINES]
    if not names or len(names) != len(set(names)):
        raise ValueError("Expected a nonempty frontier with unique generated harness names.")

    jobs = []
    for name in names:
        relative = Path("LawBench") / name / MODEL_DIR
        old_test = read_json(RUN / "results" / relative / "test.json")
        state = (RUN / relative / "memory.json").read_bytes()
        source = PROJECT / old_test["memory"]
        jobs.append((name, old_test, state, digest(source.read_bytes())))
    if {job[1]["total"] for job in jobs} != {100} or len({job[1]["seed"] for job in jobs}) != 1:
        raise ValueError("The saved test results must share one seed and 100 test questions.")
    print(f"LawBench: {len(names)} frontier harnesses, 100 test questions each", flush=True)
    for name, old_test, _, _ in jobs:
        print(f"  {name}: original test {old_test['correct']}/100", flush=True)
    if args.dry_run:
        return

    output = args.output.resolve()
    cache = output / "response-cache"
    os.environ["TEXT_CLASSIFICATION_LLM_CACHE_DIR"] = str(cache)
    os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    harmony_cache = Path.home() / "AppData" / "Local" / "Temp" / "tiktoken-rs-cache"
    if harmony_cache.is_dir():
        os.environ.setdefault("TIKTOKEN_RS_CACHE_DIR", str(harmony_cache))

    from .data import load_dataset_splits_3way
    from .inner_loop import evaluate_memory, load_config, load_memory_system
    from .llm import LLM

    seed = jobs[0][1]["seed"]
    _, _, questions, evaluator = load_dataset_splits_3way(
        "LawBench", num_train=200, num_val=50, num_test=100, shuffle_seed=seed
    )
    test_file = PROJECT / "data" / "crime_prediction" / "test.jsonl"
    test_data = test_file.read_bytes()
    original_questions = [json.loads(line)["question"] for line in test_data.splitlines() if line.strip()]
    source_rows = list(range(1, len(original_questions) + 1))
    random.Random(seed).shuffle(source_rows)
    source_rows = source_rows[:100]
    if len(questions) != 100 or [original_questions[i - 1] for i in source_rows] != [
        question["raw_question"] for question in questions
    ]:
        raise ValueError("Cannot align the evaluation order with the original test rows.")
    row_keys = [
        {"source_row": row, "question_sha256": digest(question["raw_question"].encode("utf-8"))}
        for row, question in zip(source_rows, questions, strict=True)
    ]
    config = load_config()
    temperature = config["inner_loop"]["temperature"]
    output.mkdir(parents=True, exist_ok=True)
    results = {}
    for name, original, state, source_sha in jobs:
        result_path = output / f"{name}.json"
        identity = {
            "harness": name,
            "model": original["model"],
            "seed": seed,
            "temperature": temperature,
            "test_sha256": digest(test_data),
            "memory_sha256": digest(state),
            "harness_sha256": source_sha,
        }
        if result_path.is_file():
            result = read_json(result_path)
            predictions = result["predictions"]
            if result["identity"] != identity or [
                {key: p[key] for key in row_key} for p, row_key in zip(predictions, row_keys, strict=True)
            ] != row_keys or any(type(p["was_correct"]) is not bool for p in predictions):
                raise ValueError(f"Saved results do not match this evaluation: {result_path}")
            results[name] = predictions
            print(f"{name}: resumed from saved correctness", flush=True)
            continue

        if not os.environ.get("OPENROUTER_API_KEY"):
            parser.exit(2, "OPENROUTER_API_KEY is required to run the remaining evaluations.\n")
        print(f"{name}: evaluating 100 questions", flush=True)
        with LLM(model=original["model"], temperature=temperature) as llm:
            harness = load_memory_system(original["memory"], llm)
            harness.set_state(state.decode("utf-8"))
            # These harnesses initialize a shared retrieval index on first use.
            # Build it before their parallel predictions begin.
            harness._rebuild_index()
            evaluated = evaluate_memory(harness, questions, evaluator)
            usage = llm.get_usage()
        predictions = [
            {**key, "was_correct": prediction["was_correct"]}
            for key, prediction in zip(row_keys, evaluated["predictions"], strict=True)
        ]
        write_json(result_path, {
            "identity": identity, "total": 100, "correct": evaluated["correct"],
            "accuracy": evaluated["accuracy"], "llm_usage": usage, "predictions": predictions,
        })
        results[name] = predictions
        print(f"{name}: {evaluated['correct']}/100", flush=True)

    per_question = []
    for i, key in enumerate(row_keys):
        correct_harnesses = [name for name in names if results[name][i]["was_correct"]]
        per_question.append({**key, "correct_harnesses": correct_harnesses, "was_correct": bool(correct_harnesses)})
    correct = sum(p["was_correct"] for p in per_question)
    path = output / "oracle.json"
    write_json(path, {
        "run": RUN.name, "evaluation": "frontier test rerun", "harnesses": names,
        "total": 100, "correct": correct, "accuracy": correct / 100,
        "per_harness_correct": {name: sum(p["was_correct"] for p in results[name]) for name in names},
        "predictions": sorted(per_question, key=lambda p: p["source_row"]),
    })
    print(f"Oracle: {correct}/100 ({correct:.1f}%). Saved to {path}", flush=True)


if __name__ == "__main__":
    main()
