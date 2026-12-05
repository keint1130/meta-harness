"""One proposed harness per iteration, evaluated on three fixed search splits."""

from __future__ import annotations

import ast
import hashlib
import json
import re
import subprocess
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from threading import Event, Thread

from adaptive_split import NAME, PROJECT, atomic_text, extended_path, files_hash, read_json, run_lock, write_json
from adaptive_split_backend import PROPOSER_MODEL
from sequential_backend import PROPOSAL_FIELDS, SequentialBackend, SolverProviderError
from sequential_views import (
    DATASETS, OVERALL, best_for, export_compatibility, json_lines, populate_proposer,
    question_id, summarize, write_pareto_plots, write_reports,
)

BASELINES = ("no_memory", "fewshot_all")
REQUIRED_SIZES = {
    "LawBench": (200, 50, 100), "Symptom2Disease": (200, 50, 212), "USPTO": (50, 30, 100),
}
VERSIONED_FILES = (
    "sequential_search.py", "sequential_views.py", "sequential_backend.py", "sequential_worker.py",
    "sequential_instructions.md", "inner_loop.py", "memory_system.py", "llm.py",
    "adaptive_split_backend.py", "adaptive_split.Dockerfile", "pyproject.toml", "uv.lock",
    "benchmark.py", "plot_pareto.py",
)
# The pre-structured-output release used the same solver, scorer, and baseline
# inputs. Only its pre-proposal checkpoint can be upgraded in place.
PRE_STRUCTURED_OUTPUT_HASHES = {
    "sequential_search.py": "0d6f694aa0a9906a83dd3465064e053a3d3f7a62401badd0f887df4c2ac86321",
    "sequential_backend.py": "618d3b9c09be468afe26a4d068c37f190b56b1d9f3e9a4c981a617cd88cee09d",
    "sequential_instructions.md": "eff3f4801996125f68555166187cbaadd975e11695b2aec6483db46aae154728",
}
PRE_PROVIDER_DIAGNOSTICS_HASHES = {
    "sequential_search.py": "b3c3af845708ac861390ebb3462402b05e1123c1fefa238ce41c2a1dbff7a8f2",
    "sequential_backend.py": "a0df7dbdb3e0fe76d3cfcd079e2900221154a5b7ed7faddbd57afb02c683545f",
    "sequential_worker.py": "93f89f626e0bbdef81c2127c4f8ad6c17e6667d7831520f2630b7d3aea1f27aa",
}
MANIFEST_VERSION = 3
QUESTION_ID = re.compile(r"\b(?:Law|S2D|USPTO)-Q\d{3}\b", re.IGNORECASE)
DATASET_NAME = re.compile(
    r"law[\W_]*bench|symptom[\W_]*2[\W_]*disease|uspto|(?<![a-z0-9])s2d(?![a-z0-9])",
    re.IGNORECASE,
)
CANDIDATE_ID = re.compile(r"H\d{3,}")


def log(folder, event, **values):
    path = folder / "events.jsonl"
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json_lines([{"timestamp": datetime.now(timezone.utc).isoformat(),
                                  "event": event, **values}]))


@contextmanager
def progress(message, *, interval=30):
    started = time.monotonic()
    print(f"{message}: started", flush=True)
    done = Event()

    def heartbeat():
        while not done.wait(interval):
            print(f"{message}: running ({time.monotonic() - started:.0f}s elapsed)", flush=True)

    reporter = Thread(target=heartbeat, daemon=True)
    reporter.start()
    try:
        yield
    except BaseException:
        print(f"{message}: interrupted after {time.monotonic() - started:.1f}s", flush=True)
        raise
    else:
        print(f"{message}: completed in {time.monotonic() - started:.1f}s", flush=True)
    finally:
        done.set()
        reporter.join()


def settings_for(args, config):
    inner = config["inner_loop"]
    raw_sizes = config["dataset"]
    sizes = {
        dataset: {split: raw_sizes.get("overrides", {}).get(dataset, {}).get(f"num_{split}",
                                                                            raw_sizes[f"num_{split}"])
                  for split in ("train", "val", "test")}
        for dataset in DATASETS
    }
    if any(tuple(sizes[dataset].values()) != required for dataset, required in REQUIRED_SIZES.items()):
        raise ValueError("Sequential search requires the fixed LawBench, S2D, and USPTO split sizes.")
    if inner["mode"] != "offline" or inner["num_epochs"] != 1:
        raise ValueError("Sequential search requires one offline training pass.")
    entry = next((row for row in config["models"] if row["model"] == args.model), {})
    if not args.model:
        raise ValueError("A solver model is required.")
    return {
        "model": args.model, "api_base": entry.get("api_base"), "proposer_model": PROPOSER_MODEL,
        "seed": inner["seed"], "batch_size": inner["batch_size"], "temperature": inner.get("temperature"),
        "prediction_workers": min(4, config.get("benchmark", {}).get("concurrency", 4)),
        "sizes": sizes, "training": {"mode": "offline", "epochs": 1},
    }


def load_datasets(settings, splits):
    import random

    from data.api import _with_context
    from data.loaders import load_mce_dataset

    datasets = {}
    for dataset in DATASETS:
        datasets[dataset] = {}
        for split in splits:
            examples = _with_context(load_mce_dataset(dataset, split=split))
            size = settings["sizes"][dataset][split]
            if len(examples) != size:
                raise ValueError(f"Expected {size} examples in {dataset}/{split}; found {len(examples)}.")
            random.Random(settings["seed"]).shuffle(examples)
            datasets[dataset][split] = examples
    return datasets


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def initialize_manifest(folder, settings, datasets, iterations):
    path = folder / "manifest.json"
    hashes = files_hash([PROJECT / name for name in VERSIONED_FILES])
    hashes.update({f"agents/{name}": value for name, value in files_hash(
        [PROJECT / "agents" / f"{name}.py" for name in (*BASELINES, "fewshot_memory")]
    ).items()})
    hashes.update({f"data/{name}": value for name, value in files_hash(
        sorted((PROJECT / "data").glob("*.py"))
    ).items()})
    identity = {"settings": settings, "data_hash": digest(datasets), "source_hash": hashes}
    if path.exists():
        old = read_json(path)
        if old["settings"] != settings or old["data_hash"] != identity["data_hash"]:
            raise ValueError("Run inputs changed. Use the original inputs or a new --run-name.")
        if old["source_hash"] == hashes:
            return
        previous = old["source_hash"]
        changed = {name: previous.get(name) for name in hashes.keys() | previous.keys()
                   if hashes.get(name) != previous.get(name)}
        previous_schema = old.get("schema_version")
        compatible = previous_schema == 2 and changed == PRE_PROVIDER_DIAGNOSTICS_HASHES
        if previous_schema == 1:
            compatible = changed == (PRE_PROVIDER_DIAGNOSTICS_HASHES | PRE_STRUCTURED_OUTPUT_HASHES)
            compatible &= not any(CANDIDATE_ID.fullmatch(file.parent.name)
                                  for file in (folder / "candidates").glob("*/proposal.json"))
            compatible &= not (folder / "final_eval" / "selection.json").exists()
        if not compatible:
            raise ValueError("Run inputs changed. Use the original inputs or a new --run-name.")
        upgrades = [*old.get("protocol_upgrades", []),
                    {"previous_schema": previous_schema, "previous_source_hashes": changed}]
        write_json(path, {**old, **identity, "schema_version": MANIFEST_VERSION, "protocol_upgrades": upgrades})
        log(folder, "run_protocol_upgraded", previous_schema=previous_schema, schema=MANIFEST_VERSION)
        print("Updated the run protocol. Reusing saved proposals, training states, and evaluations.", flush=True)
        return
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT, capture_output=True, text=True)
    write_json(path, {**identity, "git_head": head.stdout.strip(),
                      "initial_candidate_budget": iterations, "schema_version": MANIFEST_VERSION})


def read_rows(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def expected_ids(datasets, split):
    return [question_id(dataset, index) for dataset in DATASETS
            for index in range(len(datasets[dataset][split]))]


def validate_prediction_rows(rows, allowed):
    ids = [row["id"] for row in rows]
    if len(ids) != len(set(ids)) or any(qid not in allowed for qid in ids):
        raise ValueError("Saved evaluation contains duplicate or unknown problem IDs.")


def candidate_record(path, datasets):
    proposal_path = path / "proposal.json"
    if not proposal_path.is_file():
        return None
    proposal = read_json(proposal_path)
    iteration = proposal.pop("iteration")
    source_hash = proposal.pop("source_sha256")
    source = path / "harness.py"
    if files_hash([source])[source.name] != source_hash:
        raise ValueError(f"Candidate code changed after submission: {path.name}.")
    rows = read_rows(path / "predictions.jsonl")
    ids = set(expected_ids(datasets, "val"))
    validate_prediction_rows(rows, ids)
    if len(rows) != len(ids):
        return None
    return {"id": path.name, "iteration": iteration, "source": source, "proposal": proposal, "rows": rows}


def completed(folder, datasets):
    candidates = []
    for path in (folder / "candidates").iterdir():
        if path.name not in BASELINES and not CANDIDATE_ID.fullmatch(path.name):
            continue
        record = candidate_record(path, datasets)
        if record:
            candidates.append(record)
    return sorted(candidates, key=lambda item: (item["iteration"], item["id"]))


def save_proposal(path, source, proposal, iteration):
    atomic_text(path / "harness.py", source)
    source_hash = files_hash([path / "harness.py"])["harness.py"]
    write_json(path / "proposal.json", {
        **proposal, "iteration": iteration, "source_sha256": source_hash,
    })


def uses_standard_extractor(nodes):
    names = {
        alias.asname or alias.name
        for node in nodes
        if isinstance(node, ast.ImportFrom) and node.module == "memory_system"
        for alias in node.names if alias.name == "extract_json_field"
    }
    for node in nodes:
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name) or node.func.id not in names:
            continue
        field = (node.args[1] if len(node.args) > 1
                 else next((keyword.value for keyword in node.keywords if keyword.arg == "field"), None))
        if isinstance(field, ast.Constant) and field.value == "final_answer":
            return True
    return False


def validate_proposal(proposal, history, datasets):
    fields = {*PROPOSAL_FIELDS, "code"}
    if not isinstance(proposal, dict) or set(proposal) != fields:
        raise ValueError("Proposal must contain exactly the documented fields and one code string.")
    if any(not isinstance(proposal[field], str) or not proposal[field].strip() for field in fields):
        raise ValueError("Every proposal field must be a nonempty string.")
    if proposal["parent_id"] not in {candidate["id"] for candidate in history}:
        raise ValueError("The selected parent has no completed evaluation.")
    source = proposal["code"]
    if len(source) > 150_000:
        raise ValueError("Candidate code exceeds 150,000 characters.")
    tree = ast.parse(source)
    fingerprint = ast.dump(tree)
    if any(ast.dump(ast.parse(item["source"].read_text(encoding="utf-8"))) == fingerprint
           for item in history):
        raise ValueError("Candidate code duplicates a harness that was already evaluated.")
    nodes = list(ast.walk(tree))
    literals = " ".join(str(node.value) for node in nodes
                        if isinstance(node, ast.Constant) and isinstance(node.value, str))
    haystack = " ".join(literals.casefold().split())
    if QUESTION_ID.search(source) or QUESTION_ID.search(literals):
        raise ValueError("Candidate code contains a search problem ID.")
    if DATASET_NAME.search(source) or DATASET_NAME.search(literals):
        raise ValueError("Candidate code, comments, and prompts must omit benchmark dataset names.")
    for splits in datasets.values():
        for example in splits["val"]:
            question = example.get("raw_question", example["input"])
            normalized = " ".join(question.casefold().split())
            if len(normalized) >= 24 and normalized in haystack:
                raise ValueError("Candidate code contains a verbatim search problem.")
            variants = [question, normalized, example["input"]]
            for text in variants:
                for algorithm in (hashlib.md5, hashlib.sha1, hashlib.sha256):
                    if algorithm(text.encode()).hexdigest() in haystack:
                        raise ValueError("Candidate code contains a search problem hash.")
    if any(isinstance(node, ast.FunctionDef) and node.name == "predict" for node in nodes):
        if not uses_standard_extractor(nodes):
            raise ValueError('Custom predict must use extract_json_field(response, "final_answer").')
    return source, {field: proposal[field] for field in PROPOSAL_FIELDS}


def score_predictions(dataset, examples, predictions):
    from data import get_evaluator

    if not isinstance(predictions, list) or len(predictions) != len(examples):
        raise ValueError(f"Solver returned an unexpected number of predictions for {dataset}.")
    evaluator = get_evaluator(dataset)
    rows = []
    for index, (example, row) in enumerate(zip(examples, predictions, strict=True)):
        if (not isinstance(row, dict) or not isinstance(row.get("prediction"), str)
                or type(row.get("context_len")) is not int or row["context_len"] < 0):
            raise ValueError("Solver returned a malformed prediction.")
        answer = row["prediction"]
        outcome = evaluator(answer, example["target"])
        ok = outcome["was_correct"] if isinstance(outcome, dict) else bool(outcome)
        rows.append({"dataset": dataset, "id": question_id(dataset, index), "prediction": answer,
                     "was_correct": ok, "context_len": row["context_len"]})
    return rows


def solve_with_diagnostics(folder, backend, source, dataset, split, request):
    try:
        return backend.solve(source, request)
    except SolverProviderError as exc:
        log(folder, "solver_provider_failed", candidate=source.parent.name, dataset=dataset,
            split=split, phase=request["phase"], **exc.details)
        raise


def evaluate(folder, destination, candidate, datasets, backend, settings, split):
    source = candidate / "harness.py"
    predictions = destination / "predictions.jsonl"
    rows = read_rows(predictions)
    validate_prediction_rows(rows, set(expected_ids(datasets, split)))
    for dataset in DATASETS:
        samples = datasets[dataset][split]
        expected = {question_id(dataset, index) for index in range(len(samples))}
        saved = {row["id"] for row in rows if row["dataset"] == dataset}
        if saved == expected:
            print(f"[{candidate.name}] {dataset} {split}: reusing {len(samples)} predictions", flush=True)
            continue
        if saved:
            raise ValueError(f"Saved dataset block is incomplete: {dataset}.")
        state_path = candidate / "trained" / f"{dataset}.json"
        if not state_path.exists():
            if split != "val":
                raise ValueError(f"Trained memory is missing for {candidate.name}/{dataset}.")
            log(folder, "training_started", candidate=candidate.name, dataset=dataset)
            started = time.monotonic()
            train = datasets[dataset]["train"]
            with progress(f"[{candidate.name}] {dataset} training ({len(train)} examples)"):
                state, usage = solve_with_diagnostics(folder, backend, source, dataset, split, {
                    "phase": "train", "examples": train, "batch_size": settings["batch_size"],
                })
            if not isinstance(state, str):
                raise ValueError("Candidate memory must serialize to a string.")
            write_json(state_path, state)
            log(folder, "training_completed", candidate=candidate.name, dataset=dataset,
                seconds=time.monotonic() - started, usage=usage)
        log(folder, "evaluation_started", candidate=candidate.name, dataset=dataset, split=split)
        started = time.monotonic()
        with progress(f"[{candidate.name}] {dataset} {split} evaluation ({len(samples)} questions)"):
            result, usage = solve_with_diagnostics(folder, backend, source, dataset, split, {
                "phase": "predict", "state": read_json(state_path),
                "inputs": [example["input"] for example in samples],
                "max_workers": settings["prediction_workers"],
            })
            rows.extend(score_predictions(dataset, samples, result))
            atomic_text(predictions, json_lines(rows))
        log(folder, "evaluation_completed", candidate=candidate.name, dataset=dataset, split=split,
            seconds=time.monotonic() - started, usage=usage)
    return rows


def publish(folder, history, settings, *, plots=False):
    write_reports(folder, history)
    export_compatibility(folder, history, settings["model"])
    if plots:
        write_pareto_plots(folder, history)


def run_search(folder, backend, settings, datasets, iterations):
    if (folder / "final_eval" / "selection.json").exists():
        raise ValueError("The final candidate is frozen. Use a new run for further search.")
    root = folder / "candidates"
    root.mkdir(exist_ok=True)
    for name in BASELINES:
        path = root / name
        if not (path / "proposal.json").exists():
            seed_code = (PROJECT / "agents" / f"{name}.py").read_text(encoding="utf-8")
            save_proposal(path, seed_code, {"parent_id": None, "hypothesis": "Fixed baseline"}, 0)
        if not candidate_record(path, datasets):
            evaluate(folder, path, path, datasets, backend, settings, "val")
        else:
            print(f"[{name}] Reusing completed baseline", flush=True)
    history = summarize(completed(folder, datasets))
    publish(folder, history, settings)
    first = max(item["iteration"] for item in history) + 1
    for iteration in range(first, first + iterations):
        name = f"H{iteration:03}"
        path = root / name
        if not (path / "proposal.json").is_file():
            started = time.monotonic()
            log(folder, "proposer_started", candidate=name, history=[item["id"] for item in history],
                instructions_sha256=files_hash([PROJECT / "sequential_instructions.md"])["sequential_instructions.md"],
                report_sha256=files_hash([PROJECT / "sequential_views.py"])["sequential_views.py"])
            with progress(f"[{name}] Proposer"):
                result, usage = backend.propose_once(
                    lambda workspace: populate_proposer(workspace, history, datasets, iteration)
                )
                log(folder, "proposer_completed", candidate=name, seconds=time.monotonic() - started, usage=usage)
                source, proposal = validate_proposal(result, history, datasets)
                save_proposal(path, source, proposal, iteration)
        else:
            print(f"[{name}] Resuming saved proposal", flush=True)
        evaluate(folder, path, path, datasets, backend, settings, "val")
        history = summarize(completed(folder, datasets))
        publish(folder, history, settings)
        log(folder, "candidate_completed", candidate=name)
        print(f"{name} completed. See {folder / 'candidate_results.md'}", flush=True)
    publish(folder, history, settings, plots=True)


def finalize(folder, backend, settings, datasets):
    root = folder / "candidates"
    candidates = completed(folder, datasets)
    if not any(item["iteration"] for item in candidates):
        raise ValueError("Complete at least one candidate before final evaluation.")
    if any((path / "proposal.json").is_file() and not candidate_record(path, datasets)
           for path in root.iterdir() if CANDIDATE_ID.fullmatch(path.name)):
        raise ValueError("Complete the pending candidate before selecting a final harness.")
    history = summarize(candidates)
    final = folder / "final_eval"
    selection = final / "selection.json"
    if not selection.exists():
        best = best_for(history, OVERALL)[0]
        write_json(selection, {"candidate": best["id"], "search_accuracy": float(best["rates"][OVERALL])})
    selected = read_json(selection)["candidate"]
    print(f"[{selected}] Final evaluation selected", flush=True)
    test = load_datasets(settings, ("test",))
    test_fingerprint = final / "dataset.sha256"
    fingerprint = digest(test)
    if test_fingerprint.exists() and test_fingerprint.read_text(encoding="utf-8") != fingerprint:
        raise ValueError("Held-out data changed after the final candidate was selected.")
    atomic_text(test_fingerprint, fingerprint)
    rows = evaluate(folder, final, root / selected, test, backend, settings, "test")
    results = summarize([{"id": selected, "proposal": {}, "rows": rows}])[0]
    write_json(final / "summary.json", {
        "candidate": selected, "average_accuracy": float(results["rates"][OVERALL]),
        "datasets": {dataset: {key: results["scores"][dataset][key] for key in ("correct", "total", "context")}
                     for dataset in DATASETS},
    })
    print(f"Final evaluation saved to {final / 'summary.json'}", flush=True)


def run_experiment(args, config):
    if not args.run_name or not NAME.fullmatch(args.run_name):
        raise ValueError("Use --run-name with letters, numbers, underscores, or hyphens.")
    folder = extended_path(PROJECT / "logs" / "sequential-search" / args.run_name)
    settings = settings_for(args, config)
    with run_lock(folder):
        print(f"Sequential search run: {args.run_name}", flush=True)
        datasets = load_datasets(settings, ("train", "val"))
        if args.test and not (folder / "manifest.json").exists():
            raise ValueError("Final evaluation requires an existing named run.")
        initialize_manifest(folder, settings, datasets, args.iterations)
        backend = SequentialBackend(settings, args.propose_timeout)
        try:
            if args.test:
                finalize(folder, backend, settings, datasets)
            else:
                run_search(folder, backend, settings, datasets, args.iterations)
        except (Exception, KeyboardInterrupt) as exc:
            log(folder, "run_interrupted", error_type=type(exc).__name__)
            raise
