"""Train once and persist each completed LawBench prediction from the solver container."""

from __future__ import annotations

import random
import time
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from .adaptive_split import INVALID_HARNESS_EXIT, SIZES, InvalidHarness, read_json, write_json
from .data.api import _with_context
from .data.evaluators import get_evaluator
from .data.loaders import load_mce_dataset
from .inner_loop import JSONLLogger, evaluate_memory, load_memory_system, run_inner_loop
from .llm import LLM


def examples(split, seed, expected_size=None):
    data = _with_context(load_mce_dataset("LawBench", split=split))
    expected_size = SIZES[split] if expected_size is None else expected_size
    if len(data) != expected_size:
        raise ValueError(f"Expected {expected_size} LawBench {split} examples.")
    random.Random(seed).shuffle(data)
    return data


def usage(llm):
    result = llm.get_usage()
    return {**{key: result[key] for key in ("calls", "input_tokens", "output_tokens")},
            "cost_usd": llm.total_cost}


def run(request, output):
    started = time.monotonic()
    settings = request["settings"]
    seed = settings["seed"]
    split = request["split"]
    row_ids = request["rows"]
    run_settings = settings["inner_loop"]
    evaluator = get_evaluator("LawBench")
    llm = LLM(model=settings["model"], api_base=settings["api_base"],
              temperature=run_settings["temperature"])
    before = usage(llm)
    try:
        memory = load_memory_system(f"agents/{request['name']}.py", llm)
    except (ImportError, AttributeError, TypeError, ValueError) as exc:
        raise InvalidHarness(f"Failed to load {request['name']}: {type(exc).__name__}") from exc
    trained = output / "trained.json"
    if trained.exists():
        memory.set_state(read_json(trained)["state"])
    else:
        if split != "val":
            raise ValueError("Test evaluation requires a saved trained state.")
        train = (examples("train", seed, request["train_size"])
                 if "train_size" in request else examples("train", seed))
        logger = JSONLLogger(str(output / "training_log.jsonl"), checkpoint_steps={0, len(train) - 1})
        logger.log("meta", dataset="LawBench", memory=request["name"], model=settings["model"],
                   seed=seed, mode=run_settings["mode"], num_epochs=run_settings["num_epochs"],
                   start_time=datetime.now().isoformat())
        run_inner_loop(memory, train, evaluator,
                       mode=run_settings["mode"], batch_size=run_settings["batch_size"],
                       num_epochs=run_settings["num_epochs"], skip_train_eval=True, logger=logger)
        state = memory.get_state()
        before = usage(llm)
        write_json(trained, {"state": state, "usage": {
            **before, "timestamp": datetime.now().isoformat(),
            "runtime_seconds": time.monotonic() - started,
        }})
        started = time.monotonic()
    if request.get("train_only"):
        return
    rows = (examples(split, seed, request["evaluation_size"])
            if "evaluation_size" in request else examples(split, seed))
    batch = [rows[int(row) - 1] for row in row_ids]
    def save(index, result):
        if split == "test":
            result = {key: value for key, value in result.items()
                      if key not in {"target", "was_correct", "metrics"}}
        write_json(output / split / f"{row_ids[index]}.json", result)

    try:
        # Lazy retrieval indexes are shared by the parallel prediction threads.
        # Build them once before any thread can read or reset their arrays.
        rebuild_index = getattr(memory, "_rebuild_index", None)
        if callable(rebuild_index):
            rebuild_index()
        evaluate_memory(memory, batch, evaluator, on_prediction=save)
    finally:
        after = usage(llm)
        write_json(output / "usage" / f"{request['phase']}-{uuid4().hex}.json", {
            **{key: after[key] - value for key, value in before.items()},
            "timestamp": datetime.now().isoformat(), "runtime_seconds": time.monotonic() - started,
        })


if __name__ == "__main__":
    try:
        run(read_json(Path("/workspace/request.json")), Path("/output"))
    except InvalidHarness as exc:
        print(exc, flush=True)
        raise SystemExit(INVALID_HARNESS_EXIT) from None
