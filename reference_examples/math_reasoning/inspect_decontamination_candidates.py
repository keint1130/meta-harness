"""Inspect top corpus matches for selected evaluation problems without using answers."""

from __future__ import annotations

import argparse
import sys

from build_decontamination_manifest import pair_metrics
from splits import ROOT, load_config, load_problem_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("problem_ids", nargs="+")
    parser.add_argument("--top-k", type=int, default=10)
    args = parser.parse_args()

    config = load_config()
    memory = config["memory"]
    math_repo = (ROOT / config["paths"]["math_eval_repo"]).resolve()
    sys.path.insert(0, str(math_repo))
    from datasets import load_dataset
    from math_retriever import MathBM25

    rows = {row["problem_id"]: row for row in load_problem_rows(config)}
    missing = sorted(set(args.problem_ids) - rows.keys())
    if missing:
        parser.error(f"unknown problem IDs: {', '.join(missing)}")

    corpus = load_dataset(
        memory["repository"],
        split=memory.get("split", "train"),
        revision=memory.get("revision"),
    )
    problems = [str(value or "") for value in corpus["problem"]]
    index = MathBM25(problems)
    for problem_id in args.problem_ids:
        query = rows[problem_id]["problem"]
        print(f"\n=== {problem_id} ===")
        print(query)
        for rank, (score, corpus_index) in enumerate(
            index.query(query, k=args.top_k), 1
        ):
            metrics = pair_metrics(query, problems[corpus_index])
            rendered = " ".join(f"{key}={value:.3f}" for key, value in metrics.items())
            print(f"\n[{rank}] index={corpus_index} bm25={score:.3f} {rendered}")
            print(problems[corpus_index])


if __name__ == "__main__":
    main()
