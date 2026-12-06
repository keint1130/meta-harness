"""Build a problem-text-only exclusion manifest for the solved-math corpus."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from splits import ROOT, load_config, load_problem_rows


_WORD = re.compile(r"\\[a-zA-Z]+|[a-zA-Z]+|[0-9]+")
_SINGLE_VARIABLE = re.compile(r"^[a-zA-Z]$")
_SPACE = re.compile(r"\s+")


def normalized_tokens(text: str, *, abstract: bool = False) -> list[str]:
    tokens = _WORD.findall(text.lower())
    if not abstract:
        return tokens
    return [
        "<num>" if token.isdigit() else "<var>" if _SINGLE_VARIABLE.match(token) else token
        for token in tokens
    ]


def token_jaccard(left: list[str], right: list[str]) -> float:
    a, b = set(left), set(right)
    return len(a & b) / max(1, len(a | b))


def ngram_containment(left: list[str], right: list[str], size: int = 3) -> float:
    def grams(tokens: list[str]) -> set[tuple[str, ...]]:
        return {tuple(tokens[i : i + size]) for i in range(len(tokens) - size + 1)}

    a, b = grams(left), grams(right)
    return len(a & b) / max(1, min(len(a), len(b)))


def compact_abstract(text: str) -> str:
    return " ".join(normalized_tokens(text, abstract=True))


def pair_metrics(eval_problem: str, corpus_problem: str) -> dict[str, float]:
    from difflib import SequenceMatcher

    eval_raw = normalized_tokens(eval_problem)
    corpus_raw = normalized_tokens(corpus_problem)
    eval_abstract = normalized_tokens(eval_problem, abstract=True)
    corpus_abstract = normalized_tokens(corpus_problem, abstract=True)
    return {
        "raw_jaccard": token_jaccard(eval_raw, corpus_raw),
        "abstract_jaccard": token_jaccard(eval_abstract, corpus_abstract),
        "trigram_containment": ngram_containment(eval_abstract, corpus_abstract),
        "sequence_ratio": SequenceMatcher(
            None,
            compact_abstract(eval_problem),
            compact_abstract(corpus_problem),
            autojunk=False,
        ).ratio(),
    }


def exclusion_reason(metrics: dict[str, float]) -> str | None:
    if metrics["sequence_ratio"] >= 0.82:
        return "sequence_ratio"
    if metrics["raw_jaccard"] >= 0.72:
        return "raw_jaccard"
    if (
        metrics["abstract_jaccard"] >= 0.68
        and metrics["sequence_ratio"] >= 0.68
    ):
        return "abstract_jaccard_and_sequence"
    if metrics["trigram_containment"] >= 0.80:
        return "trigram_containment"
    return None


def fingerprint_eval(rows: list[dict]) -> str:
    payload = [
        {"problem_id": row["problem_id"], "problem": row["problem"]}
        for row in sorted(rows, key=lambda item: item["problem_id"])
    ]
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def main() -> None:
    config = load_config()
    memory = config["memory"]
    parser = argparse.ArgumentParser()
    parser.add_argument("--top-k", type=int, default=200)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be positive")

    math_repo = (ROOT / config["paths"]["math_eval_repo"]).resolve()
    sys.path.insert(0, str(math_repo))
    from datasets import load_dataset
    from math_retriever import MathBM25

    output = args.output or (ROOT / memory["decontamination_manifest"])
    output = output.resolve()
    eval_rows = load_problem_rows(config)
    print(
        f"Loading pinned corpus {memory['repository']}@{memory['revision']}",
        flush=True,
    )
    corpus = load_dataset(
        memory["repository"],
        split=memory.get("split", "train"),
        revision=memory.get("revision"),
    )
    problems = [str(value or "") for value in corpus["problem"]]
    print(f"Building BM25 index for {len(problems):,} corpus problems", flush=True)
    index = MathBM25(problems)

    excluded: dict[int, dict] = {}
    reason_counts: Counter[str] = Counter()
    for position, row in enumerate(eval_rows, 1):
        for bm25_score, corpus_index in index.query(row["problem"], k=args.top_k):
            candidate = problems[corpus_index]
            metrics = pair_metrics(row["problem"], candidate)
            reason = exclusion_reason(metrics)
            if reason is None:
                continue
            record = {
                "corpus_index": corpus_index,
                "problem_sha256": hashlib.sha256(candidate.encode()).hexdigest(),
                "matched_eval_problem_id": row["problem_id"],
                "reason": reason,
                "bm25_score": round(bm25_score, 6),
                **{key: round(value, 6) for key, value in metrics.items()},
            }
            previous = excluded.get(corpus_index)
            if previous is None or record["sequence_ratio"] > previous["sequence_ratio"]:
                excluded[corpus_index] = record
        if position % 20 == 0 or position == len(eval_rows):
            print(
                f"  [{position:>3}/{len(eval_rows)}] exclusions={len(excluded):,}",
                flush=True,
            )

    for record in excluded.values():
        reason_counts[record["reason"]] += 1
    manifest = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "corpus": {
            "repository": memory["repository"],
            "split": memory.get("split", "train"),
            "revision": memory.get("revision"),
            "rows_before": len(corpus),
            "rows_after": len(corpus) - len(excluded),
            "dataset_fingerprint": getattr(corpus, "_fingerprint", None),
        },
        "evaluation": {
            "dataset": "IMO-AnswerBench-v2",
            "problem_count": len(eval_rows),
            "problem_text_sha256": fingerprint_eval(eval_rows),
            "ground_truth_used": False,
        },
        "algorithm": {
            "candidate_retrieval": "math-aware BM25",
            "top_k_per_eval_problem": args.top_k,
            "thresholds": {
                "sequence_ratio": 0.82,
                "raw_jaccard": 0.72,
                "abstract_jaccard": 0.68,
                "abstract_sequence_ratio": 0.68,
                "trigram_containment": 0.80,
            },
            "reason_counts": dict(reason_counts),
        },
        "excluded": sorted(excluded.values(), key=lambda item: item["corpus_index"]),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {len(excluded):,} exclusions to {output}", flush=True)


if __name__ == "__main__":
    main()
