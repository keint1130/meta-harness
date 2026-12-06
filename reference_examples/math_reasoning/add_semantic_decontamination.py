"""Add model-judged semantic duplicates to a lexical exclusion manifest.

Only evaluation problem statements and corpus problem statements are exposed to the
judge. Answers, solutions, domains, and subcategories are deliberately omitted.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from build_decontamination_manifest import pair_metrics
from splits import ROOT, load_config, load_problem_rows


SYSTEM_PROMPT = """You audit a mathematical retrieval corpus for benchmark leakage.
For each numbered candidate, decide whether it is the same underlying mathematical
problem as the evaluation problem. Treat renamed variables, rewritten prose,
added story decoration, and a changed request such as 'find all values' versus
'sum the values up to a bound' as equivalent when the central conditions and
solution target encode the same result. Do not mark merely related problems,
problems sharing a theorem or topic, or problems with materially different
conditions as equivalent.

Return only JSON of this form:
{"equivalent_candidate_numbers": [1, 3]}
Use an empty list when none are equivalent."""


def _parse_decision(text: str, candidate_count: int) -> list[int]:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"judge returned no JSON object: {text[:200]!r}")
    payload = json.loads(match.group(0))
    values = payload.get("equivalent_candidate_numbers")
    if not isinstance(values, list) or any(not isinstance(value, int) for value in values):
        raise ValueError(f"invalid judge decision: {payload!r}")
    if any(value < 1 or value > candidate_count for value in values):
        raise ValueError(f"candidate number out of range: {payload!r}")
    return sorted(set(values))


def _render_user_prompt(problem: str, candidates: list[str]) -> str:
    rendered = [f"Evaluation problem:\n{problem}", "Candidate corpus problems:"]
    for number, candidate in enumerate(candidates, 1):
        rendered.append(f"[{number}]\n{candidate}")
    return "\n\n".join(rendered)


async def main_async() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--model", default="gpt-6-luna")
    parser.add_argument("--reasoning-effort", default="medium")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--max-completion-tokens", type=int, default=8192)
    parser.add_argument("--max-attempts", type=int, default=3)
    args = parser.parse_args()
    if not os.environ.get("OPENAI_API_KEY"):
        parser.error("OPENAI_API_KEY is not set")
    if args.top_k < 1 or args.concurrency < 1 or args.max_attempts < 1:
        parser.error("--top-k, --concurrency, and --max-attempts must be positive")

    config = load_config()
    memory = config["memory"]
    math_repo = (ROOT / config["paths"]["math_eval_repo"]).resolve()
    sys.path.insert(0, str(math_repo))
    from datasets import load_dataset
    from math_retriever import MathBM25
    from openai import AsyncOpenAI

    manifest_path = (args.manifest or (ROOT / memory["decontamination_manifest"])).resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    eval_rows = load_problem_rows(config)
    corpus = load_dataset(
        memory["repository"],
        split=memory.get("split", "train"),
        revision=memory.get("revision"),
    )
    problems = [str(value or "") for value in corpus["problem"]]
    print(f"Building BM25 index for {len(problems):,} corpus problems", flush=True)
    index = MathBM25(problems)

    checkpoint_path = manifest_path.with_suffix(".semantic-checkpoint.json")
    checkpoint = (
        json.loads(checkpoint_path.read_text(encoding="utf-8"))
        if checkpoint_path.exists()
        else {"model": args.model, "top_k": args.top_k, "decisions": {}}
    )
    if checkpoint["model"] != args.model or checkpoint["top_k"] != args.top_k:
        raise RuntimeError("checkpoint model/top-k differs; remove it or use matching arguments")

    client = AsyncOpenAI()
    semaphore = asyncio.Semaphore(args.concurrency)

    async def judge(row: dict) -> tuple[str, list[dict]]:
        problem_id = row["problem_id"]
        saved = checkpoint["decisions"].get(problem_id)
        if saved is not None:
            return problem_id, saved
        hits = index.query(row["problem"], k=args.top_k)
        candidate_indices = [corpus_index for _, corpus_index in hits]
        candidate_texts = [problems[corpus_index] for corpus_index in candidate_indices]
        last_error: Exception | None = None
        for attempt in range(1, args.max_attempts + 1):
            try:
                async with semaphore:
                    response = await client.chat.completions.create(
                        model=args.model,
                        messages=[
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {
                                "role": "user",
                                "content": _render_user_prompt(
                                    row["problem"], candidate_texts
                                ),
                            },
                        ],
                        reasoning_effort=args.reasoning_effort,
                        max_completion_tokens=args.max_completion_tokens,
                        response_format={"type": "json_object"},
                    )
                content = response.choices[0].message.content or ""
                selected = _parse_decision(content, len(candidate_indices))
                break
            except Exception as error:
                last_error = error
                if attempt == args.max_attempts:
                    raise RuntimeError(
                        f"semantic judge failed for {problem_id} after "
                        f"{args.max_attempts} attempts"
                    ) from error
                delay = 2 ** (attempt - 1)
                print(
                    f"  [RETRY {attempt}/{args.max_attempts}] {problem_id}: "
                    f"{type(error).__name__}: {str(error)[:160]}",
                    flush=True,
                )
                await asyncio.sleep(delay)
        else:  # pragma: no cover - the loop either breaks or raises
            raise RuntimeError(f"semantic judge failed for {problem_id}") from last_error
        records = []
        for number in selected:
            score, corpus_index = hits[number - 1]
            candidate = problems[corpus_index]
            records.append(
                {
                    "corpus_index": corpus_index,
                    "problem_sha256": hashlib.sha256(candidate.encode()).hexdigest(),
                    "matched_eval_problem_id": problem_id,
                    "reason": "semantic_judge",
                    "bm25_score": round(score, 6),
                    **{
                        key: round(value, 6)
                        for key, value in pair_metrics(row["problem"], candidate).items()
                    },
                }
            )
        checkpoint["decisions"][problem_id] = records
        checkpoint_path.write_text(json.dumps(checkpoint, indent=2), encoding="utf-8")
        print(
            f"  [{len(checkpoint['decisions']):>3}/{len(eval_rows)}] "
            f"{problem_id}: semantic_duplicates={len(records)}",
            flush=True,
        )
        return problem_id, records

    results = await asyncio.gather(*(judge(row) for row in eval_rows))
    excluded = {record["corpus_index"]: record for record in manifest["excluded"]}
    semantic_count = 0
    for _, records in results:
        for record in records:
            if record["corpus_index"] not in excluded:
                semantic_count += 1
            excluded[record["corpus_index"]] = record

    manifest["excluded"] = sorted(excluded.values(), key=lambda item: item["corpus_index"])
    manifest["corpus"]["rows_after"] = len(corpus) - len(excluded)
    reason_counts = Counter(record["reason"] for record in excluded.values())
    manifest["algorithm"]["reason_counts"] = dict(reason_counts)
    previous_semantic = manifest["algorithm"].get("semantic_judge", {})
    manifest["algorithm"]["semantic_judge"] = {
        "model": args.model,
        "reasoning_effort": args.reasoning_effort,
        "top_k_per_eval_problem": args.top_k,
        "ground_truth_used": False,
        "completed_at": previous_semantic.get("completed_at")
        or datetime.now(timezone.utc).isoformat(),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"Added {semantic_count:,} new semantic exclusions; "
        f"total exclusions={len(excluded):,}",
        flush=True,
    )


if __name__ == "__main__":
    asyncio.run(main_async())
