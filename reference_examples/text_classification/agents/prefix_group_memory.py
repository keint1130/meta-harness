from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

PROMPT = """Examples below share the same kind of instructions as the current problem. Use them to infer the requested answer format and decision pattern; focus on the current problem details.

{examples}

Current problem:
{input}

Return JSON with a concise final_answer field:
{{"reasoning":"brief analysis","final_answer":"answer"}}"""
_PREFIX_WORDS = re.compile(r"[A-Za-z0-9]+|[\u4e00-\u9fff]{2,}")


def _prefix(text: str) -> str:
    # A bounded leading span emphasizes shared task instructions over case-specific content.
    return text.strip()[:720]


def _features(text: str) -> set[str]:
    result: set[str] = set()
    for item in _PREFIX_WORDS.findall(text.lower()):
        result.add(item)
        if item and "\u4e00" <= item[0] <= "\u9fff":
            result.update(item[i:i + 2] for i in range(len(item) - 1))
    return result


def _small(text: str, limit: int = 1400) -> str:
    text = text.strip()
    if len(text) <= limit:
        return text
    return text[:limit // 2] + "\n[... omitted ...]\n" + text[-(limit // 2 - 19):]


class Candidate(MemorySystem):
    """Group examples by their shared leading instructions, then sample that group."""

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []

    def _select(self, input: str) -> list[dict[str, str]]:
        if not self.examples:
            return []
        query = _features(_prefix(input))
        ranked = []
        for i, example in enumerate(self.examples):
            terms = _features(_prefix(example["input"]))
            score = len(query & terms) / max(1, len(query | terms))
            ranked.append((score, i, example))
        best = max(s for s, _, _ in ranked)
        pool = [x for score, _, x in ranked if score >= max(0.08, best * 0.88)]
        seed = int.from_bytes(hashlib.sha256(input.encode("utf-8")).digest()[:8], "big")
        pool.sort(key=lambda x: hashlib.sha256((str(seed) + x["input"]).encode("utf-8")).digest())
        return pool[:4]

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        selected = self._select(input)
        section = "\n\n".join(f"Example {i + 1}:\nInput: {_small(x['input'])}\nExpected answer: {x['target']}" for i, x in enumerate(selected))
        response = self.call_llm(PROMPT.format(examples=section or "No examples are available yet.", input=input))
        return extract_json_field(response, "final_answer"), {"full_response": response, "num_examples": len(selected)}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for row in batch_results:
            self.examples.append({"input": str(row["input"]), "target": str(row["ground_truth"])})

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, ensure_ascii=False)

    def set_state(self, state: str) -> None:
        self.examples = json.loads(state).get("examples", [])
