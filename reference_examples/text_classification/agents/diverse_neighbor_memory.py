from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

PROMPT = """The examples are selected to provide relevant but varied evidence. Compare the current problem with each example and use the closest content matches; repeated examples with the same answer may add little.

{examples}

Problem:
{input}

Return JSON with a concise final_answer field:
{{"reasoning":"brief analysis","final_answer":"answer"}}"""
TOKEN_RE = re.compile(r"[A-Za-z0-9]+|[^\W\d_]+", re.UNICODE)


def _tokens(text: str) -> set[str]:
    return {t.casefold() for t in TOKEN_RE.findall(text)}


def _sim(a: set[str], b: set[str]) -> float:
    return len(a & b) / max(1, len(a | b))


class Candidate(MemorySystem):
    """Use maximal marginal relevance to keep retrieved demonstrations distinct."""

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []

    def _select(self, query: str) -> list[dict[str, str]]:
        if not self.examples:
            return []
        q = _tokens(query)
        docs = [_tokens(x["input"]) for x in self.examples]
        n = len(docs)
        df = {t: sum(t in d for d in docs) for t in q}
        weights = {t: math.log(1 + (n + 1) / (1 + df[t])) for t in q}
        denom = sum(weights.values()) or 1.0
        relevance = [sum(weights[t] for t in q & d) / denom for d in docs]
        chosen: list[int] = []
        remaining = set(range(len(docs)))
        while remaining and len(chosen) < 5:
            def score(i: int) -> tuple[float, int]:
                redundancy = max((_sim(docs[i], docs[j]) for j in chosen), default=0.0)
                # Mildly discourage selecting an already represented target.
                same_target = any(self.examples[j]["target"] == self.examples[i]["target"] for j in chosen)
                value = 0.72 * relevance[i] - 0.28 * redundancy - (0.12 if same_target else 0.0)
                return value, i
            best = max(remaining, key=score)
            if relevance[best] <= 0:
                break
            chosen.append(best)
            remaining.remove(best)
        return [self.examples[i] for i in chosen]

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        selected = self._select(input)
        section = "\n\n".join(
            f"Example {i + 1}:\nInput: {x['input'][:1500]}\nExpected answer: {x['target']}"
            for i, x in enumerate(selected)
        ) or "No examples are available yet."
        response = self.call_llm(PROMPT.format(examples=section, input=input))
        return extract_json_field(response, "final_answer"), {"full_response": response, "num_examples": len(selected)}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for row in batch_results:
            self.examples.append({"input": str(row["input"]), "target": str(row["ground_truth"])})

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, ensure_ascii=False)

    def set_state(self, state: str) -> None:
        self.examples = json.loads(state).get("examples", [])
