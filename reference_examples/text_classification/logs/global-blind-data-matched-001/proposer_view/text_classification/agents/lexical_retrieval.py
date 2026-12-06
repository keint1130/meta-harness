from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

PROMPT = """Use the examples that are most relevant to the problem. Treat each example as an input and its expected answer.

{examples}

Problem:
{input}

Return JSON with a concise final_answer field:
{{"reasoning":"brief analysis","final_answer":"answer"}}"""
_TOKEN_RE = re.compile(r"[A-Za-z0-9]+|[\u4e00-\u9fff]{2,}")


def _tokens(text: str) -> set[str]:
    found: set[str] = set()
    for token in _TOKEN_RE.findall(text.lower()):
        found.add(token)
        if token and "\u4e00" <= token[0] <= "\u9fff":
            found.update(token[i:i + 2] for i in range(len(token) - 1))
    return found


def _compact(text: str, limit: int = 1900) -> str:
    text = text.strip()
    if len(text) <= limit:
        return text
    head = limit // 2
    return text[:head] + "\n[... omitted ...]\n" + text[-(limit - head - 19):]


class Candidate(MemorySystem):
    """Retrieve demonstrations by content overlap weighted against common boilerplate."""

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []

    def _rank(self, query: str) -> list[dict[str, str]]:
        if not self.examples:
            return []
        q = _tokens(query)
        docs = [_tokens(x["input"]) for x in self.examples]
        n = len(docs)
        idf = {t: math.log(1 + (n + 1) / (1 + sum(t in d for d in docs))) for t in q}
        qweight = sum(idf.values()) or 1.0
        scored = []
        for idx, doc in enumerate(docs):
            overlap = sum(idf[t] for t in q.intersection(doc))
            scored.append((overlap / qweight, idx))
        scored.sort(key=lambda pair: (pair[0], pair[1]), reverse=True)
        return [self.examples[i] for score, i in scored[:5] if score > 0]

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        selected = self._rank(input)
        section = "\n\n".join(f"Example {i + 1}:\nInput: {_compact(x['input'])}\nExpected answer: {x['target']}" for i, x in enumerate(selected))
        response = self.call_llm(PROMPT.format(examples=section or "No examples are available yet.", input=input))
        return extract_json_field(response, "final_answer"), {"full_response": response, "num_examples": len(selected)}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for row in batch_results:
            self.examples.append({"input": str(row["input"]), "target": str(row["ground_truth"])})

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, ensure_ascii=False)

    def set_state(self, state: str) -> None:
        self.examples = json.loads(state).get("examples", [])
