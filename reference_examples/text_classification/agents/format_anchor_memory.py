from __future__ import annotations

import json
import math
import re
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

PROMPT = """Use the examples to understand the requested answer style. The current problem's output instructions take precedence; preserve its exact delimiters, schema, and answer granularity. Use examples only for the substantive decision.

Output requirements found in the current problem:
{format_cues}

Relevant examples:
{examples}

Current problem:
{input}

Return JSON with a concise final_answer field:
{{"reasoning":"brief analysis","final_answer":"answer"}}"""
TOKEN_RE = re.compile(r"[A-Za-z0-9]+|[^\W\d_]+", re.UNICODE)
FORMAT_RE = re.compile(r"(?:format|respond|answer|output|return|exactly|must|写在|格式|答案|输出|回答|之间)[^\n]{0,200}", re.I)


def _tokens(text: str) -> set[str]:
    return {t.casefold() for t in TOKEN_RE.findall(text)}


def _cues(text: str) -> str:
    found = []
    for match in FORMAT_RE.finditer(text):
        cue = match.group(0).strip()
        if cue and cue not in found:
            found.append(cue)
    return "\n".join(found[-8:]) or "Follow the answer format stated in the current problem."


class Candidate(MemorySystem):
    """Retrieve a few demonstrations while explicitly restating current format cues."""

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
        ranked = []
        for i, doc in enumerate(docs):
            score = sum(weights[t] for t in q & doc) / denom
            ranked.append((score, i))
        ranked.sort(key=lambda x: (x[0], x[1]), reverse=True)
        return [self.examples[i] for score, i in ranked[:3] if score > 0]

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        selected = self._select(input)
        section = "\n\n".join(
            f"Example {i + 1}:\nInput: {x['input'][:1300]}\nExpected answer: {x['target']}"
            for i, x in enumerate(selected)
        ) or "No examples are available yet."
        response = self.call_llm(PROMPT.format(format_cues=_cues(input), examples=section, input=input))
        return extract_json_field(response, "final_answer"), {"full_response": response, "num_examples": len(selected), "format_cues": _cues(input)}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for row in batch_results:
            self.examples.append({"input": str(row["input"]), "target": str(row["ground_truth"])})

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, ensure_ascii=False)

    def set_state(self, state: str) -> None:
        self.examples = json.loads(state).get("examples", [])
