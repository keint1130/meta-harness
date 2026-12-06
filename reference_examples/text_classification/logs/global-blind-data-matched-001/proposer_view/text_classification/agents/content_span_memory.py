from __future__ import annotations

import json
import math
import re
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

PROMPT = """Use the demonstrations as evidence for how similar content is answered. The query and demonstrations may contain repeated instructions; compare their main content carefully.

{examples}

Current problem:
{input}

Follow the current problem's requested answer format. Return JSON with a concise final_answer field:
{{"reasoning":"brief analysis","final_answer":"answer"}}"""
TOKEN_RE = re.compile(r"[A-Za-z0-9]+|[^\W\d_]+", re.UNICODE)


def _body(text: str) -> str:
    """Prefer the body after a structural heading or explicit input field."""
    heading = list(re.finditer(r"(?:^|\n)\s*#{1,4}\s+[^\n]*\n", text))
    if heading:
        return text[heading[-1].end():].strip()
    fields = list(re.finditer(r"(?:^|\n)\s*(?:Input|Problem|Case|Text)\s*:\s*", text, re.I))
    if fields:
        return text[fields[-1].end():].split("\nAnswer:", 1)[0].strip()
    return text.strip()


def _tokens(text: str) -> set[str]:
    return {t.casefold() for t in TOKEN_RE.findall(text)}


class Candidate(MemorySystem):
    """Retrieve by the structurally marked content span rather than full prompt."""

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []

    def _select(self, query: str) -> list[dict[str, str]]:
        if not self.examples:
            return []
        q = _tokens(_body(query))
        docs = [_tokens(x["body"]) for x in self.examples]
        n = len(docs)
        df: dict[str, int] = {}
        for doc in docs:
            for token in doc:
                df[token] = df.get(token, 0) + 1
        weights = {t: math.log(1 + (n + 1) / (1 + df.get(t, 0))) for t in q}
        denom = sum(weights.values()) or 1.0
        ranked = []
        for i, doc in enumerate(docs):
            score = sum(weights[t] for t in q & doc) / denom
            ranked.append((score, i))
        ranked.sort(key=lambda x: (x[0], x[1]), reverse=True)
        return [self.examples[i] for score, i in ranked[:5] if score > 0]

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        selected = self._select(input)
        section = "\n\n".join(
            f"Example {i + 1}:\nContent: {x['body'][:1600]}\nExpected answer: {x['target']}"
            for i, x in enumerate(selected)
        ) or "No examples are available yet."
        response = self.call_llm(PROMPT.format(examples=section, input=input))
        return extract_json_field(response, "final_answer"), {"full_response": response, "num_examples": len(selected)}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for row in batch_results:
            raw = str(row["input"])
            self.examples.append({"input": raw, "body": _body(raw), "target": str(row["ground_truth"])})

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, ensure_ascii=False)

    def set_state(self, state: str) -> None:
        self.examples = json.loads(state).get("examples", [])
