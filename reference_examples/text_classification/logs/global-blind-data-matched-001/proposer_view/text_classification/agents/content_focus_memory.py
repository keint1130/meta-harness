from __future__ import annotations

import json
import math
import re
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

PROMPT = """Use the examples as evidence about how similar content is answered. Give most weight to the focused content portions shown, while following the current problem's own instructions and output format.

{examples}

Current problem:
{input}

Return JSON with a concise final_answer field:
{{"reasoning":"brief analysis","final_answer":"answer"}}"""
TOKEN_RE = re.compile(r"[A-Za-z0-9]+|[^\W\d_]+", re.UNICODE)
FIELD_RE = re.compile(r"(?:^|\n)\s*(?:Input|Problem|Case|Text|Patient Symptoms|案件事实)\s*[:：]\s*", re.I)


def _focus(text: str) -> str:
    """Prefer the final explicitly introduced case/content field when present."""
    matches = list(FIELD_RE.finditer(text))
    if matches:
        return text[matches[-1].end():].split("\nAnswer:", 1)[0].strip()
    headings = list(re.finditer(r"(?:^|\n)\s*#{1,4}\s+[^\n]*\n", text))
    if headings:
        return text[headings[-1].end():].strip()
    # Long prompts often put the actual instance after a blank-line boundary.
    chunks = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
    return "\n\n".join(chunks[-2:]) if len(chunks) > 2 else text.strip()


def _tokens(text: str) -> set[str]:
    tokens = [t.casefold() for t in TOKEN_RE.findall(text)]
    found = set(tokens)
    for token in tokens:
        if token and "\u4e00" <= token[0] <= "\u9fff":
            found.update(token[i:i + 2] for i in range(len(token) - 1))
    return found


class Candidate(MemorySystem):
    """Retrieve by the problem's focused content rather than repeated instructions."""

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []

    def _select(self, query: str) -> list[dict[str, str]]:
        if not self.examples:
            return []
        q = _tokens(_focus(query))
        docs = [_tokens(x["focus"]) for x in self.examples]
        n = len(docs)
        df = {t: sum(t in doc for doc in docs) for t in q}
        weights = {t: math.log(1 + (n + 1) / (1 + df[t])) for t in q}
        denom = sum(weights.values()) or 1.0
        ranked = []
        for i, doc in enumerate(docs):
            overlap = sum(weights[t] for t in q & doc)
            # A light length correction avoids favoring broad, long cases.
            score = (overlap / denom) / (0.75 + 0.25 * len(doc) / max(1, len(q)))
            ranked.append((score, i))
        ranked.sort(key=lambda pair: (pair[0], pair[1]), reverse=True)
        return [self.examples[i] for score, i in ranked[:4] if score > 0]

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        selected = self._select(input)
        section = "\n\n".join(
            f"Example {i + 1}:\nFocused content: {x['focus'][:1400]}\nExpected answer: {x['target']}"
            for i, x in enumerate(selected)
        ) or "No examples are available yet."
        response = self.call_llm(PROMPT.format(examples=section, input=input))
        return extract_json_field(response, "final_answer"), {"full_response": response, "num_examples": len(selected)}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for row in batch_results:
            raw = str(row["input"])
            self.examples.append({"input": raw, "focus": _focus(raw), "target": str(row["ground_truth"])})

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, ensure_ascii=False)

    def set_state(self, state: str) -> None:
        self.examples = json.loads(state).get("examples", [])
