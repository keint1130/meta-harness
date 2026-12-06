from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

PROMPT = """Use the retrieved examples as labeled evidence. Some examples include a previous incorrect answer followed by the corrected answer. Follow the corrected answer for that example, and apply its distinction only when the current input is similar.

{examples}

Current problem:
{input}

Return JSON with a concise final_answer field:
{{"reasoning":"brief analysis","final_answer":"answer"}}"""
_TOKEN_RE = re.compile(r"[A-Za-z0-9]+|[\u4e00-\u9fff]{2,}")


def _tokens(text: str) -> set[str]:
    result: set[str] = set()
    for token in _TOKEN_RE.findall(text.lower()):
        result.add(token)
        if token and "\u4e00" <= token[0] <= "\u9fff":
            result.update(token[i:i + 2] for i in range(len(token) - 1))
    return result


def _compact(text: str, limit: int = 1500) -> str:
    text = text.strip()
    if len(text) <= limit:
        return text
    return text[:limit // 2] + "\n[... omitted ...]\n" + text[-(limit // 2 - 19):]


class Candidate(MemorySystem):
    """Prioritize similar examples where feedback exposed a wrong answer."""

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, Any]] = []

    def _select(self, query: str) -> list[dict[str, Any]]:
        if not self.examples:
            return []
        q = _tokens(query)
        docs = [_tokens(str(x["input"])) for x in self.examples]
        n = len(docs)
        idf = {t: math.log(1 + (n + 1) / (1 + sum(t in d for d in docs))) for t in q}
        denom = sum(idf.values()) or 1.0
        scored = []
        for i, (example, doc) in enumerate(zip(self.examples, docs)):
            relevance = sum(idf[t] for t in q.intersection(doc)) / denom
            mistake = not bool(example.get("was_correct", True))
            score = relevance * (1.5 if mistake else 1.0)
            scored.append((score, i, example))
        scored.sort(key=lambda row: (row[0], row[1]), reverse=True)
        return [ex for score, _, ex in scored[:5] if score > 0]

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        selected = self._select(input)
        parts = []
        for i, ex in enumerate(selected):
            part = f"Example {i + 1}:\nInput: {_compact(str(ex['input']))}\n"
            if not ex.get("was_correct", True):
                part += f"Earlier answer (incorrect): {ex.get('prediction', '')}\n"
            part += f"Correct expected answer: {ex['target']}"
            parts.append(part)
        response = self.call_llm(PROMPT.format(examples="\n\n".join(parts) or "No examples are available yet.", input=input))
        return extract_json_field(response, "final_answer"), {"full_response": response, "num_examples": len(selected), "num_corrections": sum(not x.get("was_correct", True) for x in selected)}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for row in batch_results:
            self.examples.append({
                "input": str(row["input"]),
                "prediction": str(row.get("prediction", "")),
                "target": str(row["ground_truth"]),
                "was_correct": bool(row.get("was_correct", False)),
            })

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, ensure_ascii=False)

    def set_state(self, state: str) -> None:
        self.examples = json.loads(state).get("examples", [])
