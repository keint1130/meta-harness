from __future__ import annotations

import json
import math
import re
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

PROMPT = """Review the retrieved contrast examples carefully. In each one, the earlier answer was wrong and the corrected answer is the ground truth. Attend to the feature that separates the two answers, and apply that distinction only when the current problem has comparable evidence. Also use the ordinary labeled examples as reference.

{examples}

Current problem:
{input}

Return JSON with a concise final_answer field:
{{"reasoning":"brief analysis","final_answer":"answer"}}"""
TOKEN_RE = re.compile(r"[A-Za-z0-9]+|[^\W\d_]+", re.UNICODE)


def _tokens(text: str) -> set[str]:
    return {t.casefold() for t in TOKEN_RE.findall(text)}


class Candidate(MemorySystem):
    """Retain correction pairs as explicit contrastive supervision."""

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, Any]] = []

    def _select(self, query: str) -> list[dict[str, Any]]:
        if not self.examples:
            return []
        q = _tokens(query)
        docs = [_tokens(x["input"]) for x in self.examples]
        n = len(docs)
        idf = {t: math.log(1 + (n + 1) / (1 + sum(t in d for d in docs))) for t in q}
        denom = sum(idf.values()) or 1.0
        ranked = []
        for i, (ex, doc) in enumerate(zip(self.examples, docs)):
            similarity = sum(idf[t] for t in q & doc) / denom
            if similarity <= 0:
                continue
            # Corrected errors are the primary contrast; correct cases anchor normal evidence.
            score = similarity * (1.8 if ex.get("correction") else 1.0)
            ranked.append((score, i, ex))
        ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [ex for _, _, ex in ranked[:5]]

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        selected = self._select(input)
        parts = []
        for i, ex in enumerate(selected):
            section = f"Example {i + 1}:\nInput: {ex['input'][:1200]}\n"
            if ex.get("correction"):
                section += f"Incorrect earlier answer: {ex['prediction']}\nCorrected answer: {ex['target']}"
            else:
                section += f"Expected answer: {ex['target']}"
            parts.append(section)
        response = self.call_llm(PROMPT.format(examples="\n\n".join(parts) or "No examples are available yet.", input=input))
        return extract_json_field(response, "final_answer"), {"full_response": response, "num_examples": len(selected), "num_corrections": sum(bool(x.get("correction")) for x in selected)}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for row in batch_results:
            correct = bool(row.get("was_correct", False))
            self.examples.append({
                "input": str(row["input"]),
                "prediction": str(row.get("prediction", "")),
                "target": str(row["ground_truth"]),
                "correction": not correct,
            })

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, ensure_ascii=False)

    def set_state(self, state: str) -> None:
        self.examples = json.loads(state).get("examples", [])
