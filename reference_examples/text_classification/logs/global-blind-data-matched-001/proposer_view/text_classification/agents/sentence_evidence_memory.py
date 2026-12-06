from __future__ import annotations

import json
import math
import re
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

TOKEN_RE = re.compile(r"[A-Za-z0-9]+|[\u4e00-\u9fff]+|[^\W\d_]", re.UNICODE)
PROMPT = """Retrieved evidence consists of short sentences selected from labeled examples. Use each answer only with its evidence sentence, and reason from the full current problem.

Evidence sentences:
{evidence}

Current problem:
{input}

Return JSON with a concise final_answer field:
{{"reasoning":"brief analysis","final_answer":"answer"}}"""


def _tokens(text: str) -> set[str]:
    out: set[str] = set()
    for token in TOKEN_RE.findall(text.casefold()):
        if token and "\u4e00" <= token[0] <= "\u9fff":
            out.update(token[i:i + 2] for i in range(len(token) - 1))
            if len(token) == 1:
                out.add(token)
        else:
            out.add(token)
    return out


def _sentences(text: str) -> list[str]:
    # Split on sentence boundaries and line boundaries, keeping compact clauses
    # intact for symbolic or structured inputs that have no natural-language stop.
    parts = re.split(r"(?<=[。.!?；;])\s*|\n+", text)
    return [p.strip() for p in parts if p.strip()]


class Candidate(MemorySystem):
    """Store sentence evidence and retrieve short, query-matched clauses."""

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, Any]] = []

    def _evidence(self, query: str) -> list[tuple[float, str, str]]:
        if not self.examples:
            return []
        query_terms = _tokens(query)
        sentence_rows = [(row, sentence, _tokens(sentence)) for row in self.examples for sentence in row["sentences"]]
        df: dict[str, int] = {}
        for _, _, terms in sentence_rows:
            for term in terms:
                df[term] = df.get(term, 0) + 1
        n = max(1, len(sentence_rows))
        qweight = {t: math.log(1 + (n + 1) / (1 + df.get(t, 0))) for t in query_terms}
        denom = sum(qweight.values()) or 1.0
        ranked: list[tuple[float, str, str]] = []
        seen: set[tuple[str, str]] = set()
        for row, sentence, terms in sentence_rows:
            score = sum(qweight[t] for t in query_terms & terms) / denom
            key = (row["target"], sentence)
            if score > 0 and key not in seen:
                ranked.append((score, sentence, row["target"]))
                seen.add(key)
        ranked.sort(key=lambda item: item[0], reverse=True)
        return ranked[:8]

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        selected = self._evidence(input)
        evidence = "\n\n".join(
            f"Evidence {i + 1} (match {score:.2f}): {sentence[:420]}\nAssociated answer: {target}"
            for i, (score, sentence, target) in enumerate(selected)
        ) or "No matched evidence is available yet."
        response = self.call_llm(PROMPT.format(evidence=evidence, input=input))
        return extract_json_field(response, "final_answer"), {"full_response": response, "num_evidence": len(selected)}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for row in batch_results:
            raw = str(row["input"])
            self.examples.append({"sentences": _sentences(raw), "target": str(row["ground_truth"])})

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, ensure_ascii=False)

    def set_state(self, state: str) -> None:
        self.examples = json.loads(state).get("examples", [])
