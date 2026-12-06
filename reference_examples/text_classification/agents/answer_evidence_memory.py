from __future__ import annotations

import json
import math
import re
from collections import Counter
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

PROMPT = """The evidence below is grouped by proposed answer. Use the examples to judge which answer best fits the current problem; the counts are supporting evidence, not a substitute for the problem details. Preserve the current problem's requested answer format.

{evidence}

Current problem:
{input}

Return JSON with a concise final_answer field:
{{"reasoning":"brief analysis","final_answer":"answer"}}"""
TOKEN_RE = re.compile(r"[A-Za-z0-9]+|[^\W\d_]+", re.UNICODE)


def _tokens(text: str) -> set[str]:
    return {t.casefold() for t in TOKEN_RE.findall(text)}


class Candidate(MemorySystem):
    """Aggregate similar demonstrations into answer-level evidence groups."""

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []

    def _evidence(self, query: str) -> tuple[str, int]:
        if not self.examples:
            return "No examples are available yet.", 0
        q = _tokens(query)
        docs = [_tokens(x["input"]) for x in self.examples]
        n = len(docs)
        df = Counter(t for doc in docs for t in doc)
        idf = {t: math.log(1 + (n + 1) / (1 + df[t])) for t in q}
        denom = sum(idf.values()) or 1.0
        ranked = []
        for i, (ex, doc) in enumerate(zip(self.examples, docs)):
            score = sum(idf[t] for t in q & doc) / denom
            if score > 0:
                ranked.append((score, i, ex))
        ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
        selected = ranked[:8]
        groups: dict[str, list[tuple[float, dict[str, str]]]] = {}
        for score, _, ex in selected:
            groups.setdefault(ex["target"], []).append((score, ex))
        ordered = sorted(groups.items(), key=lambda item: (sum(s for s, _ in item[1]), len(item[1])), reverse=True)
        parts = []
        for answer, members in ordered[:4]:
            support = sorted(members, key=lambda item: item[0], reverse=True)[:2]
            snippets = "\n".join(f"- Similar input: {ex['input'][:900]}" for _, ex in support)
            parts.append(f"Candidate answer ({len(members)} retrieved example(s)): {answer}\n{snippets}")
        return "\n\n".join(parts) or "No similar examples were found.", len(selected)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        evidence, count = self._evidence(input)
        response = self.call_llm(PROMPT.format(evidence=evidence, input=input))
        return extract_json_field(response, "final_answer"), {"full_response": response, "num_examples": count}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for row in batch_results:
            self.examples.append({"input": str(row["input"]), "target": str(row["ground_truth"])})

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, ensure_ascii=False)

    def set_state(self, state: str) -> None:
        self.examples = json.loads(state).get("examples", [])
