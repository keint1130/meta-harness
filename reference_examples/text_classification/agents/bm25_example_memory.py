from __future__ import annotations

import json
import math
import re
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

TOKEN_RE = re.compile(r"[A-Za-z0-9]+|[\u4e00-\u9fff]+|[^\W\d_]", re.UNICODE)

PROMPT = """Use the retrieved labeled examples as evidence. Similarity is only a guide: reason from the current input and follow its requested output format.

{examples}

Current problem:
{input}

Return JSON with a concise final_answer field:
{{"reasoning":"brief analysis","final_answer":"answer"}}"""


def _tokens(text: str) -> list[str]:
    result: list[str] = []
    for token in TOKEN_RE.findall(text.casefold()):
        if token and "\u4e00" <= token[0] <= "\u9fff":
            result.extend(token[i:i + 2] for i in range(max(1, len(token) - 1)))
            if len(token) == 1:
                result.append(token)
        else:
            result.append(token)
    return result


class Candidate(MemorySystem):
    """Rank labeled examples with length-normalized BM25 term saturation."""

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []

    def _select(self, query: str) -> list[tuple[float, dict[str, str]]]:
        if not self.examples:
            return []
        q = set(_tokens(query))
        docs = [_tokens(row["input"]) for row in self.examples]
        n = len(docs)
        avg_len = sum(map(len, docs)) / max(1, n)
        df: dict[str, int] = {}
        for doc in docs:
            for term in set(doc):
                df[term] = df.get(term, 0) + 1
        scores: list[tuple[float, int]] = []
        for i, doc in enumerate(docs):
            tf: dict[str, int] = {}
            for term in doc:
                tf[term] = tf.get(term, 0) + 1
            score = 0.0
            norm = 1.2 * (0.25 + 0.75 * len(doc) / max(1.0, avg_len))
            for term in q.intersection(tf):
                idf = math.log(1 + (n - df[term] + 0.5) / (df[term] + 0.5))
                freq = tf[term]
                score += idf * freq * 2.2 / (freq + norm)
            if score > 0:
                scores.append((score, i))
        scores.sort(key=lambda pair: (pair[0], pair[1]), reverse=True)
        return [(score, self.examples[i]) for score, i in scores[:5]]

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        selected = self._select(input)
        section = "\n\n".join(
            f"Example {i + 1} (match {score:.2f}):\nInput: {row['input'][:1200]}\nExpected answer: {row['target']}"
            for i, (score, row) in enumerate(selected)
        ) or "No examples are available yet."
        response = self.call_llm(PROMPT.format(examples=section, input=input))
        return extract_json_field(response, "final_answer"), {
            "full_response": response,
            "num_examples": len(selected),
            "retrieval_scores": [round(score, 4) for score, _ in selected],
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for row in batch_results:
            self.examples.append({"input": str(row["input"]), "target": str(row["ground_truth"])})

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, ensure_ascii=False)

    def set_state(self, state: str) -> None:
        self.examples = json.loads(state).get("examples", [])
