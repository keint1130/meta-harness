from __future__ import annotations

import json
import math
import re
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

PROMPT = """Use the retrieved examples as evidence, while making the decision from the current input. Rare matching terms, identifiers, fragments, and local expressions may be informative; shared boilerplate is less informative.

{examples}

Current problem:
{input}

Return JSON with a concise final_answer field:
{{"reasoning":"brief analysis","final_answer":"answer"}}"""
WORD_RE = re.compile(r"[A-Za-z]+|\d+|[\u4e00-\u9fff]+|[^\W\s]", re.UNICODE)


def _features(text: str) -> list[str]:
    # Keep complete word/number units, Chinese bigrams, and compact character
    # shingles so symbolic notation and short local expressions remain visible.
    raw = text.casefold()
    out: list[str] = []
    for match in WORD_RE.finditer(raw):
        token = match.group(0)
        if "\u4e00" <= token[0] <= "\u9fff":
            out.extend(token[i:i + 2] for i in range(len(token) - 1))
            if len(token) == 1:
                out.append(token)
        else:
            out.append(token)
    # Local non-whitespace shingles preserve punctuation-bearing structures
    # without allowing a long input to dominate the feature set.
    compact = re.sub(r"\s+", "", raw)
    out.extend("#" + compact[i:i + 3] for i in range(max(0, len(compact) - 2)))
    return out


class Candidate(MemorySystem):
    """Retrieve examples by rare lexical and local structural feature overlap."""

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []

    def _rank(self, query: str) -> list[tuple[float, dict[str, str]]]:
        if not self.examples:
            return []
        qtf: dict[str, int] = {}
        for term in _features(query):
            qtf[term] = qtf.get(term, 0) + 1
        docs = [_features(row["input"]) for row in self.examples]
        df: dict[str, int] = {}
        for doc in docs:
            for term in set(doc):
                df[term] = df.get(term, 0) + 1
        n = len(docs)
        qweights = {t: (1 + math.log(freq)) * math.log(1 + (n + 1) / (1 + df.get(t, 0))) for t, freq in qtf.items()}
        qnorm = math.sqrt(sum(w * w for w in qweights.values())) or 1.0
        scored = []
        for row, doc in zip(self.examples, docs):
            tf: dict[str, int] = {}
            for term in doc:
                tf[term] = tf.get(term, 0) + 1
            dot = sum(w * (1 + math.log(tf[t])) for t, w in qweights.items() if t in tf)
            dnorm = math.sqrt(sum((1 + math.log(freq)) ** 2 for freq in tf.values())) or 1.0
            score = dot / (qnorm * dnorm)
            if score > 0:
                scored.append((score, row))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return scored[:5]

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        selected = self._rank(input)
        examples = "\n\n".join(
            f"Example {i + 1} (feature match {score:.3f}):\nInput: {row['input'][:1500]}\nExpected answer: {row['target']}"
            for i, (score, row) in enumerate(selected)
        ) or "No examples are available yet."
        response = self.call_llm(PROMPT.format(examples=examples, input=input))
        return extract_json_field(response, "final_answer"), {"full_response": response, "num_examples": len(selected)}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for row in batch_results:
            self.examples.append({"input": str(row["input"]), "target": str(row["ground_truth"])})

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, ensure_ascii=False)

    def set_state(self, state: str) -> None:
        self.examples = json.loads(state).get("examples", [])
