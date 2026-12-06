from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

TOKEN_RE = re.compile(r"[A-Za-z0-9]+|[\u4e00-\u9fff]{2,}|[^\W\d_]", re.UNICODE)
PROMPT = """The label evidence below summarizes which input terms have appeared with each learned answer. Treat it as a set of tentative clues, not a rule; use the current problem's complete content and output requirements.

Label evidence:
{evidence}

Closest labeled examples:
{examples}

Current problem:
{input}

Return JSON with a concise final_answer field:
{{"reasoning":"brief analysis","final_answer":"answer"}}"""


def _tokens(text: str) -> set[str]:
    found: set[str] = set()
    for token in TOKEN_RE.findall(text.casefold()):
        found.add(token)
        if token and "\u4e00" <= token[0] <= "\u9fff":
            found.update(token[i:i + 2] for i in range(len(token) - 1))
    return found


class Candidate(MemorySystem):
    """Build label-conditioned term profiles and expose compact discriminative evidence."""

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []

    def _label_evidence(self, query: str) -> list[tuple[float, str, list[str]]]:
        if not self.examples:
            return []
        docs = [_tokens(row["input"]) for row in self.examples]
        labels: dict[str, list[int]] = defaultdict(list)
        global_df: Counter[str] = Counter()
        label_df: dict[str, Counter[str]] = defaultdict(Counter)
        for i, (row, doc) in enumerate(zip(self.examples, docs)):
            label = row["target"]
            labels[label].append(i)
            global_df.update(doc)
            label_df[label].update(doc)
        q = _tokens(query)
        total = len(self.examples)
        ranked = []
        for label, indexes in labels.items():
            # Smoothed label likelihood ratio for query terms, weighted toward rare terms.
            score = math.log((len(indexes) + 1) / (total + len(labels)))
            terms = []
            for term in q:
                in_label = label_df[label][term]
                in_other = global_df[term] - in_label
                lift = math.log((in_label + 0.5) / (len(indexes) + 1)) - math.log((in_other + 0.5) / (total - len(indexes) + 1))
                if lift > 0:
                    score += lift / math.sqrt(1 + global_df[term])
                    terms.append((lift, term))
            terms.sort(reverse=True)
            ranked.append((score, label, [term for _, term in terms[:5]]))
        return sorted(ranked, reverse=True)[:4]

    def _neighbors(self, query: str) -> list[dict[str, str]]:
        q = _tokens(query)
        scored = []
        for i, row in enumerate(self.examples):
            doc = _tokens(row["input"])
            score = len(q & doc) / max(1, len(q))
            if score:
                scored.append((score, i, row))
        scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
        return [row for _, _, row in scored[:3]]

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        profiles = self._label_evidence(input)
        evidence = "\n".join(
            f"Possible answer {i + 1}: {label} (input cues: {', '.join(terms) or 'weak lexical match'})"
            for i, (_, label, terms) in enumerate(profiles)
        ) or "No learned label evidence is available yet."
        neighbors = self._neighbors(input)
        examples = "\n\n".join(
            f"Example {i + 1}:\nInput: {row['input'][:900]}\nExpected answer: {row['target']}"
            for i, row in enumerate(neighbors)
        ) or "No labeled examples are available yet."
        response = self.call_llm(PROMPT.format(evidence=evidence, examples=examples, input=input))
        return extract_json_field(response, "final_answer"), {
            "full_response": response,
            "num_examples": len(neighbors),
            "candidate_labels": [label for _, label, _ in profiles],
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for row in batch_results:
            self.examples.append({"input": str(row["input"]), "target": str(row["ground_truth"])})

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, ensure_ascii=False)

    def set_state(self, state: str) -> None:
        self.examples = json.loads(state).get("examples", [])
