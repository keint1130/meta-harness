"""Focused Similarity — pure similarity retrieval with reverse ordering.

Drops the label diversity pass entirely, selecting examples purely by
TF-IDF cosine similarity with a per-label cap. Presents examples in
REVERSE similarity order (least similar first, most similar last) so
the most informative examples appear closest to the query, exploiting
LLM recency bias. Also adds a compact neighbor-label distribution
section that tells the model which labels are most likely without
consuming context on full examples.
"""

import json
import math
import re
from collections import Counter
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{label_hint}{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- The label distribution hint above shows likely categories for similar inputs
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

MAX_CHARS = 30000
MAX_PER_LABEL = 3
LABEL_HINT_K = 20


def _tokenize(text: str) -> set[str]:
    tokens = set(re.findall(r"[a-zA-Z0-9]+", text.lower()))
    chinese = re.findall(r"[一-鿿]", text)
    tokens.update(chinese)
    for i in range(len(chinese) - 1):
        tokens.add(chinese[i] + chinese[i + 1])
    return tokens


class TFIDFIndex:
    __slots__ = ("doc_freqs", "num_docs")

    def __init__(self) -> None:
        self.doc_freqs: Counter = Counter()
        self.num_docs: int = 0

    def add_document(self, tokens: set[str]) -> None:
        self.num_docs += 1
        for t in tokens:
            self.doc_freqs[t] += 1

    def idf(self, term: str) -> float:
        df = self.doc_freqs.get(term, 0)
        if df == 0:
            return 0.0
        return math.log(1.0 + self.num_docs / df)

    def tfidf_vector(self, tokens: set[str]) -> dict[str, float]:
        return {t: self.idf(t) for t in tokens if self.doc_freqs.get(t, 0) > 0}

    def cosine_similarity(self, vec_a: dict[str, float], vec_b: dict[str, float]) -> float:
        common = vec_a.keys() & vec_b.keys()
        if not common:
            return 0.0
        dot = sum(vec_a[k] * vec_b[k] for k in common)
        norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
        norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        return dot / (norm_a * norm_b)


class FocusedSimilarity(MemorySystem):
    """Pure similarity retrieval with reverse ordering and label hint."""

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self._token_cache: list[set[str]] = []
        self._tfidf_index = TFIDFIndex()
        self._vec_cache: list[dict[str, float]] = []

    def _rebuild_vectors(self) -> None:
        self._vec_cache = [
            self._tfidf_index.tfidf_vector(tokens) for tokens in self._token_cache
        ]

    def _build_label_hint(self, scored: list[tuple[float, int]]) -> str:
        k = min(LABEL_HINT_K, len(scored))
        if k == 0:
            return ""
        label_votes = Counter()
        for _, i in scored[:k]:
            label_votes[self.examples[i]["target"]] += 1
        if not label_votes:
            return ""
        lines = ["**Labels most frequently seen for similar inputs:**"]
        for label, count in label_votes.most_common(10):
            lines.append(f"- {label} ({count}x)")
        return "\n".join(lines) + "\n\n"

    def _select_examples(self, scored: list[tuple[float, int]]) -> list[tuple[float, dict[str, str]]]:
        if not self.examples:
            return []

        selected: list[tuple[float, dict[str, str]]] = []
        total_chars = 0
        per_label_count: Counter = Counter()

        for sim, i in scored:
            ex = self.examples[i]
            label = ex["target"]
            if per_label_count[label] >= MAX_PER_LABEL:
                continue
            raw_q = ex.get("raw_question", ex["input"])
            part_len = len(f"Q: {raw_q}\nA: {label}") + 2
            if total_chars + part_len > MAX_CHARS:
                continue
            selected.append((sim, ex))
            total_chars += part_len
            per_label_count[label] += 1

        return selected

    def predict(self, input_text: str) -> tuple[str, dict[str, Any]]:
        query_tokens = _tokenize(input_text)

        if not self.examples:
            prompt = PROMPT_TEMPLATE.format(
                label_hint="", examples_section="", input=input_text
            )
            response = self.call_llm(prompt)
            answer = extract_json_field(response, "final_answer")
            return answer, {"full_response": response, "num_selected": 0}

        query_vec = self._tfidf_index.tfidf_vector(query_tokens)
        scored = []
        for i in range(len(self.examples)):
            sim = self._tfidf_index.cosine_similarity(query_vec, self._vec_cache[i])
            scored.append((sim, i))
        scored.sort(reverse=True)

        label_hint = self._build_label_hint(scored)
        selected = self._select_examples(scored)

        selected.reverse()

        parts = []
        for _, ex in selected:
            raw_q = ex.get("raw_question", ex["input"])
            parts.append(f"Q: {raw_q}\nA: {ex['target']}")
        examples_section = "\n\n".join(parts)

        prompt = PROMPT_TEMPLATE.format(
            label_hint=label_hint,
            examples_section=examples_section,
            input=input_text,
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {
            "full_response": response,
            "num_examples": len(self.examples),
            "num_selected": len(selected),
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
            raw_q = ex.get("raw_question", ex["input"])
            tokens = _tokenize(raw_q)
            self._token_cache.append(tokens)
            self._tfidf_index.add_document(tokens)
        self._rebuild_vectors()

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, indent=2)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._token_cache = [
            _tokenize(ex.get("raw_question", ex["input"])) for ex in self.examples
        ]
        self._tfidf_index = TFIDFIndex()
        for tokens in self._token_cache:
            self._tfidf_index.add_document(tokens)
        self._rebuild_vectors()
