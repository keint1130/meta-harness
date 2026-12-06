"""Centroid Retrieval — label-level prototype matching for example selection.

Instead of ranking individual examples by similarity, computes a centroid
(average TF-IDF vector) for each label and ranks LABELS by centroid-to-query
similarity. Then selects the most similar examples from the top-ranked labels.
This changes the retrieval unit from examples to labels, improving label recall
especially on high-cardinality tasks where many labels compete for context.
"""

import json
import math
import re
from collections import Counter, defaultdict
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{label_hint}{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- The candidate categories above show the most likely labels for this input
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

MAX_CHARS = 30000
MAX_PER_LABEL = 3
TOP_LABELS_HINT = 10


def _tokenize(text: str) -> set[str]:
    tokens = set(re.findall(r"[a-zA-Z0-9]+", text.lower()))
    chinese = re.findall(r"[一-鿿]", text)
    tokens.update(chinese)
    for i in range(len(chinese) - 1):
        tokens.add(chinese[i] + chinese[i + 1])
    return tokens


def _avg_vectors(vecs: list[dict[str, float]]) -> dict[str, float]:
    result: dict[str, float] = {}
    n = len(vecs)
    if n == 0:
        return result
    for v in vecs:
        for k, val in v.items():
            result[k] = result.get(k, 0.0) + val
    return {k: v / n for k, v in result.items()}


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


class CentroidRetrieval(MemorySystem):
    """Label-level centroid matching for example selection."""

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self._token_cache: list[set[str]] = []
        self._tfidf_index = TFIDFIndex()
        self._vec_cache: list[dict[str, float]] = []
        self._label_indices: dict[str, list[int]] = defaultdict(list)
        self._centroids: dict[str, dict[str, float]] = {}

    def _rebuild_vectors(self) -> None:
        self._vec_cache = [
            self._tfidf_index.tfidf_vector(tokens) for tokens in self._token_cache
        ]
        self._rebuild_centroids()

    def _rebuild_centroids(self) -> None:
        self._centroids = {}
        for label, indices in self._label_indices.items():
            vecs = [self._vec_cache[i] for i in indices]
            self._centroids[label] = _avg_vectors(vecs)

    def _rank_labels(self, query_vec: dict[str, float]) -> list[tuple[float, str]]:
        scored = []
        for label, centroid in self._centroids.items():
            sim = self._tfidf_index.cosine_similarity(query_vec, centroid)
            scored.append((sim, label))
        scored.sort(reverse=True)
        return scored

    def _build_label_hint(self, ranked_labels: list[tuple[float, str]]) -> str:
        k = min(TOP_LABELS_HINT, len(ranked_labels))
        if k == 0:
            return ""
        lines = ["**Candidate categories (by relevance):**"]
        for sim, label in ranked_labels[:k]:
            n = len(self._label_indices[label])
            lines.append(f"- {label} ({n} example{'s' if n > 1 else ''})")
        return "\n".join(lines) + "\n\n"

    def _select_from_ranked_labels(
        self, ranked_labels: list[tuple[float, str]], query_vec: dict[str, float]
    ) -> list[dict[str, str]]:
        if not self.examples:
            return []

        selected: list[dict[str, str]] = []
        total_chars = 0

        for _, label in ranked_labels:
            indices = self._label_indices[label]
            ex_scored = []
            for i in indices:
                sim = self._tfidf_index.cosine_similarity(query_vec, self._vec_cache[i])
                ex_scored.append((sim, i))
            ex_scored.sort(reverse=True)

            count = 0
            for sim, i in ex_scored:
                if count >= MAX_PER_LABEL:
                    break
                ex = self.examples[i]
                raw_q = ex.get("raw_question", ex["input"])
                part_len = len(f"Q: {raw_q}\nA: {label}") + 2
                if total_chars + part_len > MAX_CHARS:
                    continue
                selected.append(ex)
                total_chars += part_len
                count += 1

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
        ranked_labels = self._rank_labels(query_vec)

        label_hint = self._build_label_hint(ranked_labels)
        selected = self._select_from_ranked_labels(ranked_labels, query_vec)

        selected.reverse()

        parts = []
        for ex in selected:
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
            "num_labels_ranked": len(ranked_labels),
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            idx = len(self.examples)
            self.examples.append(ex)
            raw_q = ex.get("raw_question", ex["input"])
            tokens = _tokenize(raw_q)
            self._token_cache.append(tokens)
            self._tfidf_index.add_document(tokens)
            self._label_indices[ex["target"]].append(idx)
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
        self._label_indices = defaultdict(list)
        for i, ex in enumerate(self.examples):
            tokens = self._token_cache[i]
            self._tfidf_index.add_document(tokens)
            self._label_indices[ex["target"]].append(i)
        self._rebuild_vectors()
