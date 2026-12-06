"""Difficulty-Aware Retrieval — tracks per-example helpfulness during training.

During training predictions, records which stored examples were in context.
After seeing the result (correct/wrong), updates each example's helpfulness
score: +1 if the prediction was correct, -1 if wrong. At retrieval time,
similarity scores are blended with helpfulness to boost genuinely useful
examples and suppress misleading ones.

Key difference from tfidf_retrieval: learns WHICH examples help the model
succeed, not just which are textually similar.
"""

import json
import math
import re
from collections import Counter
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

MAX_CHARS = 30000
HELPFULNESS_WEIGHT = 0.3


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


class DifficultyAware(MemorySystem):
    """Few-shot memory that tracks per-example helpfulness to guide retrieval."""

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self._token_cache: list[set[str]] = []
        self._tfidf_index = TFIDFIndex()
        self._vec_cache: list[dict[str, float]] = []
        self._helpfulness: list[float] = []
        self._help_counts: list[int] = []

    def _rebuild_vectors(self) -> None:
        self._vec_cache = [
            self._tfidf_index.tfidf_vector(tokens) for tokens in self._token_cache
        ]

    def _helpfulness_multiplier(self, idx: int) -> float:
        if self._help_counts[idx] == 0:
            return 1.0
        avg = self._helpfulness[idx] / self._help_counts[idx]
        return 1.0 + HELPFULNESS_WEIGHT * avg

    def _select_examples(self, query_tokens: set[str]) -> tuple[list[dict[str, str]], list[int]]:
        if not self.examples:
            return [], []

        query_vec = self._tfidf_index.tfidf_vector(query_tokens)

        raw_scored = []
        for i in range(len(self.examples)):
            sim = self._tfidf_index.cosine_similarity(query_vec, self._vec_cache[i])
            raw_scored.append((sim, i))
        raw_scored.sort(reverse=True)

        selected_indices: set[int] = set()
        selected_order: list[int] = []
        total_chars = 0
        all_labels = set(ex["target"] for ex in self.examples)
        uncovered = set(all_labels)

        # Pass 1: label diversity — pick most similar example per uncovered label
        for sim, i in raw_scored:
            label = self.examples[i]["target"]
            if label not in uncovered:
                continue
            raw_q = self.examples[i].get("raw_question", self.examples[i]["input"])
            part_len = len(f"Q: {raw_q}\nA: {label}") + 2
            if total_chars + part_len > MAX_CHARS:
                continue
            selected_indices.add(i)
            selected_order.append(i)
            total_chars += part_len
            uncovered.discard(label)

        # Pass 2: fill remaining budget using helpfulness-adjusted similarity
        adjusted = []
        for sim, i in raw_scored:
            if i in selected_indices:
                continue
            adj_score = sim * self._helpfulness_multiplier(i)
            adjusted.append((adj_score, i))
        adjusted.sort(reverse=True)

        for adj_score, i in adjusted:
            ex = self.examples[i]
            raw_q = ex.get("raw_question", ex["input"])
            part_len = len(f"Q: {raw_q}\nA: {ex['target']}") + 2
            if total_chars + part_len > MAX_CHARS:
                continue
            selected_indices.add(i)
            selected_order.append(i)
            total_chars += part_len

        result = []
        for sim, i in raw_scored:
            if i in selected_indices:
                result.append(self.examples[i])
        return result, selected_order

    def predict(self, input_text: str) -> tuple[str, dict[str, Any]]:
        query_tokens = _tokenize(input_text)
        selected, selected_indices = self._select_examples(query_tokens)

        parts = []
        for ex in selected:
            raw_q = ex.get("raw_question", ex["input"])
            parts.append(f"Q: {raw_q}\nA: {ex['target']}")
        examples_section = "\n\n".join(parts)

        prompt = PROMPT_TEMPLATE.format(
            examples_section=examples_section,
            input=input_text,
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {
            "full_response": response,
            "num_examples": len(self.examples),
            "num_selected": len(selected),
            "selected_indices": selected_indices,
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            # Update helpfulness for examples that were in context during prediction
            selected_indices = r.get("metadata", {}).get("selected_indices", [])
            signal = 1.0 if r["was_correct"] else -1.0
            for idx in selected_indices:
                if 0 <= idx < len(self._helpfulness):
                    self._helpfulness[idx] += signal
                    self._help_counts[idx] += 1

            # Store the new training example
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
            raw_q = ex.get("raw_question", ex["input"])
            tokens = _tokenize(raw_q)
            self._token_cache.append(tokens)
            self._tfidf_index.add_document(tokens)
            self._helpfulness.append(0.0)
            self._help_counts.append(0)
        self._rebuild_vectors()

    def get_state(self) -> str:
        return json.dumps({
            "examples": self.examples,
            "helpfulness": self._helpfulness,
            "help_counts": self._help_counts,
        }, indent=2)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._helpfulness = data.get("helpfulness", [0.0] * len(self.examples))
        self._help_counts = data.get("help_counts", [0] * len(self.examples))
        self._token_cache = [
            _tokenize(ex.get("raw_question", ex["input"])) for ex in self.examples
        ]
        self._tfidf_index = TFIDFIndex()
        for tokens in self._token_cache:
            self._tfidf_index.add_document(tokens)
        self._rebuild_vectors()
        while len(self._helpfulness) < len(self.examples):
            self._helpfulness.append(0.0)
            self._help_counts.append(0)
