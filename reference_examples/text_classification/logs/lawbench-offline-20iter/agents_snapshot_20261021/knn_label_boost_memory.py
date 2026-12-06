"""kNN label-boosted retrieval: use nearest-neighbor label voting to bias Phase 2 selection toward likely labels."""

import hashlib
import json
import random
from collections import defaultdict
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{label_catalog}

{label_prior}

{examples_section}

**Problem:**
{input}

**Instructions:**
- Use the examples above as reference for how to answer
- Consider the suggested charges but verify against case facts
- Your answer must use the exact label names shown in the examples
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

MAX_CHARS = 30000
CATALOG_PREFIX = "Known labels:\n"
COVERAGE_BUDGET_RATIO = 0.6
KNN_K = 10
KNN_TOP_LABELS = 5
BOOST_TOP = 2.0
BOOST_MID = 1.5


def _seed_for_input(input_text: str) -> int:
    return int.from_bytes(hashlib.sha256(input_text.encode()).digest()[:8], "big")


def _parse_labels(target: str) -> set[str]:
    target = target.replace("；", ";")
    return {c.strip() for c in target.split(";") if c.strip()}


def _char_bigrams(text: str) -> set[tuple[str, str]]:
    return set(zip(text, text[1:]))


def _bigram_similarity(a_bigrams: set, b_bigrams: set) -> float:
    if not a_bigrams or not b_bigrams:
        return 0.0
    return len(a_bigrams & b_bigrams) / len(a_bigrams | b_bigrams)


class KnnLabelBoostMemory(MemorySystem):
    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self._label_to_indices: dict[str, list[int]] = defaultdict(list)
        self._all_labels: set[str] = set()
        self._bigram_cache: list[set] = []

    def _rebuild_index(self):
        self._label_to_indices = defaultdict(list)
        self._all_labels = set()
        self._bigram_cache = []
        for i, ex in enumerate(self.examples):
            labels = _parse_labels(ex["target"])
            self._all_labels.update(labels)
            for label in labels:
                self._label_to_indices[label].append(i)
            text = ex.get("raw_question", ex["input"])
            self._bigram_cache.append(_char_bigrams(text))

    def _build_label_catalog(self) -> str:
        if not self._all_labels:
            return ""
        labels_str = ", ".join(sorted(self._all_labels))
        return CATALOG_PREFIX + labels_str

    @staticmethod
    def _ex_text_len(ex: dict) -> int:
        q = ex.get("raw_question", ex["input"])
        return len(f"Q: {q}\nA: {ex['target']}") + 2

    def _knn_label_votes(self, query_bigrams: set) -> list[tuple[str, float]]:
        """Compute kNN label voting: find K nearest examples, vote by their labels weighted by similarity."""
        sims = []
        for i in range(len(self.examples)):
            sim = _bigram_similarity(query_bigrams, self._bigram_cache[i])
            sims.append((i, sim))
        sims.sort(key=lambda x: -x[1])

        label_votes: dict[str, float] = defaultdict(float)
        for idx, sim in sims[:KNN_K]:
            for label in _parse_labels(self.examples[idx]["target"]):
                label_votes[label] += sim

        ranked = sorted(label_votes.items(), key=lambda x: -x[1])
        return ranked

    def _build_label_prior(self, ranked_labels: list[tuple[str, float]]) -> str:
        """Build a label prior section from kNN voting results."""
        if not ranked_labels:
            return ""
        top = ranked_labels[:KNN_TOP_LABELS]
        parts = [f"{label} ({vote:.3f})" for label, vote in top]
        return "Suggested charges (by similarity to known cases): " + ", ".join(parts)

    def _boosted_select(self, query_text: str, seed: int, budget: int,
                        boosted_labels: set[str], mid_labels: set[str]) -> list[int]:
        """Two-phase selection with kNN label boosting in Phase 2."""
        if not self.examples:
            return []

        rng = random.Random(seed)
        coverage_budget = int(budget * COVERAGE_BUDGET_RATIO)

        uncovered = set(self._all_labels)
        selected_idx = set()
        selected_order = []
        total_chars = 0
        indices = list(range(len(self.examples)))

        while uncovered:
            best_idx = None
            best_coverage = 0
            best_len = float("inf")

            rng.shuffle(indices)
            for idx in indices:
                if idx in selected_idx:
                    continue
                ex = self.examples[idx]
                labels = _parse_labels(ex["target"])
                new_cov = len(labels & uncovered)
                elen = self._ex_text_len(ex)

                if total_chars + elen > coverage_budget:
                    continue

                if new_cov > best_coverage or (
                    new_cov == best_coverage and elen < best_len
                ):
                    best_idx = idx
                    best_coverage = new_cov
                    best_len = elen

            if best_idx is None or best_coverage == 0:
                break

            selected_idx.add(best_idx)
            selected_order.append(best_idx)
            total_chars += self._ex_text_len(self.examples[best_idx])
            uncovered -= _parse_labels(self.examples[best_idx]["target"])

        query_bigrams = _char_bigrams(query_text)
        remaining = []
        for i in range(len(self.examples)):
            if i in selected_idx:
                continue
            raw_sim = _bigram_similarity(query_bigrams, self._bigram_cache[i])
            ex_labels = _parse_labels(self.examples[i]["target"])
            boost = 1.0
            if ex_labels & boosted_labels:
                boost = BOOST_TOP
            elif ex_labels & mid_labels:
                boost = BOOST_MID
            remaining.append((i, raw_sim * boost))

        remaining.sort(key=lambda x: -x[1])

        for idx, _score in remaining:
            elen = self._ex_text_len(self.examples[idx])
            if total_chars + elen > budget:
                continue
            selected_idx.add(idx)
            selected_order.append(idx)
            total_chars += elen

        return selected_order

    def _format_examples_section(self, input_text: str, seed: int):
        catalog = self._build_label_catalog()
        query_bigrams = _char_bigrams(input_text)
        ranked_labels = self._knn_label_votes(query_bigrams)
        label_prior = self._build_label_prior(ranked_labels)

        boosted_labels = {l for l, _ in ranked_labels[:3]}
        mid_labels = {l for l, _ in ranked_labels[3:KNN_TOP_LABELS]}

        example_budget = MAX_CHARS - len(catalog) - len(label_prior) - 150
        selected_indices = self._boosted_select(input_text, seed, example_budget,
                                                 boosted_labels, mid_labels)

        parts = []
        for idx in selected_indices:
            ex = self.examples[idx]
            q = ex.get("raw_question", ex["input"])
            parts.append(f"Q: {q}\nA: {ex['target']}")

        return catalog, label_prior, "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        seed = _seed_for_input(input)
        label_catalog, label_prior, examples_section = self._format_examples_section(input, seed)
        prompt = PROMPT_TEMPLATE.format(
            label_catalog=label_catalog,
            label_prior=label_prior,
            examples_section=examples_section,
            input=input,
        )

        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")

        return answer, {
            "full_response": response,
            "num_examples": len(self.examples),
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
        self._rebuild_index()

    def get_context_length(self) -> int:
        catalog = self._build_label_catalog()
        dummy_query = self.examples[0].get("raw_question", self.examples[0]["input"]) if self.examples else ""
        query_bigrams = _char_bigrams(dummy_query)
        ranked_labels = self._knn_label_votes(query_bigrams)
        label_prior = self._build_label_prior(ranked_labels)
        boosted = {l for l, _ in ranked_labels[:3]}
        mid = {l for l, _ in ranked_labels[3:KNN_TOP_LABELS]}
        selected = self._boosted_select(dummy_query, 42,
                                         MAX_CHARS - len(catalog) - len(label_prior) - 150,
                                         boosted, mid)
        total = len(catalog) + len(label_prior)
        for idx in selected:
            total += self._ex_text_len(self.examples[idx])
        return total

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, indent=2)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._rebuild_index()
