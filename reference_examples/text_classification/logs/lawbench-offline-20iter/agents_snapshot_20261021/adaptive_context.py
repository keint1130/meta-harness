"""Adaptive context: organized prompt with sectioned examples and similarity-based ordering."""

import hashlib
import json
import random
from collections import defaultdict
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{label_catalog}

{reference_section}

{relevant_section}

**Problem:**
{input}

**Instructions:**
- Pay close attention to the closely related cases above
- Your answer must use the exact label names shown in the examples
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

MAX_CHARS = 30000
CATALOG_PREFIX = "Known labels:\n"
RELEVANT_BUDGET_RATIO = 0.35
NUM_RELEVANT_TARGET = 12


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


class AdaptiveContext(MemorySystem):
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

    def _build_organized_sections(self, query_text: str, seed: int, budget: int):
        if not self.examples:
            return "", ""

        rng = random.Random(seed)
        query_bigrams = _char_bigrams(query_text)
        sims = [_bigram_similarity(query_bigrams, bg) for bg in self._bigram_cache]

        relevant_budget = int(budget * RELEVANT_BUDGET_RATIO)
        reference_budget = budget - relevant_budget

        # Phase 1: Select relevant examples (top by similarity)
        ranked = sorted(range(len(self.examples)), key=lambda i: -sims[i])
        relevant_idx: set[int] = set()
        relevant_order: list[int] = []
        relevant_chars = 0

        for idx in ranked:
            if len(relevant_order) >= NUM_RELEVANT_TARGET:
                break
            elen = self._ex_text_len(self.examples[idx])
            if relevant_chars + elen > relevant_budget:
                continue
            relevant_idx.add(idx)
            relevant_order.append(idx)
            relevant_chars += elen

        # Phase 2: Greedy coverage for reference section
        uncovered = set(self._all_labels)
        for idx in relevant_idx:
            uncovered -= _parse_labels(self.examples[idx]["target"])

        reference_idx: set[int] = set()
        reference_order: list[int] = []
        reference_chars = 0
        indices = list(range(len(self.examples)))

        while uncovered:
            best_idx = None
            best_coverage = 0
            best_len = float("inf")

            rng.shuffle(indices)
            for idx in indices:
                if idx in relevant_idx or idx in reference_idx:
                    continue
                ex = self.examples[idx]
                labels = _parse_labels(ex["target"])
                new_cov = len(labels & uncovered)
                elen = self._ex_text_len(ex)

                if reference_chars + elen > reference_budget:
                    continue

                if new_cov > best_coverage or (
                    new_cov == best_coverage and elen < best_len
                ):
                    best_idx = idx
                    best_coverage = new_cov
                    best_len = elen

            if best_idx is None or best_coverage == 0:
                break

            reference_idx.add(best_idx)
            reference_order.append(best_idx)
            reference_chars += self._ex_text_len(self.examples[best_idx])
            uncovered -= _parse_labels(self.examples[best_idx]["target"])

        # Fill remaining reference budget with similarity backfill
        remaining = []
        for i in range(len(self.examples)):
            if i in relevant_idx or i in reference_idx:
                continue
            remaining.append((i, sims[i]))
        remaining.sort(key=lambda x: -x[1])

        for idx, _ in remaining:
            elen = self._ex_text_len(self.examples[idx])
            if reference_chars + elen > reference_budget:
                continue
            reference_idx.add(idx)
            reference_order.append(idx)
            reference_chars += elen

        # Format reference section
        ref_parts = []
        for idx in reference_order:
            ex = self.examples[idx]
            q = ex.get("raw_question", ex["input"])
            ref_parts.append(f"Q: {q}\nA: {ex['target']}")
        reference_section = ""
        if ref_parts:
            reference_section = "## Reference cases\n" + "\n\n".join(ref_parts)

        # Format relevant section: ascending similarity so most similar is last (near query)
        relevant_order_sorted = sorted(relevant_order, key=lambda i: sims[i])
        rel_parts = []
        for idx in relevant_order_sorted:
            ex = self.examples[idx]
            q = ex.get("raw_question", ex["input"])
            rel_parts.append(f"Q: {q}\nA: {ex['target']}")
        relevant_section = ""
        if rel_parts:
            relevant_section = "## Closely related cases\n" + "\n\n".join(rel_parts)

        return reference_section, relevant_section

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        seed = _seed_for_input(input)
        label_catalog = self._build_label_catalog()
        example_budget = MAX_CHARS - len(label_catalog) - 200

        reference_section, relevant_section = self._build_organized_sections(
            input, seed, example_budget
        )

        prompt = PROMPT_TEMPLATE.format(
            label_catalog=label_catalog,
            reference_section=reference_section,
            relevant_section=relevant_section,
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
        budget = MAX_CHARS - len(catalog) - 200
        ref, rel = self._build_organized_sections(dummy_query, 42, budget)
        return len(catalog) + len(ref) + len(rel)

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, indent=2)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._rebuild_index()
