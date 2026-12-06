"""Negative-label annotated memory: teach the model what charges to reject.

For each training example, finds the most label-name-similar but different charge and annotates
the example with "(NOT [confusable_charge])". This provides explicit negative classification
signal — the model learns not just what a case IS but what it is NOT.

Key mechanism: Label-name character overlap identifies semantically confusable charges
(e.g., 挪用资金 vs 挪用公款) and adds disambiguation hints directly in the example answers.
"""

import hashlib
import json
import random
from collections import defaultdict
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{label_catalog}

{examples_section}

**Problem:**
{input}

**Instructions:**
- Use the examples above as reference for how to answer
- Pay attention to "NOT" annotations — they show which similar charges do NOT apply
- Your answer must use the exact label names shown in the examples
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

MAX_CHARS = 30000
CATALOG_PREFIX = "Known labels:\n"
COVERAGE_BUDGET_RATIO = 0.6
LABEL_SIM_THRESHOLD = 0.3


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


def _label_name_similarity(a: str, b: str) -> float:
    chars_a = set(a)
    chars_b = set(b)
    if not chars_a or not chars_b:
        return 0.0
    return len(chars_a & chars_b) / len(chars_a | chars_b)


class NegativeLabelMemory(MemorySystem):
    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self._label_to_indices: dict[str, list[int]] = defaultdict(list)
        self._all_labels: set[str] = set()
        self._bigram_cache: list[set] = []
        self._confusable_map: dict[str, str] = {}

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

    def _compute_confusable_map(self):
        self._confusable_map = {}
        labels = sorted(self._all_labels)
        for label in labels:
            best_sim = 0.0
            best_other = None
            for other in labels:
                if other == label:
                    continue
                sim = _label_name_similarity(label, other)
                if sim > best_sim:
                    best_sim = sim
                    best_other = other
            if best_other and best_sim >= LABEL_SIM_THRESHOLD:
                self._confusable_map[label] = best_other

    def _build_label_catalog(self) -> str:
        if not self._all_labels:
            return ""
        labels_str = ", ".join(sorted(self._all_labels))
        return CATALOG_PREFIX + labels_str

    def _ex_text_len(self, ex: dict) -> int:
        q = ex.get("raw_question", ex["input"])
        base = len(f"Q: {q}\nA: {ex['target']}") + 2
        labels = _parse_labels(ex["target"])
        for label in labels:
            if label in self._confusable_map:
                base += len(f" (NOT {self._confusable_map[label]})")
        return base

    def _format_answer(self, ex: dict) -> str:
        target = ex["target"]
        labels = _parse_labels(target)
        negations = []
        for label in labels:
            if label in self._confusable_map:
                negations.append(self._confusable_map[label])
        if negations:
            neg_str = ", ".join(sorted(set(negations)))
            return f"{target} (NOT {neg_str})"
        return target

    def _hybrid_select(self, query_text: str, seed: int, budget: int) -> list[int]:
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
            sim = _bigram_similarity(query_bigrams, self._bigram_cache[i])
            remaining.append((i, sim))

        remaining.sort(key=lambda x: -x[1])

        for idx, _sim in remaining:
            elen = self._ex_text_len(self.examples[idx])
            if total_chars + elen > budget:
                continue
            selected_idx.add(idx)
            selected_order.append(idx)
            total_chars += elen

        return selected_order

    def _format_examples_section(self, input_text: str, seed: int):
        catalog = self._build_label_catalog()
        example_budget = MAX_CHARS - len(catalog) - 100

        selected_indices = self._hybrid_select(input_text, seed, example_budget)

        parts = []
        for idx in selected_indices:
            ex = self.examples[idx]
            q = ex.get("raw_question", ex["input"])
            answer = self._format_answer(ex)
            parts.append(f"Q: {q}\nA: {answer}")

        return catalog, "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        seed = _seed_for_input(input)
        label_catalog, examples_section = self._format_examples_section(input, seed)
        prompt = PROMPT_TEMPLATE.format(
            label_catalog=label_catalog,
            examples_section=examples_section,
            input=input,
        )

        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")

        return answer, {
            "full_response": response,
            "num_examples": len(self.examples),
            "num_confusable_labels": len(self._confusable_map),
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
        self._rebuild_index()
        self._compute_confusable_map()

    def get_context_length(self) -> int:
        catalog = self._build_label_catalog()
        dummy_query = (
            self.examples[0].get("raw_question", self.examples[0]["input"])
            if self.examples
            else ""
        )
        selected = self._hybrid_select(
            dummy_query, 42, MAX_CHARS - len(catalog) - 100
        )
        total = len(catalog)
        for idx in selected:
            total += self._ex_text_len(self.examples[idx])
        return total

    def get_state(self) -> str:
        return json.dumps(
            {"examples": self.examples, "confusable_map": self._confusable_map},
            indent=2,
        )

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._confusable_map = data.get("confusable_map", {})
        self._rebuild_index()
        if not self._confusable_map and self._all_labels:
            self._compute_confusable_map()
