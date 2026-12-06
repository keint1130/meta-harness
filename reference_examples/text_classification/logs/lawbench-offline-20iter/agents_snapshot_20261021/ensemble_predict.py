"""Ensemble predict: 3 independent LLM calls with different example subsets, majority vote."""

import hashlib
import json
import random
from collections import Counter, defaultdict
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
- Your answer must use the exact label names shown in the examples
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

MAX_CHARS = 30000
CATALOG_PREFIX = "Known labels:\n"
PER_CALL_BUDGET_RATIO = 0.33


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


class EnsemblePredict(MemorySystem):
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

    def _select_by_similarity(self, query_text: str, budget: int) -> list[dict[str, str]]:
        query_bigrams = _char_bigrams(query_text)
        scored = []
        for i in range(len(self.examples)):
            sim = _bigram_similarity(query_bigrams, self._bigram_cache[i])
            scored.append((i, sim))
        scored.sort(key=lambda x: -x[1])

        selected = []
        total_chars = 0
        for idx, _sim in scored:
            elen = self._ex_text_len(self.examples[idx])
            if total_chars + elen > budget:
                continue
            selected.append(self.examples[idx])
            total_chars += elen
        return selected

    def _select_by_coverage(self, seed: int, budget: int) -> list[dict[str, str]]:
        rng = random.Random(seed)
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

                if total_chars + elen > budget:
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

        remaining = [i for i in range(len(self.examples)) if i not in selected_idx]
        rng.shuffle(remaining)
        for idx in remaining:
            elen = self._ex_text_len(self.examples[idx])
            if total_chars + elen > budget:
                continue
            selected_idx.add(idx)
            selected_order.append(idx)
            total_chars += elen

        return [self.examples[i] for i in selected_order]

    def _select_hybrid(self, query_text: str, seed: int, budget: int) -> list[dict[str, str]]:
        rng = random.Random(seed)
        coverage_budget = int(budget * 0.6)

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

        return [self.examples[i] for i in selected_order]

    def _format_prompt(self, examples: list[dict[str, str]], input_text: str, label_catalog: str) -> str:
        parts = []
        for ex in examples:
            q = ex.get("raw_question", ex["input"])
            parts.append(f"Q: {q}\nA: {ex['target']}")
        examples_section = "\n\n".join(parts)
        return PROMPT_TEMPLATE.format(
            label_catalog=label_catalog,
            examples_section=examples_section,
            input=input_text,
        )

    @staticmethod
    def _majority_vote(predictions: list[str]) -> str:
        if not predictions:
            return ""
        counts = Counter(predictions)
        max_count = max(counts.values())
        winners = [p for p, c in counts.items() if c == max_count]
        if len(winners) == 1:
            return winners[0]
        for p in predictions:
            if p in winners:
                return p
        return winners[0]

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        seed = _seed_for_input(input)
        label_catalog = self._build_label_catalog()
        per_call_budget = int((MAX_CHARS - len(label_catalog) - 100) * PER_CALL_BUDGET_RATIO)

        if not self.examples:
            prompt = PROMPT_TEMPLATE.format(
                label_catalog=label_catalog,
                examples_section="",
                input=input,
            )
            response = self.call_llm(prompt)
            answer = extract_json_field(response, "final_answer")
            return answer, {"full_response": response, "strategy": "cold_start"}

        sim_examples = self._select_by_similarity(input, per_call_budget)
        cov_examples = self._select_by_coverage(seed, per_call_budget)
        hyb_examples = self._select_hybrid(input, seed, per_call_budget)

        prompt_sim = self._format_prompt(sim_examples, input, label_catalog)
        prompt_cov = self._format_prompt(cov_examples, input, label_catalog)
        prompt_hyb = self._format_prompt(hyb_examples, input, label_catalog)

        resp_sim = self.call_llm(prompt_sim)
        resp_cov = self.call_llm(prompt_cov)
        resp_hyb = self.call_llm(prompt_hyb)

        ans_sim = extract_json_field(resp_sim, "final_answer")
        ans_cov = extract_json_field(resp_cov, "final_answer")
        ans_hyb = extract_json_field(resp_hyb, "final_answer")

        predictions = [ans_sim, ans_cov, ans_hyb]
        final_answer = self._majority_vote(predictions)

        return final_answer, {
            "full_response": resp_sim,
            "predictions": predictions,
            "strategy": "ensemble",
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
        per_call_budget = int((MAX_CHARS - len(catalog) - 100) * PER_CALL_BUDGET_RATIO)
        dummy_query = self.examples[0].get("raw_question", self.examples[0]["input"]) if self.examples else ""
        selected = self._select_by_similarity(dummy_query, per_call_budget)
        total = len(catalog)
        for ex in selected:
            q = ex.get("raw_question", ex["input"])
            total += len(f"Q: {q}\nA: {ex['target']}") + 2
        return total * 3

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, indent=2)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._rebuild_index()
