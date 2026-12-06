"""Corrective CoT memory: generate corrective reasoning for incorrect predictions during training."""

import hashlib
import json
import random
import re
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
- Pay attention to the reasoning shown in examples — it demonstrates how to analyze cases
- Your answer must use the exact label names shown in the examples
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

CORRECTION_PROMPT = """For each case below, the initial classification was wrong.
Write a brief corrective reasoning (1-2 sentences) explaining why the correct
charge applies and what key fact distinguishes it from the wrong prediction.

{cases}

Respond in JSON: {{"reasonings": ["reasoning for case 1", "reasoning for case 2", ...]}}"""

MAX_CHARS = 30000
CATALOG_PREFIX = "Known labels:\n"
COVERAGE_BUDGET_RATIO = 0.6
CORRECTION_INTERVAL = 50
CORRECTION_START = 50
ERRORS_PER_BATCH = 5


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


class CorrectiveCotMemory(MemorySystem):
    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self._label_to_indices: dict[str, list[int]] = defaultdict(list)
        self._all_labels: set[str] = set()
        self._bigram_cache: list[set] = []
        self._pending_errors: list[dict[str, Any]] = []
        self._total_seen: int = 0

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

    def _ex_text_len(self, ex: dict, with_reasoning: bool = False) -> int:
        q = ex.get("raw_question", ex["input"])
        base = len(f"Q: {q}\nA: {ex['target']}") + 2
        if with_reasoning and ex.get("reasoning"):
            base += len(f"\nReasoning: {ex['reasoning']}")
        return base

    def _format_example(self, ex: dict, with_reasoning: bool = False) -> str:
        q = ex.get("raw_question", ex["input"])
        if with_reasoning and ex.get("reasoning"):
            return f"Q: {q}\nReasoning: {ex['reasoning']}\nA: {ex['target']}"
        return f"Q: {q}\nA: {ex['target']}"

    def _hybrid_select(self, query_text: str, seed: int, budget: int) -> tuple[list[int], list[int]]:
        if not self.examples:
            return [], []

        rng = random.Random(seed)
        coverage_budget = int(budget * COVERAGE_BUDGET_RATIO)

        uncovered = set(self._all_labels)
        selected_idx = set()
        coverage_order = []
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
                elen = self._ex_text_len(ex, with_reasoning=False)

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
            coverage_order.append(best_idx)
            total_chars += self._ex_text_len(self.examples[best_idx], with_reasoning=False)
            uncovered -= _parse_labels(self.examples[best_idx]["target"])

        query_bigrams = _char_bigrams(query_text)
        remaining = []
        for i in range(len(self.examples)):
            if i in selected_idx:
                continue
            sim = _bigram_similarity(query_bigrams, self._bigram_cache[i])
            remaining.append((i, sim))

        remaining.sort(key=lambda x: -x[1])

        similarity_order = []
        for idx, _sim in remaining:
            elen = self._ex_text_len(self.examples[idx], with_reasoning=True)
            if total_chars + elen > budget:
                elen_no_cot = self._ex_text_len(self.examples[idx], with_reasoning=False)
                if total_chars + elen_no_cot > budget:
                    continue
                similarity_order.append(idx)
                selected_idx.add(idx)
                total_chars += elen_no_cot
            else:
                selected_idx.add(idx)
                similarity_order.append(idx)
                total_chars += elen

        return coverage_order, similarity_order

    def _format_examples_section(self, input_text: str, seed: int):
        catalog = self._build_label_catalog()
        example_budget = MAX_CHARS - len(catalog) - 100

        coverage_indices, sim_indices = self._hybrid_select(input_text, seed, example_budget)

        parts = []
        for idx in coverage_indices:
            parts.append(self._format_example(self.examples[idx], with_reasoning=False))

        for idx in sim_indices:
            parts.append(self._format_example(self.examples[idx], with_reasoning=True))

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
            "num_with_reasoning": sum(1 for ex in self.examples if ex.get("reasoning")),
        }

    def _generate_corrective_reasoning(self):
        if not self._pending_errors:
            return
        errors_to_process = self._pending_errors[-ERRORS_PER_BATCH:]

        case_parts = []
        error_indices = []
        for i, err in enumerate(errors_to_process):
            case_text = err.get("raw_question", err["input"])[:300]
            case_parts.append(
                f"Case {i+1}:\nFacts: {case_text}\n"
                f"Wrong prediction: {err['prediction']}\n"
                f"Correct charge: {err['ground_truth']}"
            )
            error_indices.append(err["example_idx"])

        prompt = CORRECTION_PROMPT.format(cases="\n\n".join(case_parts))
        response = self.call_llm(prompt)

        reasonings = []
        try:
            data = json.loads(response)
            if isinstance(data, dict) and "reasonings" in data:
                reasonings = [str(r) for r in data["reasonings"] if r]
        except (json.JSONDecodeError, TypeError):
            pass

        if not reasonings:
            field = extract_json_field(response, "reasonings")
            if field:
                try:
                    parsed = json.loads(field)
                    if isinstance(parsed, list):
                        reasonings = [str(r) for r in parsed if r]
                except (json.JSONDecodeError, TypeError):
                    pass

        for idx, reasoning in zip(error_indices, reasonings):
            if reasoning and len(reasoning) > 10 and idx < len(self.examples):
                self.examples[idx]["reasoning"] = reasoning

        self._pending_errors.clear()

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]

            ex_idx = len(self.examples)
            self.examples.append(ex)
            self._total_seen += 1

            if not r.get("was_correct", True) and r.get("prediction"):
                pred_labels = _parse_labels(r["prediction"])
                actual_labels = _parse_labels(r["ground_truth"])
                if pred_labels != actual_labels:
                    self._pending_errors.append({
                        "input": r["input"],
                        "raw_question": r.get("raw_question", r["input"]),
                        "prediction": r["prediction"],
                        "ground_truth": r["ground_truth"],
                        "example_idx": ex_idx,
                    })

        self._rebuild_index()

        if (
            self._pending_errors
            and self._total_seen >= CORRECTION_START
            and self._total_seen % CORRECTION_INTERVAL == 0
        ):
            self._generate_corrective_reasoning()

    def get_context_length(self) -> int:
        catalog = self._build_label_catalog()
        dummy_query = self.examples[0].get("raw_question", self.examples[0]["input"]) if self.examples else ""
        cov, sim = self._hybrid_select(dummy_query, 42, MAX_CHARS - len(catalog) - 100)
        total = len(catalog)
        for idx in cov:
            total += self._ex_text_len(self.examples[idx], with_reasoning=False)
        for idx in sim:
            total += self._ex_text_len(self.examples[idx], with_reasoning=True)
        return total

    def get_state(self) -> str:
        return json.dumps({
            "examples": self.examples,
            "pending_errors": self._pending_errors,
            "total_seen": self._total_seen,
        }, indent=2)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._pending_errors = data.get("pending_errors", [])
        self._total_seen = data.get("total_seen", 0)
        self._rebuild_index()
