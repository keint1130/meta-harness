"""Confusion-aware prompt: tracks prediction errors and adds explicit disambiguation warnings."""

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

{confusion_section}

{examples_section}

**Problem:**
{input}

**Instructions:**
- Use the examples above as reference for how to answer
- Pay close attention to the confusion warnings above — they highlight common mistakes
- Your answer must use the exact label names shown in the examples
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

MAX_CHARS = 30000
CATALOG_PREFIX = "Known labels:\n"
COVERAGE_BUDGET_RATIO = 0.6
TOP_CONFUSIONS = 8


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


def _extract_reasoning(response_text: str) -> str:
    try:
        data = json.loads(response_text)
        if isinstance(data, dict):
            return data.get("reasoning", "")
    except (json.JSONDecodeError, TypeError):
        pass
    for match in re.finditer(r"```(?:json)?\s*([\s\S]*?)\s*```", response_text):
        try:
            data = json.loads(match.group(1))
            if isinstance(data, dict):
                return data.get("reasoning", "")
        except json.JSONDecodeError:
            pass
    match = re.search(r'"reasoning"\s*:\s*"((?:[^"\\]|\\.)*)"', response_text)
    return match.group(1) if match else ""


class ConfusionAwarePrompt(MemorySystem):
    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self._label_to_indices: dict[str, list[int]] = defaultdict(list)
        self._all_labels: set[str] = set()
        self._bigram_cache: list[set] = []
        self._confusion_counts: dict[tuple[str, str], int] = defaultdict(int)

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

    def _build_confusion_section(self) -> str:
        if not self._confusion_counts:
            return ""
        sorted_confusions = sorted(
            self._confusion_counts.items(), key=lambda x: -x[1]
        )[:TOP_CONFUSIONS]
        if not sorted_confusions:
            return ""
        lines = ["**Common classification errors to avoid:**"]
        for (predicted, correct), count in sorted_confusions:
            lines.append(
                f"- Do NOT predict \"{predicted}\" when the correct answer is \"{correct}\" ({count} past errors)"
            )
        return "\n".join(lines)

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
        confusion = self._build_confusion_section()
        example_budget = MAX_CHARS - len(catalog) - len(confusion) - 200

        coverage_indices, sim_indices = self._hybrid_select(input_text, seed, example_budget)

        parts = []
        for idx in coverage_indices:
            parts.append(self._format_example(self.examples[idx], with_reasoning=False))

        for idx in sim_indices:
            parts.append(self._format_example(self.examples[idx], with_reasoning=True))

        return catalog, confusion, "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        seed = _seed_for_input(input)
        label_catalog, confusion_section, examples_section = self._format_examples_section(input, seed)
        prompt = PROMPT_TEMPLATE.format(
            label_catalog=label_catalog,
            confusion_section=confusion_section,
            examples_section=examples_section,
            input=input,
        )

        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")

        return answer, {
            "full_response": response,
            "num_examples": len(self.examples),
            "num_confusions_tracked": len(self._confusion_counts),
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]

            if r.get("was_correct", False):
                metadata = r.get("metadata", {})
                full_response = metadata.get("full_response", "")
                reasoning = _extract_reasoning(full_response)
                if reasoning and len(reasoning) > 10:
                    ex["reasoning"] = reasoning
            else:
                pred_labels = _parse_labels(r.get("prediction", ""))
                true_labels = _parse_labels(r.get("ground_truth", ""))
                for pl in pred_labels:
                    if pl not in true_labels:
                        for tl in true_labels:
                            self._confusion_counts[(pl, tl)] += 1

            self.examples.append(ex)
        self._rebuild_index()

    def get_context_length(self) -> int:
        catalog = self._build_label_catalog()
        confusion = self._build_confusion_section()
        dummy_query = self.examples[0].get("raw_question", self.examples[0]["input"]) if self.examples else ""
        cov, sim = self._hybrid_select(dummy_query, 42, MAX_CHARS - len(catalog) - len(confusion) - 200)
        total = len(catalog) + len(confusion)
        for idx in cov:
            total += self._ex_text_len(self.examples[idx], with_reasoning=False)
        for idx in sim:
            total += self._ex_text_len(self.examples[idx], with_reasoning=True)
        return total

    def get_state(self) -> str:
        confusion_list = [
            {"predicted": k[0], "correct": k[1], "count": v}
            for k, v in self._confusion_counts.items()
        ]
        return json.dumps({
            "examples": self.examples,
            "confusions": confusion_list,
        }, indent=2)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._confusion_counts = defaultdict(int)
        for c in data.get("confusions", []):
            self._confusion_counts[(c["predicted"], c["correct"])] = c["count"]
        self._rebuild_index()
