"""Confusion-contrastive retrieval: track prediction errors to select disambiguating examples."""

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
- Pay attention to subtle differences between similar-sounding labels
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

MAX_CHARS = 30000
CATALOG_PREFIX = "Known labels:\n"
COVERAGE_BUDGET_RATIO = 0.5
CONTRASTIVE_BUDGET_RATIO = 0.3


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


class ConfusionContrastive(MemorySystem):
    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self._label_to_indices: dict[str, list[int]] = defaultdict(list)
        self._all_labels: set[str] = set()
        self._bigram_cache: list[set] = []
        self._confusion: Counter = Counter()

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

    def _get_contrastive_labels(self) -> dict[str, list[str]]:
        """For each label, find labels it's most commonly confused with."""
        label_confusions: dict[str, Counter] = defaultdict(Counter)
        for (pred, actual), count in self._confusion.items():
            label_confusions[actual][pred] += count
            label_confusions[pred][actual] += count

        result = {}
        for label, confusions in label_confusions.items():
            result[label] = [l for l, _ in confusions.most_common(3)]
        return result

    def _contrastive_select(self, query_text: str, seed: int, budget: int) -> list[dict[str, str]]:
        if not self.examples:
            return []

        rng = random.Random(seed)
        coverage_budget = int(budget * COVERAGE_BUDGET_RATIO)
        contrastive_budget = int(budget * CONTRASTIVE_BUDGET_RATIO)

        uncovered = set(self._all_labels)
        selected_idx = set()
        selected_order = []
        total_chars = 0
        indices = list(range(len(self.examples)))

        # Phase 1: Greedy coverage (50% budget)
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

        # Phase 2: Contrastive pairs for confused labels (30% budget)
        contrastive_labels = self._get_contrastive_labels()
        covered_labels = set()
        for idx in selected_order:
            covered_labels.update(_parse_labels(self.examples[idx]["target"]))

        contrastive_targets = set()
        for label in covered_labels:
            for confused_label in contrastive_labels.get(label, []):
                contrastive_targets.add(confused_label)

        contrastive_candidates = []
        for idx in range(len(self.examples)):
            if idx in selected_idx:
                continue
            ex_labels = _parse_labels(self.examples[idx]["target"])
            overlap = len(ex_labels & contrastive_targets)
            if overlap > 0:
                contrastive_candidates.append((idx, overlap))

        contrastive_candidates.sort(key=lambda x: -x[1])
        contrastive_chars = 0
        for idx, _ in contrastive_candidates:
            elen = self._ex_text_len(self.examples[idx])
            if contrastive_chars + elen > contrastive_budget:
                continue
            if total_chars + elen > budget:
                continue
            selected_idx.add(idx)
            selected_order.append(idx)
            total_chars += elen
            contrastive_chars += elen

        # Phase 3: Fill remaining with similarity-based backfill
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

    def _format_examples_section(self, input_text: str, seed: int):
        catalog = self._build_label_catalog()
        example_budget = MAX_CHARS - len(catalog) - 100

        selected = self._contrastive_select(input_text, seed, example_budget)

        parts = []
        for ex in selected:
            q = ex.get("raw_question", ex["input"])
            parts.append(f"Q: {q}\nA: {ex['target']}")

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
            "num_confusions": len(self._confusion),
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)

            if not r.get("was_correct", True) and r.get("prediction"):
                pred_labels = _parse_labels(r["prediction"])
                actual_labels = _parse_labels(r["ground_truth"])
                if pred_labels != actual_labels:
                    for pl in pred_labels:
                        for al in actual_labels:
                            if pl != al and pl in self._all_labels:
                                self._confusion[(pl, al)] += 1

        self._rebuild_index()

    def get_context_length(self) -> int:
        catalog = self._build_label_catalog()
        dummy_query = self.examples[0].get("raw_question", self.examples[0]["input"]) if self.examples else ""
        selected = self._contrastive_select(dummy_query, 42, MAX_CHARS - len(catalog) - 100)
        total = len(catalog)
        for ex in selected:
            q = ex.get("raw_question", ex["input"])
            total += len(f"Q: {q}\nA: {ex['target']}") + 2
        return total

    def get_state(self) -> str:
        return json.dumps({
            "examples": self.examples,
            "confusion": {f"{k[0]}|||{k[1]}": v for k, v in self._confusion.items()},
        }, indent=2)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        raw_confusion = data.get("confusion", {})
        self._confusion = Counter()
        for key, count in raw_confusion.items():
            parts = key.split("|||")
            if len(parts) == 2:
                self._confusion[(parts[0], parts[1])] = count
        self._rebuild_index()
