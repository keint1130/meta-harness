"""MMR retrieval: greedy coverage + Maximal Marginal Relevance backfill for diversity."""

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
- Your answer must use the exact label names shown in the examples
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

MAX_CHARS = 30000
CATALOG_PREFIX = "Known labels:\n"
COVERAGE_BUDGET_RATIO = 0.6
MMR_LAMBDA = 0.7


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


class MmrRetrieval(MemorySystem):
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

    def _mmr_select(self, query_text: str, seed: int, budget: int) -> list[dict[str, str]]:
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
        remaining = {}
        for i in range(len(self.examples)):
            if i not in selected_idx:
                rel = _bigram_similarity(query_bigrams, self._bigram_cache[i])
                max_red = 0.0
                for s in selected_order:
                    sim = _bigram_similarity(self._bigram_cache[i], self._bigram_cache[s])
                    if sim > max_red:
                        max_red = sim
                remaining[i] = (rel, max_red)

        while remaining:
            best_idx = None
            best_score = float("-inf")
            found_any_fitting = False

            for idx, (rel, max_red) in remaining.items():
                elen = self._ex_text_len(self.examples[idx])
                if total_chars + elen > budget:
                    continue
                found_any_fitting = True
                score = MMR_LAMBDA * rel - (1 - MMR_LAMBDA) * max_red
                if score > best_score:
                    best_score = score
                    best_idx = idx

            if best_idx is None or not found_any_fitting:
                break

            selected_idx.add(best_idx)
            selected_order.append(best_idx)
            total_chars += self._ex_text_len(self.examples[best_idx])
            del remaining[best_idx]

            new_bg = self._bigram_cache[best_idx]
            for idx in remaining:
                sim = _bigram_similarity(self._bigram_cache[idx], new_bg)
                rel, max_red = remaining[idx]
                if sim > max_red:
                    remaining[idx] = (rel, sim)

        return [self.examples[i] for i in selected_order]

    def _format_examples_section(self, input_text: str, seed: int):
        catalog = self._build_label_catalog()
        example_budget = MAX_CHARS - len(catalog) - 100

        selected = self._mmr_select(input_text, seed, example_budget)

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
        selected = self._mmr_select(dummy_query, 42, MAX_CHARS - len(catalog) - 100)
        total = len(catalog)
        for ex in selected:
            q = ex.get("raw_question", ex["input"])
            total += len(f"Q: {q}\nA: {ex['target']}") + 2
        return total

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, indent=2)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._rebuild_index()
