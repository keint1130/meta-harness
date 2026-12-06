"""kNN + CoT hybrid: combines kNN label-boosted retrieval with forced reasoning generation.

Merges two independently 48%-tier mechanisms:
- kNN label voting narrows the 134-label search space via a label prior prompt section
- Forced reasoning generation enriches similarity-phase examples with CoT chains
"""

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

{label_prior}

{examples_section}

**Problem:**
{input}

**Instructions:**
- Use the examples above as reference for how to answer
- Pay attention to the reasoning shown in examples — it demonstrates how to analyze cases
- Consider the suggested charges but verify against case facts
- Your answer must use the exact label names shown in the examples
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

REASONING_PROMPT = """For each case below, explain in one sentence why it was classified with the given charge.
Focus on the key distinguishing facts (actions, victims, amounts, methods).

{cases}

Respond in JSON: {{"reasonings": ["reasoning for case 1", "reasoning for case 2", ...]}}"""

MAX_CHARS = 30000
CATALOG_PREFIX = "Known labels:\n"
COVERAGE_BUDGET_RATIO = 0.6
KNN_K = 10
KNN_TOP_LABELS = 5
BOOST_TOP = 2.0
BOOST_MID = 1.5
REASONING_BATCH_SIZE = 10
REASONING_TRIGGER_INTERVAL = 10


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


class KnnCotHybrid(MemorySystem):
    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self._label_to_indices: dict[str, list[int]] = defaultdict(list)
        self._all_labels: set[str] = set()
        self._bigram_cache: list[set] = []
        self._total_seen: int = 0
        self._unreasoned_indices: list[int] = []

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

    def _knn_label_votes(self, query_bigrams: set) -> list[tuple[str, float]]:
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
        if not ranked_labels:
            return ""
        top = ranked_labels[:KNN_TOP_LABELS]
        parts = [f"{label} ({vote:.3f})" for label, vote in top]
        return "Suggested charges (by similarity to known cases): " + ", ".join(parts)

    def _boosted_select(self, query_text: str, seed: int, budget: int,
                        boosted_labels: set[str], mid_labels: set[str]) -> tuple[list[int], list[int]]:
        """Two-phase selection with kNN boosting. Returns (coverage_indices, similarity_indices)."""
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
            raw_sim = _bigram_similarity(query_bigrams, self._bigram_cache[i])
            ex_labels = _parse_labels(self.examples[i]["target"])
            boost = 1.0
            if ex_labels & boosted_labels:
                boost = BOOST_TOP
            elif ex_labels & mid_labels:
                boost = BOOST_MID
            remaining.append((i, raw_sim * boost))

        remaining.sort(key=lambda x: -x[1])

        similarity_order = []
        for idx, _score in remaining:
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
        query_bigrams = _char_bigrams(input_text)
        ranked_labels = self._knn_label_votes(query_bigrams)
        label_prior = self._build_label_prior(ranked_labels)

        boosted_labels = {l for l, _ in ranked_labels[:3]}
        mid_labels = {l for l, _ in ranked_labels[3:KNN_TOP_LABELS]}

        example_budget = MAX_CHARS - len(catalog) - len(label_prior) - 200
        coverage_indices, sim_indices = self._boosted_select(
            input_text, seed, example_budget, boosted_labels, mid_labels
        )

        parts = []
        for idx in coverage_indices:
            parts.append(self._format_example(self.examples[idx], with_reasoning=False))
        for idx in sim_indices:
            parts.append(self._format_example(self.examples[idx], with_reasoning=True))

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
            "num_with_reasoning": sum(1 for ex in self.examples if ex.get("reasoning")),
        }

    def _parse_reasonings(self, response: str) -> list[str]:
        try:
            data = json.loads(response)
            if isinstance(data, dict) and "reasonings" in data:
                return [str(r) for r in data["reasonings"] if r]
        except (json.JSONDecodeError, TypeError):
            pass

        for match in re.finditer(r"```(?:json)?\s*([\s\S]*?)\s*```", response):
            try:
                data = json.loads(match.group(1))
                if isinstance(data, dict) and "reasonings" in data:
                    return [str(r) for r in data["reasonings"] if r]
            except (json.JSONDecodeError, TypeError):
                pass

        field = extract_json_field(response, "reasonings")
        if field:
            try:
                parsed = json.loads(field)
                if isinstance(parsed, list):
                    return [str(r) for r in parsed if r]
            except (json.JSONDecodeError, TypeError):
                pass

        return []

    def _generate_reasoning_batch(self, indices: list[int]):
        case_parts = []
        valid_indices = []
        for i, idx in enumerate(indices):
            if idx >= len(self.examples):
                continue
            ex = self.examples[idx]
            case_text = ex.get("raw_question", ex["input"])[:300]
            charge = ex["target"]
            case_parts.append(f"Case {i+1}:\nFacts: {case_text}\nCharge: {charge}")
            valid_indices.append(idx)

        if not case_parts:
            return

        prompt = REASONING_PROMPT.format(cases="\n\n".join(case_parts))
        response = self.call_llm(prompt)
        reasonings = self._parse_reasonings(response)

        for idx, reasoning in zip(valid_indices, reasonings):
            if reasoning and len(reasoning) > 10 and idx < len(self.examples):
                self.examples[idx]["reasoning"] = reasoning

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            idx = len(self.examples)
            self.examples.append(ex)
            self._unreasoned_indices.append(idx)
            self._total_seen += 1

        self._rebuild_index()

        if (
            self._unreasoned_indices
            and self._total_seen >= REASONING_TRIGGER_INTERVAL
            and self._total_seen % REASONING_TRIGGER_INTERVAL == 0
        ):
            batch = self._unreasoned_indices[:REASONING_BATCH_SIZE]
            self._unreasoned_indices = self._unreasoned_indices[REASONING_BATCH_SIZE:]
            self._generate_reasoning_batch(batch)

    def get_context_length(self) -> int:
        catalog = self._build_label_catalog()
        dummy_query = self.examples[0].get("raw_question", self.examples[0]["input"]) if self.examples else ""
        query_bigrams = _char_bigrams(dummy_query)
        ranked_labels = self._knn_label_votes(query_bigrams)
        label_prior = self._build_label_prior(ranked_labels)
        boosted = {l for l, _ in ranked_labels[:3]}
        mid = {l for l, _ in ranked_labels[3:KNN_TOP_LABELS]}
        cov, sim = self._boosted_select(dummy_query, 42,
                                         MAX_CHARS - len(catalog) - len(label_prior) - 200,
                                         boosted, mid)
        total = len(catalog) + len(label_prior)
        for idx in cov:
            total += self._ex_text_len(self.examples[idx], with_reasoning=False)
        for idx in sim:
            total += self._ex_text_len(self.examples[idx], with_reasoning=True)
        return total

    def get_state(self) -> str:
        return json.dumps({
            "examples": self.examples,
            "total_seen": self._total_seen,
            "unreasoned_indices": self._unreasoned_indices,
        }, indent=2)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._total_seen = data.get("total_seen", 0)
        self._unreasoned_indices = data.get("unreasoned_indices", [])
        self._rebuild_index()
