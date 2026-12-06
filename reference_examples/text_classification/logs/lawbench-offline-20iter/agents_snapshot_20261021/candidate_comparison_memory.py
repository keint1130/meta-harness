"""Candidate comparison memory: organize similarity-phase examples by candidate label for explicit comparison.

Key mechanism change from hybrid_retrieval:
Instead of a flat list of similarity-selected examples, this system identifies the top candidate
labels (from the most query-similar examples) and organizes similarity examples by label. The prompt
becomes a structured comparison: "Evidence for Charge A: ..., Evidence for Charge B: ..., which fits?"

This is a single-call approach (unlike two_pass_classify which used 2 LLM calls) with a fundamentally
different prompt architecture — candidate-focused organization instead of retrieval-order listing.
Also uses stripped unigram Jaccard for better retrieval (recall@10: 60% vs 52% bigram).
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

{coverage_section}

{comparison_section}

**Problem:**
{input}

**Instructions:**
- Review the reference examples above for context on all charges
- Pay special attention to the "Candidate Charges" section — compare your case against each candidate
- Your answer must use the exact label names shown in the examples
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

MAX_CHARS = 30000
CATALOG_PREFIX = "Known labels:\n"
COVERAGE_BUDGET_RATIO = 0.5
NUM_CANDIDATE_LABELS = 7
EXAMPLES_PER_CANDIDATE = 2

_BOILERPLATE_RE = re.compile(
    r"(公诉机关|人民检察院|起诉书|被告人|认为|依法|规定|追究|刑事责任"
    r"|提请|惩处|审理|查明|证据|证实|事实清楚|充分|应当|触犯"
    r"|中华人民共和国刑法|犯罪事实|指控|公诉|提起公诉|予以证实"
    r"|向法庭提交|予以惩处|本院)"
)


def _seed_for_input(input_text: str) -> int:
    return int.from_bytes(hashlib.sha256(input_text.encode()).digest()[:8], "big")


def _parse_labels(target: str) -> set[str]:
    target = target.replace("；", ";")
    return {c.strip() for c in target.split(";") if c.strip()}


def _strip_boilerplate(text: str) -> str:
    return _BOILERPLATE_RE.sub("", text)


def _char_unigrams(text: str) -> set[str]:
    return set(_strip_boilerplate(text))


def _unigram_similarity(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


class CandidateComparisonMemory(MemorySystem):
    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self._label_to_indices: dict[str, list[int]] = defaultdict(list)
        self._all_labels: set[str] = set()
        self._unigram_cache: list[set[str]] = []

    def _rebuild_index(self):
        self._label_to_indices = defaultdict(list)
        self._all_labels = set()
        self._unigram_cache = []
        for i, ex in enumerate(self.examples):
            labels = _parse_labels(ex["target"])
            self._all_labels.update(labels)
            for label in labels:
                self._label_to_indices[label].append(i)
            text = ex.get("raw_question", ex["input"])
            self._unigram_cache.append(_char_unigrams(text))

    def _build_label_catalog(self) -> str:
        if not self._all_labels:
            return ""
        labels_str = ", ".join(sorted(self._all_labels))
        return CATALOG_PREFIX + labels_str

    @staticmethod
    def _ex_text_len(ex: dict) -> int:
        q = ex.get("raw_question", ex["input"])
        return len(f"Q: {q}\nA: {ex['target']}") + 2

    def _select_coverage(self, seed: int, budget: int) -> tuple[list[int], int]:
        if not self.examples:
            return [], 0

        rng = random.Random(seed)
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
            coverage_order.append(best_idx)
            total_chars += self._ex_text_len(self.examples[best_idx])
            uncovered -= _parse_labels(self.examples[best_idx]["target"])

        return coverage_order, total_chars

    def _select_candidate_comparison(
        self, query_text: str, coverage_indices: set[int], budget: int
    ) -> list[tuple[str, list[int]]]:
        if not self.examples:
            return []

        query_unigrams = _char_unigrams(query_text)

        all_sims = []
        for i in range(len(self.examples)):
            sim = _unigram_similarity(query_unigrams, self._unigram_cache[i])
            all_sims.append((i, sim))
        all_sims.sort(key=lambda x: -x[1])

        label_best_sim: dict[str, float] = {}
        label_best_examples: dict[str, list[tuple[int, float]]] = defaultdict(list)
        for idx, sim in all_sims:
            for label in _parse_labels(self.examples[idx]["target"]):
                if label not in label_best_sim or sim > label_best_sim[label]:
                    label_best_sim[label] = sim
                label_best_examples[label].append((idx, sim))

        candidate_labels = sorted(
            label_best_sim.keys(), key=lambda l: -label_best_sim[l]
        )[:NUM_CANDIDATE_LABELS]

        result = []
        total_chars = 0
        used_indices = set(coverage_indices)

        for label in candidate_labels:
            candidates = label_best_examples[label]
            candidates.sort(key=lambda x: -x[1])

            label_examples = []
            for idx, _sim in candidates:
                if idx in used_indices:
                    continue
                ex_len = self._ex_text_len(self.examples[idx])
                if total_chars + ex_len > budget:
                    continue
                label_examples.append(idx)
                used_indices.add(idx)
                total_chars += ex_len
                if len(label_examples) >= EXAMPLES_PER_CANDIDATE:
                    break

            if label_examples:
                result.append((label, label_examples))

        return result

    def _format_prompt(self, input_text: str, seed: int) -> str:
        catalog = self._build_label_catalog()
        catalog_len = len(catalog)

        coverage_budget = int((MAX_CHARS - catalog_len - 200) * COVERAGE_BUDGET_RATIO)
        coverage_indices, coverage_chars = self._select_coverage(seed, coverage_budget)

        comparison_budget = MAX_CHARS - catalog_len - coverage_chars - 200
        candidate_groups = self._select_candidate_comparison(
            input_text, set(coverage_indices), comparison_budget
        )

        coverage_parts = []
        for idx in coverage_indices:
            ex = self.examples[idx]
            q = ex.get("raw_question", ex["input"])
            coverage_parts.append(f"Q: {q}\nA: {ex['target']}")
        coverage_section = "**Reference examples:**\n" + "\n\n".join(coverage_parts) if coverage_parts else ""

        comparison_parts = []
        for label, indices in candidate_groups:
            comparison_parts.append(f"**Charge: {label}**")
            for idx in indices:
                ex = self.examples[idx]
                q = ex.get("raw_question", ex["input"])
                comparison_parts.append(f"- Q: {q}\n  A: {ex['target']}")
        comparison_section = (
            "**Candidate charges (compare your case with these):**\n" + "\n\n".join(comparison_parts)
            if comparison_parts
            else ""
        )

        return PROMPT_TEMPLATE.format(
            label_catalog=catalog,
            coverage_section=coverage_section,
            comparison_section=comparison_section,
            input=input_text,
        )

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        prompt = self._format_prompt(input, _seed_for_input(input))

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
        if not self.examples:
            return 0
        dummy_query = self.examples[0].get("raw_question", self.examples[0]["input"])
        prompt = self._format_prompt(dummy_query, 42)
        return len(prompt)

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, indent=2)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._rebuild_index()
