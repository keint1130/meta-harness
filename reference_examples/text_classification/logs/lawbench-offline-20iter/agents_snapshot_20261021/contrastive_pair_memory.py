"""Contrastive pair retrieval: show similar-text/different-label pairs to teach label discrimination."""

import hashlib
import json
import random
from collections import defaultdict
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.
Pay special attention to the contrastive pairs — they show how similar cases lead to different charges.

{label_catalog}

{examples_section}

**Problem:**
{input}

**Instructions:**
- Use the examples above as reference for how to answer
- The contrastive pairs highlight key distinctions between similar charges
- Your answer must use the exact label names shown in the examples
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


class ContrastivePairMemory(MemorySystem):
    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self._label_to_indices: dict[str, list[int]] = defaultdict(list)
        self._all_labels: set[str] = set()
        self._bigram_cache: list[set] = []
        self._contrastive_partners: dict[int, int] = {}
        self._contrastive_dirty: bool = True

    def _ensure_contrastive_pairs(self):
        if self._contrastive_dirty:
            self._build_contrastive_pairs()
            self._contrastive_dirty = False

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

    def _build_contrastive_pairs(self):
        """For each example, find the most similar example with a completely different label set."""
        self._contrastive_partners = {}
        for i in range(len(self.examples)):
            labels_i = _parse_labels(self.examples[i]["target"])
            best_idx = None
            best_sim = -1.0
            for j in range(len(self.examples)):
                if j == i:
                    continue
                labels_j = _parse_labels(self.examples[j]["target"])
                if labels_i & labels_j:
                    continue
                sim = _bigram_similarity(self._bigram_cache[i], self._bigram_cache[j])
                if sim > best_sim:
                    best_sim = sim
                    best_idx = j
            if best_idx is not None:
                self._contrastive_partners[i] = best_idx

    def _build_label_catalog(self) -> str:
        if not self._all_labels:
            return ""
        labels_str = ", ".join(sorted(self._all_labels))
        return CATALOG_PREFIX + labels_str

    @staticmethod
    def _ex_text_len(ex: dict) -> int:
        q = ex.get("raw_question", ex["input"])
        return len(f"Q: {q}\nA: {ex['target']}") + 2

    def _pair_text_len(self, anchor_idx: int, partner_idx: int) -> int:
        a = self.examples[anchor_idx]
        p = self.examples[partner_idx]
        qa = a.get("raw_question", a["input"])
        qp = p.get("raw_question", p["input"])
        return len(f"[Similar case A]\nQ: {qa}\nA: {a['target']}\n"
                    f"[Similar case B — different charge]\nQ: {qp}\nA: {p['target']}") + 4

    def _three_phase_select(self, query_text: str, seed: int, budget: int):
        """Three-phase selection: coverage, contrastive pairs, remaining similarity."""
        if not self.examples:
            return [], [], []

        rng = random.Random(seed)
        coverage_budget = int(budget * COVERAGE_BUDGET_RATIO)
        contrastive_budget = int(budget * CONTRASTIVE_BUDGET_RATIO)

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
            total_chars += self._ex_text_len(self.examples[best_idx])
            uncovered -= _parse_labels(self.examples[best_idx]["target"])

        query_bigrams = _char_bigrams(query_text)
        remaining_sims = []
        for i in range(len(self.examples)):
            if i in selected_idx:
                continue
            sim = _bigram_similarity(query_bigrams, self._bigram_cache[i])
            remaining_sims.append((i, sim))
        remaining_sims.sort(key=lambda x: -x[1])

        contrastive_pairs = []
        contrastive_chars = 0
        used_partners = set()
        for idx, _sim in remaining_sims:
            partner = self._contrastive_partners.get(idx)
            if partner is None or partner in selected_idx or partner in used_partners:
                continue
            pair_len = self._pair_text_len(idx, partner)
            if contrastive_chars + pair_len > contrastive_budget:
                continue
            contrastive_pairs.append((idx, partner))
            selected_idx.add(idx)
            selected_idx.add(partner)
            used_partners.add(partner)
            contrastive_chars += pair_len
            total_chars += pair_len

        remaining_individual = []
        for i in range(len(self.examples)):
            if i in selected_idx:
                continue
            sim = _bigram_similarity(query_bigrams, self._bigram_cache[i])
            remaining_individual.append((i, sim))
        remaining_individual.sort(key=lambda x: -x[1])

        individual_order = []
        for idx, _sim in remaining_individual:
            elen = self._ex_text_len(self.examples[idx])
            if total_chars + elen > budget:
                continue
            selected_idx.add(idx)
            individual_order.append(idx)
            total_chars += elen

        return coverage_order, contrastive_pairs, individual_order

    def _format_examples_section(self, input_text: str, seed: int):
        self._ensure_contrastive_pairs()
        catalog = self._build_label_catalog()
        example_budget = MAX_CHARS - len(catalog) - 200

        coverage_order, contrastive_pairs, individual_order = self._three_phase_select(
            input_text, seed, example_budget)

        parts = []
        for idx in coverage_order:
            ex = self.examples[idx]
            q = ex.get("raw_question", ex["input"])
            parts.append(f"Q: {q}\nA: {ex['target']}")

        for anchor_idx, partner_idx in contrastive_pairs:
            a = self.examples[anchor_idx]
            p = self.examples[partner_idx]
            qa = a.get("raw_question", a["input"])
            qp = p.get("raw_question", p["input"])
            parts.append(
                f"[Similar case A]\nQ: {qa}\nA: {a['target']}\n"
                f"[Similar case B — different charge]\nQ: {qp}\nA: {p['target']}"
            )

        for idx in individual_order:
            ex = self.examples[idx]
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
            "num_pairs": len(self._contrastive_partners),
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
        self._rebuild_index()
        self._contrastive_dirty = True

    def get_context_length(self) -> int:
        self._ensure_contrastive_pairs()
        catalog = self._build_label_catalog()
        dummy_query = self.examples[0].get("raw_question", self.examples[0]["input"]) if self.examples else ""
        cov, pairs, indiv = self._three_phase_select(
            dummy_query, 42, MAX_CHARS - len(catalog) - 200)
        total = len(catalog)
        for idx in cov:
            total += self._ex_text_len(self.examples[idx])
        for a, p in pairs:
            total += self._pair_text_len(a, p)
        for idx in indiv:
            total += self._ex_text_len(self.examples[idx])
        return total

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, indent=2)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._rebuild_index()
        self._contrastive_dirty = True
