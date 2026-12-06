"""Label-graph retrieval: query-anchored selection expanded via label co-occurrence graph."""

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
- If multiple labels apply, separate them with semicolons
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

MAX_CHARS = 30000
CATALOG_PREFIX = "Known labels:\n"
ANCHOR_BUDGET_RATIO = 0.35
GRAPH_BUDGET_RATIO = 0.25
COVERAGE_BUDGET_RATIO = 0.4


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


class LabelGraphRetrieval(MemorySystem):
    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self._label_to_indices: dict[str, list[int]] = defaultdict(list)
        self._all_labels: set[str] = set()
        self._bigram_cache: list[set] = []
        self._cooccurrence: Counter = Counter()

    def _rebuild_index(self):
        self._label_to_indices = defaultdict(list)
        self._all_labels = set()
        self._bigram_cache = []
        self._cooccurrence = Counter()
        for i, ex in enumerate(self.examples):
            labels = _parse_labels(ex["target"])
            self._all_labels.update(labels)
            for label in labels:
                self._label_to_indices[label].append(i)
            text = ex.get("raw_question", ex["input"])
            self._bigram_cache.append(_char_bigrams(text))
            label_list = sorted(labels)
            for a_idx in range(len(label_list)):
                for b_idx in range(a_idx + 1, len(label_list)):
                    pair = (label_list[a_idx], label_list[b_idx])
                    self._cooccurrence[pair] += 1

    def _get_neighbor_labels(self, seed_labels: set[str], top_k: int = 10) -> list[str]:
        """Find labels that co-occur with the seed labels in multi-label examples."""
        neighbor_scores: Counter = Counter()
        for (a, b), count in self._cooccurrence.items():
            if a in seed_labels and b not in seed_labels:
                neighbor_scores[b] += count
            elif b in seed_labels and a not in seed_labels:
                neighbor_scores[a] += count
        return [label for label, _ in neighbor_scores.most_common(top_k)]

    def _build_label_catalog(self) -> str:
        if not self._all_labels:
            return ""
        labels_str = ", ".join(sorted(self._all_labels))
        return CATALOG_PREFIX + labels_str

    @staticmethod
    def _ex_text_len(ex: dict) -> int:
        q = ex.get("raw_question", ex["input"])
        return len(f"Q: {q}\nA: {ex['target']}") + 2

    def _graph_select(self, query_text: str, seed: int, budget: int) -> list[dict[str, str]]:
        if not self.examples:
            return []

        rng = random.Random(seed)
        query_bigrams = _char_bigrams(query_text)
        anchor_budget = int(budget * ANCHOR_BUDGET_RATIO)
        graph_budget = int(budget * GRAPH_BUDGET_RATIO)

        selected_idx = set()
        selected_order = []
        total_chars = 0

        # Phase 1: Anchor — select most query-similar examples
        scored = []
        for i in range(len(self.examples)):
            sim = _bigram_similarity(query_bigrams, self._bigram_cache[i])
            scored.append((i, sim))
        scored.sort(key=lambda x: -x[1])

        anchor_labels = set()
        for idx, _sim in scored:
            elen = self._ex_text_len(self.examples[idx])
            if total_chars + elen > anchor_budget:
                continue
            selected_idx.add(idx)
            selected_order.append(idx)
            total_chars += elen
            anchor_labels.update(_parse_labels(self.examples[idx]["target"]))

        # Phase 2: Graph expansion — find co-occurring labels and add their examples
        neighbor_labels = self._get_neighbor_labels(anchor_labels)
        neighbor_candidates = []
        for label in neighbor_labels:
            for idx in self._label_to_indices.get(label, []):
                if idx in selected_idx:
                    continue
                sim = _bigram_similarity(query_bigrams, self._bigram_cache[idx])
                neighbor_candidates.append((idx, sim))

        neighbor_candidates.sort(key=lambda x: -x[1])
        seen_neighbor_labels = set()
        graph_chars = 0
        for idx, _sim in neighbor_candidates:
            ex_labels = _parse_labels(self.examples[idx]["target"])
            new_neighbor = ex_labels - anchor_labels - seen_neighbor_labels
            if not new_neighbor:
                continue
            elen = self._ex_text_len(self.examples[idx])
            if graph_chars + elen > graph_budget or total_chars + elen > budget:
                continue
            selected_idx.add(idx)
            selected_order.append(idx)
            total_chars += elen
            graph_chars += elen
            seen_neighbor_labels.update(ex_labels)

        # Phase 3: Coverage backfill — cover remaining labels
        covered = set()
        for idx in selected_idx:
            covered.update(_parse_labels(self.examples[idx]["target"]))
        uncovered = self._all_labels - covered
        indices = list(range(len(self.examples)))

        while uncovered:
            best_idx = None
            best_coverage = 0
            best_sim = -1.0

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

                ex_sim = _bigram_similarity(query_bigrams, self._bigram_cache[idx])
                if new_cov > best_coverage or (
                    new_cov == best_coverage and ex_sim > best_sim
                ):
                    best_idx = idx
                    best_coverage = new_cov
                    best_sim = ex_sim

            if best_idx is None or best_coverage == 0:
                break

            selected_idx.add(best_idx)
            selected_order.append(best_idx)
            total_chars += self._ex_text_len(self.examples[best_idx])
            uncovered -= _parse_labels(self.examples[best_idx]["target"])

        # Phase 4: Fill any remaining budget with similarity-ranked leftovers
        for idx, _sim in scored:
            if idx in selected_idx:
                continue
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

        selected = self._graph_select(input_text, seed, example_budget)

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
        selected = self._graph_select(dummy_query, 42, MAX_CHARS - len(catalog) - 100)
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
