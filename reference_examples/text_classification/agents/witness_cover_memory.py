"""Allocate a prompt budget to coherent sources covering relevant answer atoms."""

import json
import math
import re
import threading
from collections import Counter, defaultdict
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field
from ..memory_features import (
    SparseIndex, add_examples, dot, example_text, feature_counts, pack_items, query_text,
)

MAX_CHARS = 30000


def _fragments(text: str) -> list[str]:
    pieces = re.split(r"(?<=[.!?。！？;；\n])", text)
    return [
        piece[start:start + 260]
        for piece in pieces
        for start in range(0, len(piece), 260)
        if piece[start:start + 260].strip()
    ]


def _separator(targets: list[str]) -> str | None:
    """Infer list syntax from recurrence across distinct training targets."""
    candidates = [";", "；", "|", "\n"]
    support = {
        sep: sum(sep in target and all(part.strip() for part in target.split(sep))
                 for target in dict.fromkeys(targets))
        for sep in candidates
    }
    best = max(candidates, key=support.get)
    return best if support[best] >= 2 else None


def _parts(target: str, separator: str | None) -> list[str]:
    if separator is None or separator not in target:
        return [target]
    parts = [part.strip() for part in target.split(separator)]
    return list(dict.fromkeys(parts)) if all(parts) else [target]


class WitnessCoverMemory(MemorySystem):
    """Select whole cases by marginal component coverage per source cost."""

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, Any]] = []
        self._cards: list[dict[str, Any]] | None = None
        self._card_index: SparseIndex | None = None
        self._factor_vectors: list[dict[str, float]] = []
        self._bundles: dict[str, list[str]] = {}
        self._separator: str | None = None
        self._index_lock = threading.Lock()

    def _ensure_cards(self) -> tuple[list[dict[str, Any]], SparseIndex]:
        with self._index_lock:
            if self._cards is None:
                index = SparseIndex(self.examples)
                groups: dict[str, list[int]] = defaultdict(list)
                separator = _separator([ex["target"] for ex in self.examples])
                bundles = {ex["target"]: _parts(ex["target"], separator)
                           for ex in self.examples}
                for i, ex in enumerate(self.examples):
                    for component in bundles[ex["target"]]:
                        groups[component].append(i)
                cards = []
                vectors = []
                for target, indices in groups.items():
                    centroid: Counter[str] = Counter()
                    for i in indices:
                        centroid.update(index.vectors[i])
                    norm = math.sqrt(sum(value * value for value in centroid.values())) or 1.0
                    vectors.append({term: value / norm for term, value in centroid.items()})
                    # A verbatim fragment prevents invented rules or relabeling.
                    choices = (
                        (i, fragment)
                        for i in indices
                        for fragment in _fragments(example_text(self.examples[i]))
                    )
                    def salience(choice: tuple[int, str]) -> float:
                        text = choice[1]
                        return sum(
                            index.idf.get(term, 0.0) for term in feature_counts(text)
                        ) / math.sqrt(len(text) + 1)
                    source, fragment = max(choices, key=salience, default=(indices[0], ""))
                    cards.append({
                        "input": fragment,
                        "target": target,
                        "source": source,
                        "support_count": len(indices),
                        "solo_support": sum(len(bundles[self.examples[i]["target"]]) == 1
                                            for i in indices),
                        "source_bundle": self.examples[source]["target"],
                    })
                self._card_index = index
                self._factor_vectors = vectors
                self._bundles = bundles
                self._separator = separator
                self._cards = cards
            assert self._card_index is not None
            return self._cards, self._card_index

    def _source_item(self, source: int) -> str:
        example = self.examples[source]
        return (
            f"Source {source} COMPLETE correct answer: "
            f"{json.dumps(example['target'], ensure_ascii=False)}\n"
            f"Components of that complete answer: "
            f"{json.dumps(self._bundles[example['target']], ensure_ascii=False)}\n"
            f"COMPLETE source problem:\n{example_text(example)}"
        )

    def _select_sources(self, input: str, budget: int) -> list[int]:
        cards, index = self._ensure_cards()
        query = index.vector(feature_counts(query_text(input, self.examples)))
        relevance = [dot(query, vector) for vector in index.vectors]
        weights = {card['target']: dot(query, vector)
                   for card, vector in zip(cards, self._factor_vectors)}
        parts = [set(self._bundles[example['target']]) for example in self.examples]
        costs = [len(self._source_item(i)) for i in range(len(self.examples))]
        remaining = set(range(len(self.examples)))
        selected: list[int] = []
        covered: set[str] = set()
        while remaining:
            feasible = [i for i in remaining if costs[i] + (2 if selected else 0) <= budget]
            if not feasible:
                break
            # A component earns coverage credit once, so repeated examples of a
            # popular bundle cannot consume the entire budget on that basis.
            def gain(i: int) -> float:
                return (relevance[i] + sum(weights[atom] for atom in sorted(parts[i] - covered))) / math.sqrt(costs[i] + 2)
            best = max(feasible, key=lambda i: (gain(i), -i))
            budget -= costs[best] + (2 if selected else 0)
            selected.append(best)
            covered.update(parts[best])
            remaining.remove(best)
        return selected

    def _context(self, input: str) -> tuple[str, list[str], list[int]]:
        cards, index = self._ensure_cards()
        if not cards:
            return "", [], []
        vector = index.vector(feature_counts(query_text(input, self.examples)))
        scores = [dot(vector, factor) for factor in self._factor_vectors]
        atom_scores = {card["target"]: scores[i] for i, card in enumerate(cards)}
        bundle_order = sorted(self._bundles,
                              key=lambda target: -sum(atom_scores[part] for part in self._bundles[target])
                              / len(self._bundles[target]))
        catalogue, labels = pack_items([
            (target, json.dumps(target, ensure_ascii=False)) for target in bundle_order
        ], 8000)
        header = "Observed COMPLETE answer bundles (not an exhaustive answer space):\n"
        divider = "\n\nWhole source cases selected for complementary component coverage:\n"
        selected = self._select_sources(input, MAX_CHARS - len(header) - len(divider) - len(catalogue))
        evidence, selected = pack_items([
            (i, self._source_item(i)) for i in selected
        ], MAX_CHARS - len(header) - len(divider) - len(catalogue))
        return header + catalogue + divider + evidence, labels, selected

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        context, labels, selected = self._context(input)
        prompt = (
            "Solve the current problem using the complete source cases in memory. "
            "Sources were allocated under a character budget to cover different "
            "query-relevant answer components while preserving each case intact. "
            "Compare the full circumstances and complete answer of each useful "
            "case. Decide independently which answer components the current facts "
            "require. A component's presence in a source's answer does not identify "
            "which source fact established it. Avoid copying a whole bundle merely "
            "because one part is relevant. Preserve answer spellings where appropriate; "
            "new answers and new combinations are allowed.\n\n"
            f"Memory:\n{context}\n\nProblem:\n{input}\n\n"
            "Honor the problem's answer format inside final_answer. Return JSON: "
            '{"reasoning": "brief explanation", "final_answer": "answer"}'
        )
        response = self.call_llm(prompt)
        self._prompt_local.context_chars = len(context)
        return extract_json_field(response, "final_answer"), {
            "full_response": response,
            "num_catalogue_labels": len(labels),
            "num_whole_sources": len(selected),
            "source_indices": selected,
            "inferred_list_separator": self._separator,
            "num_answer_components": len(self._factor_vectors),
            "memory_context_chars": len(context),
            "llm_calls": 1,
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        with self._index_lock:
            if add_examples(self.examples, batch_results):
                self._cards = None
                self._card_index = None

    def get_context_length(self) -> int:
        return getattr(self._prompt_local, "context_chars", 0)

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, ensure_ascii=False)

    def set_state(self, state: str) -> None:
        with self._index_lock:
            self.examples = json.loads(state).get("examples", [])
            self._cards = None
            self._card_index = None
