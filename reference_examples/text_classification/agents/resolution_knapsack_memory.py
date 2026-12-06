"""Allocate evidence resolutions jointly with a multiple-choice knapsack."""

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
UNIT = 32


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


def _allocate(options: list[list[tuple[str, int, float]]],
              budget: int) -> tuple[list[tuple[int, int]], float]:
    """Choose at most one resolution per component, including the option to skip.

    Costs round up and capacity rounds down, so discretization cannot overflow
    the character budget. The dynamic program optimizes the joint allocation
    rather than spending the remaining budget greedily on a source at a time.
    """
    capacity = max(0, budget // UNIT)
    dp = [float('-inf')] * (capacity + 1)
    dp[0] = 0.0
    history = []
    for choices in options:
        new = dp[:]
        parents = list(range(capacity + 1))
        picked = [-1] * (capacity + 1)
        for old, value in enumerate(dp):
            if value == float('-inf'):
                continue
            for choice, (_, cost, utility) in enumerate(choices):
                weight = math.ceil(cost / UNIT)
                dest = old + weight
                if dest <= capacity and value + utility > new[dest] + 1e-12:
                    new[dest] = value + utility
                    parents[dest] = old
                    picked[dest] = choice
        dp = new
        history.append((parents, picked))
    at = max(range(capacity + 1), key=lambda i: (dp[i], -i))
    utility = dp[at]
    selected = []
    for stage in range(len(options) - 1, -1, -1):
        parents, picked = history[stage]
        choice = picked[at]
        if choice >= 0:
            selected.append((stage, choice))
        at = parents[at]
    return list(reversed(selected)), utility


class ResolutionKnapsackMemory(MemorySystem):
    """Trade component breadth against qualifying source context under one cap."""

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

    def _options(self, cards: list[dict[str, Any]], index: SparseIndex,
                 ranked: list[int], vector: dict[str, float]
                 ) -> list[list[tuple[str, int, float]]]:
        result = []
        for rank, i in enumerate(ranked):
            card = cards[i]
            text = example_text(self.examples[card['source']])
            quote = card['input']
            start = text.find(quote)
            # All resolutions are contiguous verbatim intervals of one source.
            windows = list(dict.fromkeys([
                quote, text[max(0, start - 260):min(len(text), start + len(quote) + 260)], text,
            ]))
            full_terms = feature_counts(text)
            weights = {term: vector[term] * index.idf[term]
                       for term in vector if term in full_terms}
            total = sum(weights.values())
            choices = []
            for window in windows:
                terms = feature_counts(window)
                coverage = sum(weight for term, weight in weights.items() if term in terms) / total if total else 0.0
                utility = (1 + coverage + len(window) / max(1, len(text))) / (rank + 1)
                rendered = (
                    f"Component: {json.dumps(card['target'], ensure_ascii=False)}\n"
                    f"Source {card['source']} COMPLETE correct answer: "
                    f"{json.dumps(card['source_bundle'], ensure_ascii=False)}\n"
                    f"Verbatim source quotation: {window}"
                )
                choices.append((rendered, len(rendered) + 2, utility))
            result.append(choices)
        return result

    def _context(self, input: str) -> tuple[str, list[str], list[int], list[dict[str, Any]]]:
        cards, index = self._ensure_cards()
        if not cards:
            return "", [], [], []
        vector = index.vector(feature_counts(query_text(input, self.examples)))
        scores = [dot(vector, factor) for factor in self._factor_vectors]
        ranked = sorted(range(len(cards)), key=lambda i: (-scores[i], i))
        atom_scores = {card["target"]: scores[i] for i, card in enumerate(cards)}
        bundle_order = sorted(self._bundles,
                              key=lambda target: -sum(atom_scores[part] for part in self._bundles[target])
                              / len(self._bundles[target]))
        catalogue, labels = pack_items([
            (target, json.dumps(target, ensure_ascii=False)) for target in bundle_order
        ], 8000)
        header = "Observed COMPLETE answer bundles (not an exhaustive answer space):\n"
        divider = "\n\nComponent evidence at jointly allocated quotation resolutions:\n"
        options = self._options(cards, index, ranked, vector)
        allocation, _ = _allocate(options, MAX_CHARS - len(header) - len(divider) - len(catalogue))
        evidence = '\n\n'.join(options[stage][choice][0] for stage, choice in allocation)
        selected = [ranked[stage] for stage, _ in allocation]
        resolutions = [{'card': ranked[stage], 'source': cards[ranked[stage]]['source'],
                        'resolution': choice, 'utility': options[stage][choice][2],
                        'rendered_chars': len(options[stage][choice][0])}
                       for stage, choice in allocation]
        return header + catalogue + divider + evidence, labels, selected, resolutions

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        context, labels, selected, resolutions = self._context(input)
        prompt = (
            "Solve the current problem. A joint budget allocator chooses a short "
            "quotation, a surrounding interval, or a whole source for each included "
            "component. Longer quotations preserve more context; their length is "
            "not confidence or proof. Omitted cards remain possible answers. "
            "The memory separates reusable answer "
            "components from complete observed answers using recurrent list syntax "
            "learned from training targets. Internal punctuation is preserved. "
            "Determine which components are independently required by the current "
            "facts, then assemble the complete answer in the requested format. A "
            "component quoted from a combined answer is weakly associated with the "
            "whole source, not separately proven by that quotation. Co-occurrence "
            "does not require including another component; avoid omissions and "
            "unsupported additions. New combinations are allowed. A card "
            "contains a partial quotation, not a complete rule. Use the problem's "
            "facts and instructions to decide applicability. Preserve observed answer "
            "spellings when appropriate; do not choose a label just because it is "
            "listed or frequent. Unseen answers are allowed.\n\n"
            f"Memory:\n{context}\n\nProblem:\n{input}\n\n"
            "Honor the problem's answer format inside final_answer. Return JSON: "
            '{"reasoning": "brief explanation", "final_answer": "answer"}'
        )
        response = self.call_llm(prompt)
        self._prompt_local.context_chars = len(context)
        return extract_json_field(response, "final_answer"), {
            "full_response": response,
            "num_catalogue_labels": len(labels),
            "num_evidence_cards": len(selected),
            "card_indices": selected,
            "inferred_list_separator": self._separator,
            "num_answer_components": len(self._factor_vectors),
            "evidence_resolutions": resolutions,
            "allocation_utility": sum(row['utility'] for row in resolutions),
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
