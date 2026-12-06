"""Route component retrieval using source-excluded training rehearsal outcomes."""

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


def _average_precision(scores: list[float], targets: set[str], atoms: list[str]) -> float:
    found = 0
    value = 0.0
    for rank, i in enumerate(sorted(range(len(atoms)), key=lambda i: (-scores[i], i)), 1):
        if atoms[i] in targets:
            found += 1
            value += found / rank
    return value / len(targets) if targets else 0.0


class RehearsalRouteMemory(MemorySystem):
    """Choose an expert by its source-excluded success on the nearest learned case."""

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, Any]] = []
        self._cards: list[dict[str, Any]] | None = None
        self._card_index: SparseIndex | None = None
        self._factor_vectors: list[dict[str, float]] = []
        self._bundles: dict[str, list[str]] = {}
        self._separator: str | None = None
        self._members: list[list[int]] = []
        self._sums: list[Counter[str]] = []
        self._advantages: list[float] = []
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
                sums = []
                for target, indices in groups.items():
                    centroid: Counter[str] = Counter()
                    for i in indices:
                        centroid.update(index.vectors[i])
                    sums.append(centroid)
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
                self._members = list(groups.values())
                self._sums = sums
                atoms = [card["target"] for card in cards]
                advantages = []
                # Targets score rehearsal only, never the current query. Exclude
                # every copy of the same raw source, including conflicting targets.
                for source, ex in enumerate(self.examples):
                    excluded = {i for i, other in enumerate(self.examples)
                                if example_text(other) == example_text(ex)}
                    known = {atom for atom, members in zip(atoms, self._members)
                             if any(i not in excluded for i in members)}
                    expected = set(bundles[ex["target"]]) & known
                    centroid_scores, nearest_scores = self._experts(
                        index.vectors[source], index, excluded)
                    advantages.append(
                        _average_precision(nearest_scores, expected, atoms)
                        - _average_precision(centroid_scores, expected, atoms))
                self._advantages = advantages
                self._cards = cards
            assert self._card_index is not None
            return self._cards, self._card_index

    def _experts(self, query: dict[str, float], index: SparseIndex,
                 excluded: set[int] | None = None) -> tuple[list[float], list[float]]:
        excluded = excluded or set()
        source_scores = [dot(query, vector) for vector in index.vectors]
        centroid_scores, nearest_scores = [], []
        for members, total in zip(self._members, self._sums):
            if excluded:
                weights = dict(total)
                for source in members:
                    if source in excluded:
                        for term, value in index.vectors[source].items():
                            weights[term] -= value
                weights = {term: value for term, value in weights.items() if value > 1e-12}
                norm = math.sqrt(sum(value * value for value in weights.values())) or 1.0
                centroid_scores.append(dot(query, weights) / norm)
            else:
                centroid_scores.append(dot(query, self._factor_vectors[len(centroid_scores)]))
            nearest_scores.append(max((source_scores[i] for i in members if i not in excluded),
                                      default=0.0))
        return centroid_scores, nearest_scores

    def _route(self, vector: dict[str, float], index: SparseIndex) -> tuple[str, int | None]:
        if not self.examples:
            return "centroid", None
        source = max(range(len(self.examples)), key=lambda i: (dot(vector, index.vectors[i]), -i))
        if dot(vector, index.vectors[source]) <= 0.0:
            return "centroid", None
        return ("nearest" if self._advantages[source] > 0.0 else "centroid"), source

    def _context(self, input: str) -> tuple[str, list[str], list[int]]:
        cards, index = self._ensure_cards()
        if not cards:
            return "", [], []
        vector = index.vector(feature_counts(query_text(input, self.examples)))
        route, _ = self._route(vector, index)
        centroid_scores, nearest_scores = self._experts(vector, index)
        scores = nearest_scores if route == "nearest" else centroid_scores
        ranked = sorted(range(len(cards)), key=lambda i: (-scores[i], i))
        atom_scores = {card["target"]: scores[i] for i, card in enumerate(cards)}
        bundle_order = sorted(self._bundles,
                              key=lambda target: -sum(atom_scores[part] for part in self._bundles[target])
                              / len(self._bundles[target]))
        catalogue, labels = pack_items([
            (target, json.dumps(target, ensure_ascii=False)) for target in bundle_order
        ], 8000)
        header = "Observed COMPLETE answer bundles (not an exhaustive answer space):\n"
        divider = "\n\nReusable components and the complete answers witnessing them:\n"
        evidence, selected = pack_items([
            (i, f"Answer component: {json.dumps(cards[i]['target'], ensure_ascii=False)}\n"
                f"Sources with this component: {cards[i]['support_count']}; "
                f"sources with it alone: {cards[i]['solo_support']}\n"
                f"Source {cards[i]['source']} COMPLETE correct answer: "
                f"{json.dumps(cards[i]['source_bundle'], ensure_ascii=False)}\n"
                f"Source verbatim evidence fragment: {cards[i]['input']}")
            for i in ranked
        ], MAX_CHARS - len(header) - len(divider) - len(catalogue))
        return header + catalogue + divider + evidence, labels, selected

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        context, labels, selected = self._context(input)
        _, index = self._ensure_cards()
        expert, rehearsal_source = self._route(
            index.vector(feature_counts(query_text(input, self.examples))), index)
        prompt = (
            "Solve the current problem. The memory separates reusable answer "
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
            "The card order is selected by training-source rehearsal: either "
            "component centroids or nearest supporting sources. This order is a "
            "retrieval aid, not a probability or a requirement to choose a card.\n\n"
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
            "memory_context_chars": len(context),
            "llm_calls": 1,
            "retrieval_expert": expert,
            "rehearsal_source": rehearsal_source,
            "rehearsal_advantage": (self._advantages[rehearsal_source]
                                    if rehearsal_source is not None else 0.0),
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
