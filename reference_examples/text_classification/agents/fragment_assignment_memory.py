"""Retrieve components by exclusive query-to-source fragment assignments."""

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


def _bridge_order(source_scores: list[float], title_scores: list[float]) -> list[int]:
    """Fuse independent source and answer-text searches without filtering the tail."""
    original = sorted(range(len(source_scores)), key=lambda i: (-source_scores[i], i))
    if not any(title_scores):
        return original
    title = sorted(range(len(title_scores)), key=lambda i: (-title_scores[i], i))
    source_rank = {i: r + 1 for r, i in enumerate(original)}
    title_rank = {i: r + 1 for r, i in enumerate(title)}
    fused = [1 / source_rank[i] + (1 / title_rank[i] if title_scores[i] > 0 else 0)
             for i in range(len(source_scores))]
    return sorted(original, key=lambda i: (-fused[i], source_rank[i], i))


def _exclusive_score(matrix: list[list[float]]) -> float:
    """Greedy weighted matching: each query and stored fragment has capacity one.

    This is a deterministic approximation, not an optimal assignment solver.
    Unmatched query fragments contribute zero rather than vanishing from the
    denominator. Identical stored text is interned before constructing edges.
    """
    edges = sorted(
        ((value, r, c) for r, row in enumerate(matrix)
         for c, value in enumerate(row) if value > 0),
        key=lambda edge: (-edge[0], edge[1], edge[2]),
    )
    used_rows: set[int] = set()
    used_columns: set[int] = set()
    total = 0.0
    for value, row, column in edges:
        if row not in used_rows and column not in used_columns:
            used_rows.add(row)
            used_columns.add(column)
            total += value
    return total / max(1, len(matrix))


def _fuse_assignment(primary: list[int], scores: list[float]) -> list[int]:
    if not any(scores):
        return primary
    ranks = {i: r + 1 for r, i in enumerate(primary)}
    auxiliary = sorted(primary, key=lambda i: (-scores[i], ranks[i]))
    auxiliary_ranks = {i: r + 1 for r, i in enumerate(auxiliary)}
    return sorted(primary, key=lambda i: (
        -(1 / ranks[i] + (1 / auxiliary_ranks[i] if scores[i] > 0 else 0)), ranks[i]))


class FragmentAssignmentMemory(MemorySystem):
    """Add capacity-constrained late interaction to source/answer retrieval."""

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, Any]] = []
        self._cards: list[dict[str, Any]] | None = None
        self._card_index: SparseIndex | None = None
        self._factor_vectors: list[dict[str, float]] = []
        self._bundles: dict[str, list[str]] = {}
        self._separator: str | None = None
        self._title_index: SparseIndex | None = None
        self._fragment_vectors: list[dict[str, float]] = []
        self._component_fragments: list[list[int]] = []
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
                # Answer wording is a separate searchable representation, never
                # inserted into source inputs or treated as supporting evidence.
                self._title_index = SparseIndex([{"input": card["target"]} for card in cards])
                fragments: list[str] = []
                fragment_ids: dict[str, int] = {}
                component_ids: dict[str, set[int]] = defaultdict(set)
                for ex in self.examples:
                    for fragment in _fragments(example_text(ex)):
                        if fragment not in fragment_ids:
                            fragment_ids[fragment] = len(fragments)
                            fragments.append(fragment)
                        for part in bundles[ex["target"]]:
                            component_ids[part].add(fragment_ids[fragment])
                self._fragment_vectors = [index.vector(feature_counts(text))
                                          for text in fragments]
                self._component_fragments = [sorted(component_ids[card["target"]])
                                             for card in cards]
                self._cards = cards
            assert self._card_index is not None
            return self._cards, self._card_index

    def _assignment_scores(self, input: str) -> list[float]:
        cards, index = self._ensure_cards()
        fragments = _fragments(query_text(input, self.examples))
        vectors = [index.vector(feature_counts(fragment)) for fragment in fragments]
        all_scores = [[dot(vector, stored) for stored in self._fragment_vectors]
                      for vector in vectors]
        self._prompt_local.assignment_query_fragments = len(fragments)
        return [_exclusive_score([[row[j] for j in ids] for row in all_scores])
                for ids in self._component_fragments] if cards else []

    def _context(self, input: str) -> tuple[str, list[str], list[int]]:
        self._prompt_local.title_matches = []
        self._prompt_local.assignment_scores = []
        self._prompt_local.assignment_query_fragments = 0
        cards, index = self._ensure_cards()
        if not cards:
            return "", [], []
        vector = index.vector(feature_counts(query_text(input, self.examples)))
        scores = [dot(vector, factor) for factor in self._factor_vectors]
        assert self._title_index is not None
        title_scores = self._title_index.scores(query_text(input, self.examples))
        ranked = _bridge_order(scores, title_scores)
        assignment_scores = self._assignment_scores(input)
        ranked = _fuse_assignment(ranked, assignment_scores)
        self._prompt_local.assignment_scores = assignment_scores
        self._prompt_local.title_matches = [i for i in ranked if title_scores[i] > 0]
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
        prompt = (
            "Solve the current problem. Retrieval also matches distinct current "
            "text fragments to distinct stored fragments; matching is only a "
            "search hint and does not establish component applicability. "
            "Memory order combines a search over source "
            "facts with a separate search over verified answer wording. A wording "
            "match is only a search hint, not evidence that an answer applies. "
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
            "memory_context_chars": len(context),
            "llm_calls": 1,
            "answer_wording_match_indices": getattr(self._prompt_local, "title_matches", []),
            "fragment_assignment_scores": getattr(self._prompt_local, "assignment_scores", []),
            "assignment_query_fragments": getattr(self._prompt_local, "assignment_query_fragments", 0),
            "num_distinct_stored_fragments": len(self._fragment_vectors),
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        with self._index_lock:
            if add_examples(self.examples, batch_results):
                self._cards = None
                self._card_index = None
                self._title_index = None
                self._fragment_vectors = []
                self._component_fragments = []

    def get_context_length(self) -> int:
        return getattr(self._prompt_local, "context_chars", 0)

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, ensure_ascii=False)

    def set_state(self, state: str) -> None:
        with self._index_lock:
            self.examples = json.loads(state).get("examples", [])
            self._cards = None
            self._card_index = None
            self._title_index = None
            self._fragment_vectors = []
            self._component_fragments = []
