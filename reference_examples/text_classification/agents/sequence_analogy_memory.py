"""Organize analogies as ordered one-to-one current/source fragment alignments."""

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


def _align(left: list[dict[str, float]], right: list[dict[str, float]]) -> list[tuple[int, int, float]]:
    """Maximum-weight monotone matching with free skips and no reused fragment."""
    if not left or not right:
        return []
    scores = [[dot(a, b) for b in right] for a in left]
    dp = [[0.0] * (len(right) + 1) for _ in range(len(left) + 1)]
    for i, row in enumerate(scores, 1):
        for j, score in enumerate(row, 1):
            dp[i][j] = max(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1] + score)
    pairs = []
    i, j = len(left), len(right)
    while i and j:
        if dp[i][j] <= dp[i - 1][j]:
            i -= 1
        elif dp[i][j] <= dp[i][j - 1]:
            j -= 1
        else:
            pairs.append((i - 1, j - 1, scores[i - 1][j - 1]))
            i -= 1
            j -= 1
    return list(reversed(pairs))


class SequenceAnalogyMemory(MemorySystem):
    """Compare fact correspondences while retaining global component vocabulary."""

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, Any]] = []
        self._cards: list[dict[str, Any]] | None = None
        self._card_index: SparseIndex | None = None
        self._factor_vectors: list[dict[str, float]] = []
        self._bundles: dict[str, list[str]] = {}
        self._separator: str | None = None
        self._source_spans: list[list[str]] = []
        self._span_vectors: list[list[dict[str, float]]] = []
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
                self._source_spans = [_fragments(example_text(ex)) for ex in self.examples]
                self._span_vectors = [
                    [index.vector(feature_counts(text)) for text in spans]
                    for spans in self._source_spans]
                self._cards = cards
            assert self._card_index is not None
            return self._cards, self._card_index

    def _factor_context(self, input: str, budget: int) -> tuple[str, list[str], list[int]]:
        cards, index = self._ensure_cards()
        if not cards:
            return "", [], []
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
        divider = "\n\nReusable components and the complete answers witnessing them:\n"
        evidence, selected = pack_items([
            (i, f"Answer component: {json.dumps(cards[i]['target'], ensure_ascii=False)}\n"
                f"Sources with this component: {cards[i]['support_count']}; "
                f"sources with it alone: {cards[i]['solo_support']}\n"
                f"Source {cards[i]['source']} COMPLETE correct answer: "
                f"{json.dumps(cards[i]['source_bundle'], ensure_ascii=False)}\n"
                f"Source verbatim evidence fragment: {cards[i]['input']}")
            for i in ranked
        ], budget - len(header) - len(divider) - len(catalogue))
        return header + catalogue + divider + evidence, labels, selected

    def _analogy_context(self, input: str, budget: int) -> tuple[str, list[dict[str, Any]]]:
        _, index = self._ensure_cards()
        text = query_text(input, self.examples)
        query_spans = _fragments(text)
        vectors = [index.vector(feature_counts(span)) for span in query_spans]
        scores = index.scores(text)
        # Re-ranking by alignment lost source coverage in prototyping. Keep
        # whole-query ranking and use alignment solely as evidence organization.
        sources = [i for i in sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:6]
                   if scores[i] > 0.0]
        if not sources:
            return "", []
        title = "Ordered current/source analogies (lexical matches, not equivalence):\n"
        per_source = max(0, (budget - len(title) - 2 * len(sources)) // len(sources))
        items = []
        details = []
        for source in sources:
            pairs = _align(vectors, self._span_vectors[source])
            header = (
                f"Source {source} COMPLETE correct answer: "
                f"{json.dumps(self.examples[source]['target'], ensure_ascii=False)}\n"
                "Partial source quotations aligned with current facts:\n")
            def render(pair: tuple[int, int, float]) -> str:
                qi, si, _ = pair
                return (f"Current fragment {qi} (verbatim): {query_spans[qi]}\n"
                        f"Source fragment {si} (verbatim): {self._source_spans[source][si]}")
            _, selected = pack_items(
                [(pair, render(pair)) for pair in sorted(pairs, key=lambda pair: (-pair[2], pair[0]))],
                per_source - len(header))
            selected.sort(key=lambda pair: pair[0])
            if selected:
                items.append(header + "\n\n".join(render(pair) for pair in selected))
                details.append({"source": source, "pairs": [list(pair) for pair in selected]})
        return (title + "\n\n".join(items) if items else ""), details

    def _context(self, input: str) -> tuple[str, list[str], dict[str, Any]]:
        self._ensure_cards()
        analogies, details = self._analogy_context(input, 8000)
        divider = "\n\n" if analogies else ""
        factors, labels, selected = self._factor_context(
            input, MAX_CHARS - len(analogies) - len(divider))
        return analogies + divider + factors, labels, {"cards": selected, "analogies": details}

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        context, labels, selected = self._context(input)
        prompt = (
            "Solve the current problem by comparing fact correspondences. "
            "For each source/current alignment, identify the consequential "
            "similarities, changed circumstances, and missing qualifications "
            "before deciding whether its answer transfers. Matching is lexical "
            "and ordered, not semantic entailment or identity of actors. One "
            "source fragment cannot stand in for multiple current fragments. "
            "Unpaired facts are still part of the complete problem; examine "
            "them for additional or contrary requirements. These quotations "
            "are partial; do not treat an absent source condition as disproven. "
            "The memory also separates reusable answer "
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
            "num_evidence_cards": len(selected["cards"]),
            "card_indices": selected["cards"],
            "analogy_alignments": selected["analogies"],
            "num_aligned_pairs": sum(len(item["pairs"]) for item in selected["analogies"]),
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
