"""Recall contiguous source intervals enclosing multiple current-query anchors."""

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


def _source_spans(text: str) -> list[tuple[int, int]]:
    """Partition the original text without changing whitespace or punctuation."""
    spans = []
    for match in re.finditer(r".+?(?:[.!?。！？;；\n]|$)", text, re.S):
        spans.extend((start, min(start + 260, match.end()))
                     for start in range(match.start(), match.end(), 260))
    return spans


def _anchor_window(
    spans: list[tuple[int, int]], terms: list[set[str]], query: dict[str, float],
) -> tuple[int, int, float]:
    """Find the shortest bounded contiguous interval with maximal anchor mass."""
    available = set().union(*terms) if terms else set()
    anchors = []
    for term in sorted((t for t in query if t in available), key=lambda t: (-query[t], t)):
        body = term[2:]
        if not any(body in other[2:] or other[2:] in body for other in anchors):
            anchors.append(term)
        if len(anchors) == 6:
            break
    if not anchors:
        return 0, 0, 0.0
    best = (-1.0, 0, 0, 0, 0)
    for left, (start, _) in enumerate(spans):
        seen: set[str] = set()
        for right in range(left, len(spans)):
            end = spans[right][1]
            if end - start > 780:
                break
            seen.update(terms[right])
            score = sum(query[t] for t in anchors if t in seen)
            candidate = (score, -(end - start), -start, start, end)
            if candidate > best:
                best = candidate
    return best[3], best[4], best[0]


class AnchorWindowMemory(MemorySystem):
    """Keep factor order, but dynamically choose source and contiguous evidence."""

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, Any]] = []
        self._cards: list[dict[str, Any]] | None = None
        self._card_index: SparseIndex | None = None
        self._factor_vectors: list[dict[str, float]] = []
        self._bundles: dict[str, list[str]] = {}
        self._separator: str | None = None
        self._source_windows: list[tuple[list[tuple[int, int]], list[set[str]]]] = []
        self._component_sources: dict[str, list[int]] = {}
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
                self._component_sources = dict(groups)
                self._source_windows = []
                for example in self.examples:
                    text = example_text(example)
                    spans = _source_spans(text)
                    self._source_windows.append((spans, [
                        set(feature_counts(text[start:end])) for start, end in spans
                    ]))
                self._cards = cards
            assert self._card_index is not None
            return self._cards, self._card_index

    def _context(self, input: str) -> tuple[str, list[str], list[int]]:
        self._prompt_local.anchor_records = []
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
        recalled = {}
        for i in ranked[:12]:
            card = cards[i]
            options = []
            for source in self._component_sources[card["target"]]:
                spans, terms = self._source_windows[source]
                start, end, score = _anchor_window(spans, terms, vector)
                if score > 0:
                    options.append((score, -(end - start), -source, source, start, end))
            if options:
                _, _, _, source, start, end = max(options)
                recalled[i] = {
                    **card, "source": source, "input": example_text(self.examples[source])[start:end],
                    "source_bundle": self.examples[source]["target"], "interval": [start, end],
                }
        evidence, selected = pack_items([
            (i, f"Answer component: {json.dumps(cards[i]['target'], ensure_ascii=False)}\n"
                f"Sources with this component: {cards[i]['support_count']}; "
                f"sources with it alone: {cards[i]['solo_support']}\n"
                f"Source {recalled.get(i, cards[i])['source']} COMPLETE correct answer: "
                f"{json.dumps(recalled.get(i, cards[i])['source_bundle'], ensure_ascii=False)}\n"
                f"Source verbatim evidence fragment: {recalled.get(i, cards[i])['input']}")
            for i in ranked
        ], MAX_CHARS - len(header) - len(divider) - len(catalogue))
        self._prompt_local.anchor_records = [
            {"card": i, "source": recalled[i]["source"], "interval": recalled[i]["interval"]}
            for i in selected if i in recalled
        ]
        return header + catalogue + divider + evidence, labels, selected

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        context, labels, selected = self._context(input)
        prompt = (
            "Solve the current problem. Leading cards recall the shortest bounded "
            "contiguous source interval covering the strongest query anchors. "
            "Intervening text is preserved; surrounding facts can still be missing, "
            "and lexical anchor coverage does not prove individual applicability. "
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
            "anchor_windows": self._prompt_local.anchor_records,
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        with self._index_lock:
            if add_examples(self.examples, batch_results):
                self._cards = None
                self._card_index = None
                self._source_windows = []
                self._component_sources = {}

    def get_context_length(self) -> int:
        return getattr(self._prompt_local, "context_chars", 0)

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, ensure_ascii=False)

    def set_state(self, state: str) -> None:
        with self._index_lock:
            self.examples = json.loads(state).get("examples", [])
            self._cards = None
            self._card_index = None
            self._source_windows = []
            self._component_sources = {}
