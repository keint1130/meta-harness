"""Learn competing span responsibilities, retaining document-level answer ranking."""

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


def _unit(weights: dict[str, float]) -> dict[str, float]:
    norm = math.sqrt(sum(value * value for value in weights.values())) or 1.0
    return {term: value / norm for term, value in weights.items()}


class AttributedSpanMemory(MemorySystem):
    """Use weak supervision to attribute local evidence within combined answers."""

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, Any]] = []
        self._cards: list[dict[str, Any]] | None = None
        self._card_index: SparseIndex | None = None
        self._factor_vectors: list[dict[str, float]] = []
        self._bundles: dict[str, list[str]] = {}
        self._separator: str | None = None
        self._span_options: list[list[tuple[int, str, dict[str, float], float]]] = []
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
                # Restrict each span's latent label to its source's verified bundle.
                # Competing components share responsibility; no generated rationale
                # or target text enters the input feature map.
                spans = [[(text, index.vector(feature_counts(text)))
                          for text in _fragments(example_text(ex))]
                         for ex in self.examples]
                centers = {card["target"]: vector for card, vector in zip(cards, vectors)}
                for _ in range(3):
                    accum: dict[str, Counter[str]] = {atom: Counter() for atom in groups}
                    for source, local_spans in enumerate(spans):
                        allowed = bundles[self.examples[source]["target"]]
                        for _, vector in local_spans:
                            scores = {atom: max(0.0, dot(vector, centers[atom]))
                                      for atom in allowed}
                            total = sum(scores.values()) or 1.0
                            for atom, score in scores.items():
                                weight = score * score / total
                                for term, value in vector.items():
                                    accum[atom][term] += weight * value
                    centers = {atom: _unit(accum[atom]) or centers[atom] for atom in groups}
                options = []
                for card in cards:
                    atom = card["target"]
                    choices = []
                    for source in groups[atom]:
                        allowed = bundles[self.examples[source]["target"]]
                        for text, vector in spans[source]:
                            scores = {part: max(0.0, dot(vector, centers[part]))
                                      for part in allowed}
                            responsibility = scores[atom] / (sum(scores.values()) or 1.0)
                            choices.append((source, text, vector, responsibility))
                    options.append(choices)
                self._span_options = options
                self._cards = cards
            assert self._card_index is not None
            return self._cards, self._card_index

    def _context(self, input: str) -> tuple[str, list[str], list[int]]:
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
        items = []
        for i in ranked:
            source, text, _, responsibility = self._best_span(i, vector)
            items.append((i,
                f"Answer component: {json.dumps(cards[i]['target'], ensure_ascii=False)}\n"
                f"Training sources: {cards[i]['support_count']}; "
                f"standalone sources: {cards[i]['solo_support']}\n"
                f"Source {source} COMPLETE correct answer: "
                f"{json.dumps(self.examples[source]['target'], ensure_ascii=False)}\n"
                f"Within-bundle latent span share (not confidence): {responsibility:.3f}\n"
                f"Query-matched verbatim source span: {text}"))
        evidence, selected = pack_items(
            items, MAX_CHARS - len(header) - len(divider) - len(catalogue))
        return header + catalogue + divider + evidence, labels, selected

    def _best_span(self, card: int, query: dict[str, float]):
        """Keep lexical relevance while favoring component-specific attribution."""
        fallback = (self._cards[card]["source"], self._cards[card]["input"], {}, 0.0)
        return max(self._span_options[card],
                   key=lambda choice: dot(query, choice[2]) * (1.0 + choice[3]),
                   default=fallback)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        context, labels, selected = self._context(input)
        prompt = (
            "Solve the current problem. Memory contains reusable answer components "
            "with query-matched source spans. Span selection learns competing "
            "responsibilities among components of each complete source answer. "
            "These weak associations and their numeric shares do not establish "
            "entailment or calibrated confidence. Compare the current facts with "
            "each quoted circumstance before deciding which components apply. "
            "A partial quotation can omit necessary conditions. A source's complete "
            "answer preserves provenance, but does not require copying its entire "
            "bundle. Check omissions and unsupported additions independently. "
            "Preserve applicable answer spellings and internal punctuation; new "
            "answers and new combinations are allowed.\n\n"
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
            "evidence_selection": "query_times_competitive_span_responsibility",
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
