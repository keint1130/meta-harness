"""Retain corrective cases when a training-order retrieval audit makes errors."""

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


class RetrievalExceptionMemory(MemorySystem):
    """Combine factor cards with a bank promoted by retrieval disagreement."""

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, Any]] = []
        self._cards: list[dict[str, Any]] | None = None
        self._card_index: SparseIndex | None = None
        self._factor_vectors: list[dict[str, float]] = []
        self._bundles: dict[str, list[str]] = {}
        self._separator: str | None = None
        self._exceptions: list[dict[str, Any]] = []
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
                # Audit each source against earlier sources only. The feature map
                # is fitted on all learned inputs; this is not a prequential LLM
                # error estimate. Targets are used only after retrieving a source.
                exceptions = []
                for source in range(1, len(self.examples)):
                    prior = max(range(source), key=lambda j: (
                        dot(index.vectors[source], index.vectors[j]), -j))
                    expected = set(bundles[self.examples[source]["target"]])
                    guessed = set(bundles[self.examples[prior]["target"]])
                    missing, extra = expected - guessed, guessed - expected
                    if missing or extra:
                        exceptions.append({
                            "source": source, "prior": prior,
                            "missing": sorted(missing), "extra": sorted(extra),
                            "loss": len(missing | extra) / len(expected | guessed),
                        })
                self._exceptions = exceptions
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

    def _exception_item(self, event: dict[str, Any]) -> str:
        source, prior = event["source"], event["prior"]
        return (
            f"Corrective source {source} COMPLETE original problem:\n"
            f"{example_text(self.examples[source])}\n"
            f"COMPLETE verified answer: {json.dumps(self.examples[source]['target'], ensure_ascii=False)}\n"
            f"Training retrieval proxy copied source {prior}'s answer incorrectly: "
            f"{json.dumps(self.examples[prior]['target'], ensure_ascii=False)}\n"
            f"Missing components in that proxy: {json.dumps(event['missing'], ensure_ascii=False)}\n"
            f"Unsupported components in that proxy: {json.dumps(event['extra'], ensure_ascii=False)}"
        )

    def _context(self, input: str):
        cards, index = self._ensure_cards()
        if not cards:
            return "", [], {"cards": [], "exceptions": []}
        query = index.vector(feature_counts(query_text(input, self.examples)))
        ranked = sorted(self._exceptions, key=lambda event: (
            -dot(query, index.vectors[event["source"]]) * event["loss"], event["source"]))
        # A correction is promoted by a training error, then recalled by input
        # relevance. Completely unrelated errors consume no correction budget.
        relevant = [event for event in ranked if dot(query, index.vectors[event["source"]]) > 0.0]
        title = "Training retrieval failures with COMPLETE corrective sources:\n"
        evidence, selected = pack_items(
            [(event["source"], self._exception_item(event)) for event in relevant],
            8000 - len(title))
        correction = title + evidence if selected else ""
        separator = "\n\n" if correction else ""
        factors, labels, selected_cards = self._factor_context(
            input, MAX_CHARS - len(correction) - len(separator))
        return correction + separator + factors, labels, {
            "cards": selected_cards, "exceptions": selected}

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        context, labels, selected = self._context(input)
        prompt = (
            "Solve the current problem using component cards and corrective source "
            "cases. The correction bank records cases where copying a nearest "
            "earlier source's complete answer would have omitted or added components. "
            "Those guesses are retrieval-proxy errors, not observations of an LLM's "
            "reasoning. Use each complete corrective case to examine why superficial "
            "similarity can give an incomplete or excessive answer. Corrections "
            "apply to their source only; do not turn them into universal exclusion "
            "rules. Decide each required component from the current facts. Partial "
            "component cards have joint source provenance, not separate proofs. "
            "Preserve applicable answer spellings and internal punctuation. New "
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
            "num_evidence_cards": len(selected["cards"]),
            "card_indices": selected["cards"],
            "exception_sources": selected["exceptions"],
            "num_learned_retrieval_failures": len(self._exceptions),
            "inferred_list_separator": self._separator,
            "num_answer_components": len(self._factor_vectors),
            "memory_context_chars": len(context),
            "llm_calls": 1,
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        with self._index_lock:
            if add_examples(self.examples, batch_results):
                # Re-audit after supervision changes. Predictions and was_correct
                # never decide promotion; only verified targets supervise it.
                self._exceptions = []
                self._cards = None
                self._card_index = None

    def get_context_length(self) -> int:
        return getattr(self._prompt_local, "context_chars", 0)

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, ensure_ascii=False)

    def set_state(self, state: str) -> None:
        with self._index_lock:
            self.examples = json.loads(state).get("examples", [])
            self._exceptions = []
            self._cards = None
            self._card_index = None
