"""Compile examples into target-indexed, discriminative evidence cards."""

import json
import math
from collections import Counter, defaultdict
from typing import Any

from ..llm import LLMCallable
from ..memory_features import (
    SparseIndex,
    add_examples,
    dot,
    example_text,
    feature_counts,
    pack_items,
    query_text,
)
from ..memory_system import MemorySystem, extract_json_field


class LabelEvidenceCards(MemorySystem):
    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, Any]] = []
        self._compiled: tuple[SparseIndex, dict[str, dict[str, Any]]] | None = None
        self._context_chars = 0

    def _compile(self) -> tuple[SparseIndex, dict[str, dict[str, Any]]]:
        if self._compiled is not None:
            return self._compiled
        index = SparseIndex(self.examples)
        groups: dict[str, list[int]] = defaultdict(list)
        for position, example in enumerate(self.examples):
            groups[example["target"]].append(position)
        cards = {}
        total = len(self.examples)
        for target, positions in groups.items():
            positive_counts = Counter(
                term for position in positions for term in index.counts[position]
            )
            weights = {}
            for term, positive in positive_counts.items():
                negative = index.df[term] - positive
                strength = math.log(
                    (positive + 0.5) / (len(positions) - positive + 0.5)
                ) - math.log(
                    (negative + 0.5) / (total - len(positions) - negative + 0.5)
                )
                if strength > 0:
                    weights[term] = (
                        strength * positive / (positive + 2) * index.idf[term]
                    )
            norm = math.sqrt(sum(weight * weight for weight in weights.values())) or 1.0
            cards[target] = {
                "positions": positions,
                "weights": {term: weight / norm for term, weight in weights.items()},
            }
        self._compiled = (index, cards)
        return self._compiled

    def _cue_list(
        self, card: dict[str, Any], query: dict[str, float], matched: bool
    ) -> list[str]:
        weights = card["weights"]
        terms = [term for term in weights if not matched or term in query]
        terms.sort(
            key=lambda term: (
                term.startswith("c:"),
                -weights[term] * (query.get(term, 0.0) if matched else 1.0),
                term,
            )
        )
        return list(dict.fromkeys(term[2:] for term in terms))[:8]

    def _context(self, query: str) -> tuple[str, list[str]]:
        index, cards = self._compile()
        query_vector = index.vector(feature_counts(query))
        ranking = sorted(
            cards,
            key=lambda target: (-dot(query_vector, cards[target]["weights"]), target),
        )
        example_scores = index.scores(query)
        parts = []
        selected = ranking[:6]
        for target in selected:
            card = cards[target]
            representative = max(
                card["positions"],
                key=lambda position: (example_scores[position], -position),
            )
            example = self.examples[representative]
            matched = json.dumps(
                self._cue_list(card, query_vector, True), ensure_ascii=False
            )
            characteristic = json.dumps(
                self._cue_list(card, query_vector, False), ensure_ascii=False
            )
            parts.append(
                (
                    target,
                    f"Answer card: {target}\n"
                    f"Independent training examples: {len(card['positions'])}\n"
                    f"Discriminative cues also in the query: {matched}\n"
                    f"Other characteristic cues: {characteristic}\n"
                    f"Supporting input: {example_text(example)}\n"
                    f"Verified answer: {target}",
                )
            )
        return pack_items(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        context, targets = self._context(query_text(input, self.examples))
        self._context_chars = len(context)
        prompt = (
            "Solve the problem using target-organized evidence cards. Each card combines "
            "discriminative cues learned across verified examples with one source case. "
            "Compare the matched cues and source facts across cards, not their frequency. "
            "A cue is an association, not a necessary or sufficient condition. If answers "
            "are structured, use the cards as analogies rather than copying complete "
            "answers. The cards are not an exhaustive set of allowed outputs.\n\n"
            f"Evidence memory:\n{context}\n\nProblem:\n{input}\n\n"
            'Return JSON with "reasoning" and "final_answer". Follow the problem\'s '
            "answer conventions within final_answer."
        )
        response = self.call_llm(prompt)
        return extract_json_field(response, "final_answer"), {
            "full_response": response,
            "num_examples": len(self.examples),
            "selected_targets": targets,
            "memory_context_chars": len(context),
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        if add_examples(self.examples, batch_results):
            self._compiled = None
            self._context_chars = 0

    def get_context_length(self) -> int:
        return self._context_chars

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, ensure_ascii=False)

    def set_state(self, state: str) -> None:
        self.examples = json.loads(state).get("examples", [])
        self._compiled = None
        self._context_chars = 0
