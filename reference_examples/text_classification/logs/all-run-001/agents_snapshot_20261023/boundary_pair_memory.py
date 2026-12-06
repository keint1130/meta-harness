"""Retrieve query-local contrasting cases rather than independent examples."""

import json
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


class BoundaryPairMemory(MemorySystem):
    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, Any]] = []
        self._index: SparseIndex | None = None
        self._context_chars = 0

    def _get_index(self) -> SparseIndex:
        if self._index is None:
            self._index = SparseIndex(self.examples)
        return self._index

    def _select_pairs(self, query: str) -> list[tuple[int, int | None]]:
        index = self._get_index()
        scores = index.scores(query)
        ranking = sorted(
            range(len(scores)), key=lambda position: (-scores[position], position)
        )
        used: set[int] = set()
        pairs = []
        for anchor in ranking:
            if anchor in used:
                continue
            rivals = [
                position
                for position in ranking
                if position not in used
                and self.examples[position]["target"] != self.examples[anchor]["target"]
            ]
            rival = None
            if rivals and len(used) < 5:
                rival = max(
                    rivals,
                    key=lambda position: (
                        dot(index.vectors[anchor], index.vectors[position])
                        * scores[position],
                        -position,
                    ),
                )
                used.add(rival)
            used.add(anchor)
            pairs.append((anchor, rival))
            if len(used) >= 6:
                break
        return pairs

    def _case(self, position: int) -> str:
        example = self.examples[position]
        part = f"Input: {example_text(example)}\nVerified answer: {example['target']}"
        if "mistake" in example:
            part += f"\nPreviously incorrect answer: {example['mistake']}"
        return part

    def _distinctive(self, position: int, rival: int, query_terms: set[str]) -> str:
        index = self._get_index()
        different = set(index.vectors[position]) - set(index.vectors[rival])
        ranked = sorted(
            different,
            key=lambda term: (
                term not in query_terms,
                term.startswith("c:"),
                -index.vectors[position][term],
                term,
            ),
        )
        cues = list(dict.fromkeys(term[2:] for term in ranked))[:6]
        return json.dumps(cues, ensure_ascii=False)

    def _context(self, query: str) -> tuple[str, list[tuple[int, int | None]]]:
        pairs = self._select_pairs(query)
        terms = set(feature_counts(query))
        parts = []
        for anchor, rival in pairs:
            if rival is None:
                parts.append(
                    ((anchor, rival), f"Reference case {anchor}:\n{self._case(anchor)}")
                )
                continue
            parts.append(
                (
                    (anchor, rival),
                    f"Contrast pair {anchor}/{rival}:\n"
                    f"Case A:\n{self._case(anchor)}\n"
                    f"Case B:\n{self._case(rival)}\n"
                    f"A-only surface cues: {self._distinctive(anchor, rival, terms)}\n"
                    f"B-only surface cues: {self._distinctive(rival, anchor, terms)}",
                )
            )
        context, injected_pairs = pack_items(parts)
        injected = {
            position
            for pair in injected_pairs
            for position in pair
            if position is not None
        }
        fallback_parts = [
            ((position, None), f"Reference case {position}:\n{self._case(position)}")
            for pair in pairs
            for position in pair
            if position is not None and position not in injected
        ]
        fallback, fallback_pairs = pack_items(
            fallback_parts, 30000 - len(context) - (2 if context else 0)
        )
        context = "\n\n".join(part for part in (context, fallback) if part)
        return context, injected_pairs + fallback_pairs

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        query = query_text(input, self.examples)
        context, pairs = self._context(query)
        self._context_chars = len(context)
        prompt = (
            "Solve the problem using verified contrasting cases as reference evidence.\n"
            "For each relevant pair, identify which input differences justify the different "
            "answers. Surface cues are retrieval aids, not decision rules. Compare the "
            "current problem to both sides; do not copy an answer based only on overlap. "
            "Answers may be structured or previously unseen, not just a closed label list.\n\n"
            f"Reference memory:\n{context}\n\nProblem:\n{input}\n\n"
            'Return JSON with "reasoning" and "final_answer". Follow the problem\'s '
            "answer conventions within final_answer."
        )
        response = self.call_llm(prompt)
        return extract_json_field(response, "final_answer"), {
            "full_response": response,
            "num_examples": len(self.examples),
            "retrieved_pairs": pairs,
            "memory_context_chars": len(context),
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        if add_examples(self.examples, batch_results):
            self._index = None
            self._context_chars = 0

    def get_context_length(self) -> int:
        return self._context_chars

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, ensure_ascii=False)

    def set_state(self, state: str) -> None:
        self.examples = json.loads(state).get("examples", [])
        self._index = None
        self._context_chars = 0
