"""Select complementary source cases by residual query-feature coverage."""

import json
from typing import Any

from ..llm import LLMCallable
from ..memory_features import (
    SparseIndex,
    add_examples,
    example_text,
    feature_counts,
    pack_items,
    query_text,
)
from ..memory_system import MemorySystem, extract_json_field


class ResidualCoverMemory(MemorySystem):
    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, Any]] = []
        self._index: SparseIndex | None = None
        self._context_chars = 0

    def _get_index(self) -> SparseIndex:
        if self._index is None:
            self._index = SparseIndex(self.examples)
        return self._index

    def _select_witnesses(self, query: str) -> list[int]:
        index = self._get_index()
        scores = index.scores(query)
        remaining = {position for position, score in enumerate(scores) if score > 0}
        query_vector = index.vector(feature_counts(query))
        covered: dict[str, float] = {}
        selected = []
        while remaining and len(selected) < 6:
            def marginal(position: int) -> tuple[float, float, int]:
                gain = sum(
                    weight * max(
                        0.0, index.vectors[position].get(term, 0.0)
                        - covered.get(term, 0.0)
                    )
                    for term, weight in query_vector.items()
                )
                return gain * scores[position], scores[position], -position

            best = max(remaining, key=marginal)
            remaining.remove(best)
            selected.append(best)
            for term in query_vector.keys() & index.vectors[best].keys():
                covered[term] = max(
                    covered.get(term, 0.0), index.vectors[best][term]
                )
        return selected

    def _case(self, position: int) -> str:
        example = self.examples[position]
        part = f"Input: {example_text(example)}\nVerified answer: {example['target']}"
        if "mistake" in example:
            part += f"\nPreviously incorrect answer: {example['mistake']}"
        return part

    def _context(self, query: str) -> tuple[str, list[int]]:
        return pack_items([
            (position, f"Complementary reference {position}:\n{self._case(position)}")
            for position in self._select_witnesses(query)
        ])

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        query = query_text(input, self.examples)
        context, selected = self._context(query)
        self._context_chars = len(context)
        prompt = (
            "Solve the problem using complementary verified cases as evidence.\n"
            "These cases cover different overlapping aspects of the problem; they are "
            "not votes and need not have different answers. Reconcile the relevant "
            "facts across cases, distinguish missing or contradictory facts, and do "
            "not transfer an answer based only on shared wording. Answers may be "
            "structured or previously unseen, not just a closed label list.\n\n"
            f"Reference memory:\n{context}\n\nProblem:\n{input}\n\n"
            'Return JSON with "reasoning" and "final_answer". Follow the problem\'s '
            "answer conventions within final_answer."
        )
        response = self.call_llm(prompt)
        return extract_json_field(response, "final_answer"), {
            "full_response": response,
            "num_examples": len(self.examples),
            "retrieved_examples": selected,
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
