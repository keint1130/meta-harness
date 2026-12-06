"""Retrieve complementary query-covering fragments within each answer group."""

import json
import math
import re
import threading
from collections import defaultdict
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field
from ..memory_features import (
    SparseIndex, add_examples, example_text, feature_counts, pack_items, query_text,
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


class QueryCoverMemory(MemorySystem):
    """Retain every source fragment, then cover distinct query cues per answer."""

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, Any]] = []
        self._cards: list[dict[str, Any]] | None = None
        self._card_index: SparseIndex | None = None
        self._label_fragments: dict[str, list[int]] = {}
        self._index_lock = threading.Lock()

    def _ensure_cards(self) -> tuple[list[dict[str, Any]], SparseIndex]:
        with self._index_lock:
            if self._cards is None:
                groups: dict[str, list[int]] = defaultdict(list)
                cards = []
                for source, ex in enumerate(self.examples):
                    for fragment in _fragments(example_text(ex)) or [""]:
                        groups[ex["target"]].append(len(cards))
                        cards.append({"input": fragment, "target": ex["target"],
                                      "source": source})
                self._card_index = SparseIndex(cards)
                self._label_fragments = dict(groups)
                self._cards = cards
            assert self._card_index is not None
            return self._cards, self._card_index

    def _context(self, input: str) -> tuple[str, list[str], list[int]]:
        cards, index = self._ensure_cards()
        if not cards:
            return "", [], []
        query = query_text(input, self.examples)
        vector = index.vector(feature_counts(query))
        similarities = index.scores(query)
        choices = {}
        scores = {}
        for target, indices in self._label_fragments.items():
            covered: set[str] = set()
            selected = []
            total_gain = 0.0
            for _ in range(2):
                available = [i for i in indices if i not in selected]
                if not available:
                    break
                def gain(i: int) -> float:
                    return sum(vector.get(term, 0.0) for term in index.vectors[i]
                               if term not in covered) / math.sqrt(len(cards[i]["input"]) + 1)
                best = max(available, key=lambda i: (gain(i), similarities[i], -i))
                total_gain += gain(best)
                covered.update(index.vectors[best])
                selected.append(best)
            choices[target] = selected
            scores[target] = total_gain
        # Rank answer groups by the nonredundant query mass they can explain.
        ranked = sorted(choices, key=lambda target: -scores[target])
        catalogue, labels = pack_items([
            (target, json.dumps(target, ensure_ascii=False)) for target in ranked
        ], 8000)
        header = "Observed answer spellings (not an exhaustive answer space):\n"
        divider = "\n\nComplementary query evidence by answer:\n"
        evidence, selected = pack_items([
            (choices[target], f"Answer: {json.dumps(target, ensure_ascii=False)}\n" +
             "\n".join(f"Source {cards[i]['source']} verbatim fragment: {cards[i]['input']}"
                       for i in choices[target]))
            for target in ranked
        ], MAX_CHARS - len(header) - len(divider) - len(catalogue))
        return header + catalogue + divider + evidence, labels, [i for group in selected for i in group]

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        context, labels, selected = self._context(input)
        prompt = (
            "Solve the current problem. The memory groups training evidence by its "
            "exact correct answer. For each answer, complementary quotations cover "
            "different cues in the current problem; quotations may come from different "
            "training inputs and must not be joined into an invented case. A card "
            "contains partial quotations, not a complete rule. Use the problem's "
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
            "num_evidence_fragments": len(selected),
            "fragment_indices": selected,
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
