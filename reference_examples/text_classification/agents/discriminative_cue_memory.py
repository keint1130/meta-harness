"""Learn answer-specific cue associations using positive and competing sources."""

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


class DiscriminativeCueMemory(MemorySystem):
    """Fit cue precision across answer groups and expose its empirical support."""

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, Any]] = []
        self._cards: list[dict[str, Any]] | None = None
        self._card_index: SparseIndex | None = None
        self._cue_vectors: list[dict[str, float]] = []
        self._cue_counts: list[Counter[str]] = []
        self._index_lock = threading.Lock()

    def _ensure_cards(self) -> tuple[list[dict[str, Any]], SparseIndex]:
        with self._index_lock:
            if self._cards is None:
                index = SparseIndex(self.examples)
                groups: dict[str, list[int]] = defaultdict(list)
                for i, ex in enumerate(self.examples):
                    groups[ex["target"]].append(i)
                cards = []
                cue_vectors = []
                cue_counts = []
                for target, indices in groups.items():
                    counts = Counter(term for i in indices for term in index.counts[i])
                    # Within-answer prevalence times across-answer precision; this
                    # learns from other targets instead of treating every rare cue alike.
                    weights = {
                        term: (count / len(indices)) * (count / index.df[term]) * index.idf[term]
                        for term, count in counts.items()
                    }
                    norm = math.sqrt(sum(value * value for value in weights.values())) or 1.0
                    cue_vectors.append({term: value / norm for term, value in weights.items()})
                    cue_counts.append(counts)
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
                    })
                self._card_index = index
                self._cue_vectors = cue_vectors
                self._cue_counts = cue_counts
                self._cards = cards
            assert self._card_index is not None
            return self._cards, self._card_index

    def _context(self, input: str) -> tuple[str, list[int], list[int]]:
        cards, index = self._ensure_cards()
        if not cards:
            return "", [], []
        vector = index.vector(feature_counts(query_text(input, self.examples)))
        scores = [dot(vector, cues) for cues in self._cue_vectors]
        ranked = sorted(range(len(cards)), key=lambda i: (-scores[i], i))
        catalogue, labels = pack_items([
            (i, json.dumps(cards[i]["target"], ensure_ascii=False)) for i in ranked
        ], 8000)
        header = "Observed answer spellings (not an exhaustive answer space):\n"
        divider = "\n\nLearned associations with source evidence:\n"
        items = []
        for i in ranked:
            matched = sorted(
                (term for term in vector if term in self._cue_vectors[i]),
                key=lambda term: (-vector[term] * self._cue_vectors[i][term], term),
            )[:4]
            cues = [
                {"cue": term[2:], "matching_target_sources": self._cue_counts[i][term],
                 "other_target_sources": index.df[term] - self._cue_counts[i][term]}
                for term in matched
            ]
            items.append((i,
                f"Answer: {json.dumps(cards[i]['target'], ensure_ascii=False)}\n"
                f"Training support: {cards[i]['support_count']} example(s)\n"
                f"Query-matched empirical cues: {json.dumps(cues, ensure_ascii=False)}\n"
                f"Source {cards[i]['source']} verbatim fragment: {cards[i]['input']}"))
        evidence, selected = pack_items(items, MAX_CHARS - len(header) - len(divider) - len(catalogue))
        return header + catalogue + divider + evidence, labels, selected

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        context, labels, selected = self._context(input)
        prompt = (
            "Solve the current problem. Answer groups are ranked by learned cue "
            "prevalence and precision across training targets. Counts show how many "
            "sources with this answer or another answer contain a cue. These are "
            "correlations, not rules or calibrated probabilities; incidental cues "
            "and overlapping character fragments can be misleading. Check the "
            "current facts and source evidence before choosing an answer. A card "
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
