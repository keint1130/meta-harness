"""Distill source-bound applicability lessons while retaining raw component evidence."""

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
LEARNING_BATCH = 12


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


class GroundedLessonMemory(MemorySystem):
    """Learn conditional notes in batches; exact source evidence stays authoritative."""

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, Any]] = []
        self._cards: list[dict[str, Any]] | None = None
        self._card_index: SparseIndex | None = None
        self._factor_vectors: list[dict[str, float]] = []
        self._bundles: dict[str, list[str]] = {}
        self._separator: str | None = None
        self._index_lock = threading.Lock()
        self.lessons: list[dict[str, Any]] = []
        self._learn_cursor = 0
        self._learning_calls = 0
        self._learning_failures = 0
        self._lesson_index: SparseIndex | None = None

    def _supplied_quote(self, source: int) -> str:
        text = example_text(self.examples[source])
        # The teaching call sees only this contiguous window, so accepted quotes
        # must come from that window rather than unseen parts of the source.
        windows = [text[start:start + 520] for start in range(0, len(text), 260)] or [""]
        return max(windows, key=lambda window: len(feature_counts(window)) / math.sqrt(len(window) + 1))

    def _validate_lessons(self, payload: Any, supplied: dict[int, str]) -> list[dict[str, Any]]:
        if not isinstance(payload, dict) or not isinstance(payload.get("lessons"), list):
            return []
        accepted = []
        used = set()
        for row in payload["lessons"]:
            if not isinstance(row, dict) or set(row) != {"source", "quote", "condition"}:
                continue
            source, quote, condition = row["source"], row["quote"], row["condition"]
            if (type(source) is not int or source not in supplied or source in used
                    or not isinstance(quote, str) or not 12 <= len(quote) <= 520
                    or quote not in supplied[source]
                    or not isinstance(condition, str) or not 1 <= len(condition.strip()) <= 700):
                continue
            # Complete answers always come from verified training, never from
            # the model-generated condition or an invented target field.
            accepted.append({"source": source, "quote": quote, "condition": condition.strip()})
            used.add(source)
        return accepted

    def _distill(self, sources: list[int]) -> None:
        supplied = {source: self._supplied_quote(source) for source in sources}
        teaching = [{"source": source, "quote": supplied[source],
                     "complete_answer": self.examples[source]["target"]} for source in sources]
        prompt = (
            "Learn short, conditional applicability notes from the verified training "
            "records below. Propose at most one lesson per source. A quotation is "
            "partial and a combined answer does not identify which fact proves each "
            "component. Say what facts would need checking in a future problem; "
            "avoid claiming a universal rule, inventing facts, or treating co-occurrence "
            "as necessity. Skip a record when its quote cannot support a useful note. "
            "Copy a 12-to-520-character contiguous quote exactly from that source. "
            "Use only source IDs supplied here. Do not return answer fields.\n\n"
            f"Verified records:\n{json.dumps(teaching, ensure_ascii=False)}\n\n"
            'Return JSON only: {"lessons": [{"source": 0, "quote": "exact quotation", '
            '"condition": "conditional applicability note, at most 700 characters"}]}'
        )
        self._learning_calls += 1
        try:
            response = self.call_llm(prompt).strip()
            if response.startswith("```") and response.endswith("```"):
                response = response.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
            accepted = self._validate_lessons(json.loads(response), supplied)
            if not accepted:
                self._learning_failures += 1
            self.lessons.extend(accepted)
        except Exception:
            # Optional induction can fail without discarding verified examples.
            # Consuming the batch prevents retry storms on repeated checkpoints.
            self._learning_failures += 1
        self._lesson_index = None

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
                self._cards = cards
            assert self._card_index is not None
            return self._cards, self._card_index

    def _factor_context(self, input: str, budget: int = MAX_CHARS) -> tuple[str, list[str], list[int]]:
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

    def _context(self, input: str) -> tuple[str, list[str], list[int], list[int]]:
        if not self.lessons:
            context, labels, cards = self._factor_context(input)
            return context, labels, cards, []
        with self._index_lock:
            if self._lesson_index is None:
                self._lesson_index = SparseIndex([
                    {"input": row["quote"] + "\n" + row["condition"],
                     "target": self.examples[row["source"]]["target"]} for row in self.lessons
                ])
            lesson_index = self._lesson_index
        scores = lesson_index.scores(query_text(input, self.examples))
        ranked = sorted(range(len(self.lessons)), key=lambda i: (-scores[i], i))
        notes, selected = pack_items([
            (i, f"Learned conditional note (unverified generalization): {self.lessons[i]['condition']}\n"
                f"Source {self.lessons[i]['source']} COMPLETE verified answer: "
                f"{json.dumps(self.examples[self.lessons[i]['source']]['target'], ensure_ascii=False)}\n"
                f"Exact source quotation: {self.lessons[i]['quote']}") for i in ranked
        ], 9000)
        heading = "Source-grounded learned notes; source targets remain authoritative:\n"
        note_context = heading + notes + "\n\n" if notes else ""
        context, labels, cards = self._factor_context(input, MAX_CHARS - len(note_context))
        return note_context + context, labels, cards, selected

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        context, labels, selected, lessons = self._context(input)
        prompt = (
            "Solve the current problem. Memory may contain conditional lessons "
            "induced from verified source quotations during learning. These notes "
            "are hypotheses about applicability, not verified rules; reject a note "
            "if its quote or the current facts do not support it. Exact source "
            "answers and quotations take precedence over generated prose. Check "
            "which facts satisfy the conditions rather than copying a source answer. "
            "The remaining memory separates reusable answer "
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
            "num_learned_lessons": len(self.lessons),
            "selected_lessons": lessons,
            "learning_call_attempts": self._learning_calls,
            "learning_failures": self._learning_failures,
            "undistilled_examples": len(self.examples) - self._learn_cursor,
            "memory_context_chars": len(context),
            "llm_calls": 1,
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        with self._index_lock:
            if add_examples(self.examples, batch_results):
                self._cards = None
                self._card_index = None
            while len(self.examples) - self._learn_cursor >= LEARNING_BATCH:
                stop = self._learn_cursor + LEARNING_BATCH
                self._distill(list(range(self._learn_cursor, stop)))
                self._learn_cursor = stop

    def get_context_length(self) -> int:
        return getattr(self._prompt_local, "context_chars", 0)

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples, "lessons": self.lessons,
                           "learn_cursor": self._learn_cursor,
                           "learning_calls": self._learning_calls,
                           "learning_failures": self._learning_failures}, ensure_ascii=False)

    def set_state(self, state: str) -> None:
        with self._index_lock:
            data = json.loads(state)
            self.examples = data.get("examples", [])
            supplied = {i: self._supplied_quote(i) for i in range(len(self.examples))}
            self.lessons = self._validate_lessons({"lessons": data.get("lessons", [])}, supplied)
            self._learn_cursor = min(len(self.examples), max(0, int(data.get("learn_cursor", 0))))
            self._learning_calls = max(0, int(data.get("learning_calls", 0)))
            self._learning_failures = max(0, int(data.get("learning_failures", 0)))
            self._lesson_index = None
            self._cards = None
            self._card_index = None
