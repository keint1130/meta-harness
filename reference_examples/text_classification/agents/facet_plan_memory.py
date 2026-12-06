"""Plan grounded fact spans, then reserve a source witness for each facet."""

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


class FacetPlanMemory(MemorySystem):
    """Use an answer-free planning call to diversify whole-source retrieval."""

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, Any]] = []
        self._cards: list[dict[str, Any]] | None = None
        self._card_index: SparseIndex | None = None
        self._factor_vectors: list[dict[str, float]] = []
        self._bundles: dict[str, list[str]] = {}
        self._separator: str | None = None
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
                self._cards = cards
            assert self._card_index is not None
            return self._cards, self._card_index

    @staticmethod
    def _validate_quotes(response: str, current: str) -> list[str]:
        payload: dict[str, Any] = {}
        for candidate in [response] + re.findall(r"```(?:json)?\s*([\s\S]*?)\s*```", response):
            try:
                value = json.loads(candidate)
            except (json.JSONDecodeError, TypeError):
                continue
            if isinstance(value, dict):
                payload = value
                break
        if not isinstance(payload.get('quotes'), list):
            return []
        quotes = []
        for quote in payload['quotes']:
            if (isinstance(quote, str) and quote.strip() and len(quote) <= 420
                    and quote in current and quote not in quotes):
                quotes.append(quote)
            if len(quotes) == 4:
                break
        return quotes

    def _source_order(self, input: str, quotes: list[str]) -> list[int]:
        _, index = self._ensure_cards()
        scores = index.scores(query_text(input, self.examples))
        selected = []
        # Each fact facet reserves its best positive-overlap witness before the
        # complete-query ranking fills the remaining space. No generated labels
        # or unverified search terms are admitted into the retrieval query.
        for quote in quotes:
            facet_scores = index.scores(quote)
            source = max(range(len(self.examples)), key=lambda i: (facet_scores[i], -i), default=None)
            if source is not None and facet_scores[source] > 0 and source not in selected:
                selected.append(source)
        selected.extend(i for i in sorted(range(len(self.examples)), key=lambda i: (-scores[i], i))
                        if i not in selected)
        return selected

    def _source_item(self, source: int) -> str:
        example = self.examples[source]
        return (f"Source {source} COMPLETE correct answer: "
                f"{json.dumps(example['target'], ensure_ascii=False)}\n"
                f"COMPLETE source problem:\n{example_text(example)}")

    def _context(self, input: str, quotes: list[str] | None = None) -> tuple[str, list[str], list[int]]:
        cards, index = self._ensure_cards()
        if not cards:
            return "", [], []
        vector = index.vector(feature_counts(query_text(input, self.examples)))
        scores = [dot(vector, factor) for factor in self._factor_vectors]
        atom_scores = {card["target"]: scores[i] for i, card in enumerate(cards)}
        bundle_order = sorted(self._bundles,
                              key=lambda target: -sum(atom_scores[part] for part in self._bundles[target])
                              / len(self._bundles[target]))
        catalogue, labels = pack_items([
            (target, json.dumps(target, ensure_ascii=False)) for target in bundle_order
        ], 8000)
        header = "Observed COMPLETE answer bundles (not an exhaustive answer space):\n"
        divider = "\n\nWhole source witnesses, reserving one match per planned fact span:\n"
        evidence, selected = pack_items([
            (i, self._source_item(i)) for i in self._source_order(input, quotes or [])
        ], MAX_CHARS - len(header) - len(divider) - len(catalogue))
        return header + catalogue + divider + evidence, labels, selected

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        quotes: list[str] = []
        calls = 1
        status = "cold_start"
        if self.examples:
            current = query_text(input, self.examples)
            planning_prompt = (
                "Select up to four distinct fact spans essential for solving the "
                "problem. Copy each span EXACTLY from the problem, at most 420 "
                "characters per span. Keep relevant relationships, qualifications "
                "and negations together. Choose complementary facts rather than "
                "repeating the topic or the answer-format instructions. This is "
                "retrieval planning: do not propose an answer or invent search terms.\n\n"
                f"Problem facts:\n{current}\n\n"
                'Return JSON: {"quotes": ["exact fact span", "another exact fact span"]}'
            )
            calls += 1
            try:
                quotes = self._validate_quotes(self.call_llm(planning_prompt), current)
                status = "valid" if quotes else "empty_or_invalid"
            except Exception:
                # Retrieval planning is optional; preserve the solver path when
                # the planning provider fails, without retrying or fabricating facts.
                status = "planner_failed"
        context, labels, selected = self._context(input, quotes)
        prompt = (
            "Solve the complete current problem. Memory contains full training "
            "sources retrieved partly through complementary exact fact spans and "
            "partly through the whole problem. A retrieved case may support only "
            "one aspect. Compare its complete facts and answer before applying an "
            "analogy; consider all current facts, including ones retrieval planning "
            "may have missed. Determine each required answer component independently "
            "and avoid copying unsupported components from a source bundle. "
            "Preserve useful observed spellings. New answers and combinations are allowed.\n\n"
            f"Memory:\n{context}\n\nProblem:\n{input}\n\n"
            "Honor the problem's answer format inside final_answer. Return JSON: "
            '{"reasoning": "brief explanation", "final_answer": "answer"}'
        )
        response = self.call_llm(prompt)
        self._prompt_local.context_chars = len(context)
        return extract_json_field(response, "final_answer"), {
            "full_response": response,
            "num_catalogue_labels": len(labels),
            "num_whole_sources": len(selected),
            "source_indices": selected,
            "planned_quotes": quotes,
            "planner_status": status,
            "inferred_list_separator": self._separator,
            "num_answer_components": len(self._factor_vectors),
            "memory_context_chars": len(context),
            "llm_calls": calls,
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
