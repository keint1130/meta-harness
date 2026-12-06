"""Semantically rerank a lexical component panel before independent solving."""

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
PANEL_CHARS = 12000
PANEL_SIZE = 24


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


def _permutation(response: str, ids: list[int]) -> list[int] | None:
    """Accept a complete permutation; omissions cannot become silent filtering."""
    try:
        order = json.loads(extract_json_field(response, 'ranked_ids'))
    except (ValueError, TypeError):
        return None
    if (not isinstance(order, list) or len(order) != len(ids)
            or not all(type(i) is int for i in order) or set(order) != set(ids)):
        return None
    return order


class SemanticRankMemory(MemorySystem):
    """Use an LLM as a listwise retriever, without drafting a task answer."""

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

    def _panel(self, input: str) -> tuple[str, list[int], list[int]]:
        cards, index = self._ensure_cards()
        vector = index.vector(feature_counts(query_text(input, self.examples)))
        scores = [dot(vector, factor) for factor in self._factor_vectors]
        ranked = sorted(range(len(cards)), key=lambda i: (-scores[i], i))
        panel, ids = pack_items([
            (i, json.dumps({'id': i, 'component': cards[i]['target'],
                           'source': cards[i]['source'],
                           'complete_source_answer': cards[i]['source_bundle'],
                           'verbatim_source_quote': cards[i]['input']}, ensure_ascii=False))
            for i in ranked[:PANEL_SIZE]
        ], PANEL_CHARS)
        return panel, ids, ranked

    def _context(self, input: str, order: list[int] | None = None) -> tuple[str, list[str], list[int]]:
        cards, index = self._ensure_cards()
        if not cards:
            return "", [], []
        vector = index.vector(feature_counts(query_text(input, self.examples)))
        scores = [dot(vector, factor) for factor in self._factor_vectors]
        ranked = sorted(range(len(cards)), key=lambda i: (-scores[i], i))
        if (order is not None and len(order) == len(ranked)
                and all(type(i) is int for i in order) and set(order) == set(ranked)):
            ranked = order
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
        ], MAX_CHARS - len(header) - len(divider) - len(catalogue))
        return header + catalogue + divider + evidence, labels, selected

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        panel, ids, ranked = self._panel(input)
        ranking_response = ''
        rank_prompt_chars = 0
        rank_status = 'insufficient_panel'
        calls = 1
        if len(ids) >= 2:
            rank_prompt = (
                "Rank these memory answer components by semantic applicability to "
                "the current problem, including relevant concepts expressed with "
                "different words. Compare current conditions with the source evidence. "
                "A partial source quotation and a combined source answer do not prove "
                "individual applicability. This is retrieval only: do not draft the "
                "task answer, filter candidates, or add IDs. Return every supplied "
                "integer ID exactly once, most relevant first.\n\n"
                f"Memory panel:\n{panel}\n\nCurrent problem:\n{input}\n\n"
                'Return JSON: {"ranked_ids": [integer IDs in order]}'
            )
            calls += 1
            rank_prompt_chars = len(rank_prompt)
            try:
                ranking_response = self.call_llm(rank_prompt)
                order = _permutation(ranking_response, ids)
                rank_status = 'accepted' if order is not None else 'invalid_response'
                if order is not None:
                    panel_set = set(ids)
                    ranked = order + [i for i in ranked if i not in panel_set]
            except Exception as exc:
                # An optional retriever failure must not prevent the final solve.
                rank_status = 'retriever_error:' + type(exc).__name__
        context, labels, selected = self._context(input, ranked)
        prompt = (
            "Solve the current problem independently. A separate retrieval pass "
            "may have reordered component evidence by semantic relevance. It did "
            "not determine the answer, verify applicability, or exclude unseen "
            "components. Treat its order as a fallible search preference. "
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
            "ranking_status": rank_status,
            "ranking_panel_ids": ids,
            "ranking_full_response": ranking_response,
            "ranking_context_chars": len(panel),
            "ranking_prompt_chars": rank_prompt_chars,
            "total_prompt_chars": rank_prompt_chars + len(prompt),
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
