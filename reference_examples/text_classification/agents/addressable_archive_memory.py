"""Expose a compact address directory and page in requested complete sources."""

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


def _requested_sources(response: str, available: list[int]) -> list[int] | None:
    """Accept only a bounded, unique list of visible archive addresses."""
    try:
        ids = json.loads(extract_json_field(response, 'source_ids'))
    except (ValueError, TypeError):
        return None
    if (not isinstance(ids, list) or len(ids) > 8
            or not all(type(source) is int for source in ids)
            or len(set(ids)) != len(ids) or not set(ids) <= set(available)):
        return None
    return ids


class AddressableArchiveMemory(MemorySystem):
    """Resolve model-selected source addresses before an independent final solve."""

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

    def _context(self, input: str, budget: int = MAX_CHARS) -> tuple[str, list[str], list[int]]:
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

    def _directory(self, input: str) -> tuple[str, list[int]]:
        cards, index = self._ensure_cards()
        if not cards:
            return '', []
        vector = index.vector(feature_counts(query_text(input, self.examples)))
        ranked = sorted(range(len(cards)),
                        key=lambda i: (-dot(vector, self._factor_vectors[i]), i))
        # Keep factor diversity rather than filling every address with a source
        # near the same dominant query topic. Addresses refer to whole records.
        sources = list(dict.fromkeys(cards[i]['source'] for i in ranked))
        items = []
        for source in sources:
            ex = self.examples[source]
            quote = max(_fragments(example_text(ex)),
                        key=lambda text: dot(vector, index.vector(feature_counts(text))),
                        default='')
            items.append((source, json.dumps({
                'source_id': source, 'complete_answer': ex['target'],
                'preview_verbatim_fragment': quote,
                'full_source_characters': len(example_text(ex)),
            }, ensure_ascii=False)))
        return pack_items(items, 8000)

    def _expand(self, requested: list[int]) -> tuple[str, list[int]]:
        # Pack whole records atomically. An oversized source is omitted rather
        # than being presented as complete after truncation.
        return pack_items([
            (source, json.dumps({
                'source_id': source,
                'complete_correct_answer': self.examples[source]['target'],
                'complete_source_input': example_text(self.examples[source]),
            }, ensure_ascii=False))
            for source in requested
        ], 10000)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        directory, addresses = self._directory(input)
        calls, selection_prompt_chars = 1, 0
        response_selection = ''
        status = 'empty_archive'
        requested, expanded = [], []
        expansion = ''
        if addresses:
            selection_prompt = (
                'Choose which archived sources require reading in full to resolve '
                'the current problem. The directory contains partial previews and '
                'verified COMPLETE source answers. Request up to eight integer '
                'source_id addresses in priority order, especially where omitted '
                'context could change applicability or answer completeness. This '
                'is a memory read request: do not draft a task answer or invent '
                'addresses. Empty requests are allowed.\n\n'
                f'Archive directory:\n{directory}\n\nCurrent problem:\n{input}\n\n'
                'Return JSON: {"source_ids": [integer source_id addresses]}'
            )
            calls += 1
            selection_prompt_chars = len(selection_prompt)
            try:
                response_selection = self.call_llm(selection_prompt)
                parsed = _requested_sources(response_selection, addresses)
                status = 'accepted' if parsed is not None else 'invalid_request'
                if parsed is not None:
                    requested = parsed
                    expansion, expanded = self._expand(requested)
            except Exception as exc:
                status = 'archive_request_error:' + type(exc).__name__
        expansion_header = '\n\nRequested COMPLETE archive records:\n' if expansion else ''
        context, labels, selected = self._context(
            input, MAX_CHARS - len(expansion_header) - len(expansion))
        context += expansion_header + expansion
        prompt = (
            "Solve the current problem independently after reading any requested "
            "complete archive sources. A separate memory-read pass selected "
            "addresses; it did not solve the problem. Compare complete source "
            "circumstances with current facts and use expanded records to check "
            "qualifiers missing from partial cards. Unrequested sources are not "
            "negative evidence. The memory separates reusable answer "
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
            "memory_context_chars": len(context),
            "llm_calls": calls,
            "archive_status": status,
            "archive_directory_source_ids": addresses,
            "requested_source_ids": requested,
            "expanded_source_ids": expanded,
            "omitted_requested_source_ids": [source for source in requested if source not in expanded],
            "archive_selection_response": response_selection,
            "archive_directory_chars": len(directory),
            "archive_expansion_chars": len(expansion) + len(expansion_header),
            "archive_selection_prompt_chars": selection_prompt_chars,
            "total_prompt_chars": selection_prompt_chars + len(prompt),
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
