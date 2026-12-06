"""Review applicability through anonymous target fields before named solving."""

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


def _bridge_order(source_scores: list[float], title_scores: list[float]) -> list[int]:
    """Fuse independent source and answer-text searches without filtering the tail."""
    original = sorted(range(len(source_scores)), key=lambda i: (-source_scores[i], i))
    if not any(title_scores):
        return original
    title = sorted(range(len(title_scores)), key=lambda i: (-title_scores[i], i))
    source_rank = {i: r + 1 for r, i in enumerate(original)}
    title_rank = {i: r + 1 for r, i in enumerate(title)}
    fused = [1 / source_rank[i] + (1 / title_rank[i] if title_scores[i] > 0 else 0)
             for i in range(len(source_scores))]
    return sorted(original, key=lambda i: (-fused[i], source_rank[i], i))


def _parse_review(response: str, expected: list[str], current: str):
    """Require a complete ID ballot and exact current evidence for support."""
    try:
        text = response.strip()
        if text.startswith('```') and text.endswith('```'):
            text = text.split('\n', 1)[1].rsplit('```', 1)[0].strip()
        data = json.loads(text)
        rows = data.get('reviews') if isinstance(data, dict) else None
        if not isinstance(rows, list) or len(rows) != len(expected):
            return None
        allowed, seen = set(expected), set()
        for row in rows:
            if not isinstance(row, dict):
                return None
            key, status, quote = row.get('id'), row.get('status'), row.get('current_quote')
            if not isinstance(key, str) or key not in allowed or key in seen:
                return None
            if status not in ('supported', 'unsupported', 'uncertain'):
                return None
            if not isinstance(quote, str) or len(quote) > 160:
                return None
            if quote and quote not in current:
                return None
            if status == 'supported' and not quote.strip():
                return None
            seen.add(key)
        return rows if seen == allowed else None
    except (ValueError, IndexError, TypeError):
        return None


class AnonymousReviewMemory(MemorySystem):
    """Delay canonical target fields until after a fallible applicability review."""

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, Any]] = []
        self._cards: list[dict[str, Any]] | None = None
        self._card_index: SparseIndex | None = None
        self._factor_vectors: list[dict[str, float]] = []
        self._bundles: dict[str, list[str]] = {}
        self._separator: str | None = None
        self._title_index: SparseIndex | None = None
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
                # Answer wording is a separate searchable representation, never
                # inserted into source inputs or treated as supporting evidence.
                self._title_index = SparseIndex([{"input": card["target"]} for card in cards])
                self._cards = cards
            assert self._card_index is not None
            return self._cards, self._card_index

    def _context(self, input: str, budget: int = MAX_CHARS) -> tuple[str, list[str], list[int]]:
        self._prompt_local.title_matches = []
        cards, index = self._ensure_cards()
        if not cards:
            return "", [], []
        vector = index.vector(feature_counts(query_text(input, self.examples)))
        scores = [dot(vector, factor) for factor in self._factor_vectors]
        assert self._title_index is not None
        title_scores = self._title_index.scores(query_text(input, self.examples))
        ranked = _bridge_order(scores, title_scores)
        self._prompt_local.title_matches = [i for i in ranked if title_scores[i] > 0]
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

    def _anonymous_context(self, selected: list[int]) -> tuple[str, list[int]]:
        cards, _ = self._ensure_cards()
        by_target = {card['target']: f'C{i}' for i, card in enumerate(cards)}
        rows = []
        for i in selected:
            card = cards[i]
            rows.append((i, json.dumps({
                'id': f'C{i}', 'source': card['source'],
                'complete_source_component_ids': [by_target[p] for p in
                                                 self._bundles[card['source_bundle']]],
                'source_quote': card['input'],
            }, ensure_ascii=False)))
        return pack_items(rows, MAX_CHARS)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        context, labels, selected = self._context(input, MAX_CHARS - 3000)
        review_context, review_selected = self._anonymous_context(selected) if selected else ('', [])
        review_response, review_error, rows = '', None, None
        prompt_chars, context_chars = [], []
        if review_selected:
            review_prompt = (
                'Compare each anonymous answer component with the current facts. '
                'The target fields use IDs to delay anchoring on answer names. '
                'Quotations and the current problem may still contain answer words. '
                'Source component co-occurrence is weak association, not proof. '
                'For every record id, judge supported, unsupported, or uncertain. '
                'Referenced source-component IDs without their own records need no review. '
                'Support requires a nonempty exact current-problem quotation of at '
                'most 160 characters. Use an empty current_quote when no exact '
                'support is available. This is a preliminary review, not the answer.\n\n'
                f'Anonymous memory:\n{review_context}\n\nProblem:\n{input}\n\n'
                'Return JSON {"reviews":[{"id":"C0","status":"uncertain",'
                '"current_quote":""}]} with exactly one row for every record id.'
            )
            prompt_chars.append(len(review_prompt))
            context_chars.append(len(review_context))
            try:
                review_response = self.call_llm(review_prompt)
                rows = _parse_review(review_response, [f'C{i}' for i in review_selected],
                                     query_text(input, self.examples))
            except Exception as exc:
                review_error = type(exc).__name__
        note_ids = []
        if rows is not None:
            cards, _ = self._ensure_cards()
            header = '\n\nUnverified anonymous pre-review; reassess every judgment:\n'
            notes, note_ids = pack_items([
                (row['id'], json.dumps({
                    'component': cards[int(row['id'][1:])]['target'],
                    'status': row['status'], 'current_quote': row['current_quote'],
                }, ensure_ascii=False)) for row in rows
            ], MAX_CHARS - len(context) - len(header))
            if notes:
                context += header + notes
        else:
            context, labels, selected = self._context(input)
        prompt = (
            "Solve the current problem. Memory order combines a search over source "
            "facts with a separate search over verified answer wording. A wording "
            "match is only a search hint, not evidence that an answer applies. "
            "A preliminary anonymous-ID review, when present, is unverified advice. "
            "Reassess both its inclusions and exclusions using all current facts; "
            "it cannot restrict the answer vocabulary or veto an unseen answer. "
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
        prompt_chars.append(len(prompt))
        context_chars.append(len(context))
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
            "llm_calls": len(prompt_chars),
            "per_call_prompt_chars": prompt_chars,
            "total_prompt_chars": sum(prompt_chars),
            "per_call_memory_context_chars": context_chars,
            "total_memory_context_chars": sum(context_chars),
            "review_valid": rows is not None,
            "review_response": review_response,
            "review_error": review_error,
            "shown_review_ids": note_ids,
            "reviewed_card_indices": review_selected,
            "answer_wording_match_indices": getattr(self._prompt_local, "title_matches", []),
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        with self._index_lock:
            if add_examples(self.examples, batch_results):
                self._cards = None
                self._card_index = None
                self._title_index = None

    def get_context_length(self) -> int:
        return getattr(self._prompt_local, "context_chars", 0)

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, ensure_ascii=False)

    def set_state(self, state: str) -> None:
        with self._index_lock:
            self.examples = json.loads(state).get("examples", [])
            self._cards = None
            self._card_index = None
            self._title_index = None
