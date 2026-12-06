"""Synthesize independent proposals from source-disjoint evidence views."""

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


def _partition_views(cards: list[dict[str, Any]], selected: list[int],
                     rendered: dict[int, str],
                     source_keys: dict[int, str] | None = None) -> list[list[int]]:
    """Keep all cards from a source together and balance view characters."""
    groups: dict[Any, list[int]] = {}
    for i in selected:
        source = cards[i]['source']
        identity = source_keys[source] if source_keys is not None else source
        groups.setdefault(identity, []).append(i)
    views: list[list[int]] = [[], []]
    costs = [0, 0]
    for group in groups.values():
        side = min(range(2), key=lambda j: (costs[j], j))
        views[side].extend(group)
        costs[side] += sum(len(rendered[i]) + 2 for i in group)
    return views


class IndependentViewsMemory(MemorySystem):
    """Use independent evidence proposals, then reconcile against the full input."""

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

    def _views(self, input: str) -> tuple[list[str], list[list[int]]]:
        cards, _ = self._ensure_cards()
        _, _, selected = self._context(input)
        rendered = {
            i: (f"Component: {json.dumps(cards[i]['target'], ensure_ascii=False)}\n"
                f"Source {cards[i]['source']} COMPLETE answer: "
                f"{json.dumps(cards[i]['source_bundle'], ensure_ascii=False)}\n"
                f"Verbatim partial quotation: {cards[i]['input']}")
            for i in selected
        }
        source_keys = {cards[i]['source']: example_text(self.examples[cards[i]['source']])
                       for i in selected}
        groups = _partition_views(cards, selected, rendered, source_keys)
        panels, panel_ids = [], []
        for group in groups:
            # Pack source groups atomically, preserving source disjointness even
            # when a source supports many cards or the panel limit is reached.
            sources: dict[str, list[int]] = {}
            for i in group:
                sources.setdefault(source_keys[cards[i]['source']], []).append(i)
            panel, source_ids = pack_items([
                (source, '\n\n'.join(rendered[i] for i in ids))
                for source, ids in sources.items()
            ], 15000)
            panels.append(panel)
            panel_ids.append([i for source in source_ids for i in sources[source]])
        return panels, panel_ids

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        panels, panel_ids = self._views(input)
        proposals = []
        calls = 0
        prompt_sizes = []
        statuses = []
        responses = []
        if all(panel_ids):
            for view, panel in enumerate(panels):
                # Each proposal sees only its own panel and the original input.
                proposal_prompt = (
                    'Independently solve the current problem using this partial '
                    'view of source-bound evidence. Other evidence may be absent. '
                    'Identify applicable answer components and decisive conditions, '
                    'and state uncertainty or possible omissions. A component in a '
                    'combined source answer is not separately proven by a partial '
                    'quotation. Unseen answers are allowed. Do not infer that a '
                    'component is inapplicable merely because it is absent here.\n\n'
                    f'Evidence view:\n{panel}\n\nProblem:\n{input}\n\n'
                    'Return JSON: {"reasoning": "conditions, source references and uncertainty", '
                    '"final_answer": "proposed answer in requested format"}'
                )
                calls += 1
                prompt_sizes.append(len(proposal_prompt))
                try:
                    response = self.call_llm(proposal_prompt)
                    answer = extract_json_field(response, 'final_answer')
                    reasoning = extract_json_field(response, 'reasoning')
                    statuses.append('accepted' if answer or reasoning else 'invalid_response')
                    responses.append(response)
                    if answer or reasoning:
                        note = json.dumps({
                            'view': view,
                            'source_ids': sorted({self._cards[i]['source'] for i in panel_ids[view]}),
                            'proposed_answer': answer[:1200],
                            'reasoning': reasoning[:1200],
                        }, ensure_ascii=False)
                        # Notes are advisory and may be dropped if unusually large.
                        proposals.append((view, note))
                except Exception as exc:
                    statuses.append('proposal_error:' + type(exc).__name__)
                    responses.append('')
        notes, note_ids = pack_items(proposals, 6000)
        note_header = '\n\nIndependent, unverified proposals:\n' if notes else ''
        context, labels, selected = self._context(
            input, MAX_CHARS - len(note_header) - len(notes))
        context += note_header + notes
        prompt = (
            "Solve the current problem independently, reconciling any proposals "
            "made from separate source-disjoint views. They are fallible suggestions, "
            "not votes or verified answers. Recheck each inclusion and omission "
            "against the full original problem and the available source evidence. "
            "Do not automatically union proposals or inherit their uncertainty "
            "as an answer constraint. The memory separates reusable answer "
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
        calls += 1
        prompt_sizes.append(len(prompt))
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
            "view_card_indices": panel_ids,
            "view_context_chars": [len(panel) for panel in panels] if all(panel_ids) else [],
            "view_statuses": statuses,
            "view_responses": responses,
            "included_proposal_views": note_ids,
            "stage_prompt_chars": prompt_sizes,
            "total_prompt_chars": sum(prompt_sizes),
            "proposal_context_chars": len(notes) + len(note_header),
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
