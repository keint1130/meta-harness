"""Compile quote-checked component decisions into canonical complete answers."""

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


def _object(response: str) -> dict[str, Any]:
    """Decode structured auxiliary output; final answers use the shared helper."""
    for candidate in [response] + re.findall(r"```(?:json)?\s*([\s\S]*?)\s*```", response):
        try:
            value = json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(value, dict):
            return value
    return {}


class QuotedDecisionMemory(MemorySystem):
    """Require a complete typed decision ledger before deterministic assembly."""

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

    def _context(self, input: str) -> tuple[str, list[str], dict[str, list[int]]]:
        cards, index = self._ensure_cards()
        if not cards:
            return "", [], {"cards": [], "panel": []}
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
        panel_header = "\n\nDecision panel (component_id and exact spelling):\n"
        panel, panel_ids = pack_items([
            (i, json.dumps({"component_id": i, "component": cards[i]['target']}, ensure_ascii=False))
            for i in ranked[:24]
        ], 4000)
        evidence, selected = pack_items([
            (i, f"Answer component: {json.dumps(cards[i]['target'], ensure_ascii=False)}\n"
                f"Sources with this component: {cards[i]['support_count']}; "
                f"sources with it alone: {cards[i]['solo_support']}\n"
                f"Source {cards[i]['source']} COMPLETE correct answer: "
                f"{json.dumps(cards[i]['source_bundle'], ensure_ascii=False)}\n"
                f"Source verbatim evidence fragment: {cards[i]['input']}")
            for i in ranked
        ], MAX_CHARS - len(header) - len(divider) - len(catalogue) - len(panel_header) - len(panel))
        return header + catalogue + divider + evidence + panel_header + panel, labels, {"cards": selected, "panel": panel_ids}

    def _assemble(self, payload: dict[str, Any], current: str,
                  panel: list[int]) -> tuple[str | None, str]:
        if payload.get("complete") is not True or not panel:
            return None, "incomplete_or_empty_panel"
        decisions = payload.get("decisions")
        if not isinstance(decisions, list):
            return None, "invalid_schema"
        cards, _ = self._ensure_cards()
        allowed = set(panel)
        seen: set[int] = set()
        included: list[str] = []
        for decision in decisions:
            if not isinstance(decision, dict):
                return None, "invalid_decision"
            identifier = decision.get("component_id")
            if (type(identifier) is not int or identifier not in allowed or identifier in seen
                    or type(decision.get("include")) is not bool):
                return None, "invalid_id_or_type"
            seen.add(identifier)
            if decision["include"]:
                quote = decision.get("quote")
                if not isinstance(quote, str) or not quote.strip() or quote not in current:
                    return None, "ungrounded_inclusion"
                included.append(cards[identifier]["target"])
        if seen != allowed or not included:
            return None, "missing_decisions_or_answer"
        if self._separator is None and len(included) != 1:
            return None, "ambiguous_answer_format"
        # Reuse the complete original spelling when its component set matches.
        for target, parts in self._bundles.items():
            if set(parts) == set(included):
                return target, "assembled_observed_bundle"
        return (self._separator or "").join(included), "assembled_new_bundle"

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        context, labels, selection = self._context(input)
        prompt = (
            "Solve the current problem by judging each component in the decision "
            "panel independently. Return one decision for EVERY panel ID, including "
            "excluded components. For every inclusion quote a nonempty exact span "
            "from the CURRENT problem's facts that supports it. A valid quote alone "
            "does not prove applicability: check the actual meaning. Training source "
            "fragments are weak evidence associated with a complete source answer, "
            "not independently proven component rules. Do not quote a training "
            "source as if it were the current problem. Set complete=true ONLY when "
            "the entire requested answer can be expressed by panel components using "
            "the observed list syntax. Set complete=false for unseen components, "
            "other formats, or uncertainty about panel coverage. Always also provide "
            "your complete free-form final_answer honoring the requested format; "
            "that answer is used if the ledger cannot be verified. New answers are allowed.\n\n"
            f"Memory:\n{context}\n\nProblem:\n{input}\n\n"
            'Return JSON: {"complete": true, "decisions": [{"component_id": 0, '
            '"include": true, "quote": "exact current-fact span"}], '
            '"reasoning": "brief explanation", "final_answer": "complete answer"}'
        )
        response = self.call_llm(prompt)
        fallback = extract_json_field(response, "final_answer")
        assembled, status = self._assemble(_object(response), query_text(input, self.examples), selection['panel'])
        self._prompt_local.context_chars = len(context)
        return assembled if assembled is not None else fallback, {
            "full_response": response,
            "num_catalogue_labels": len(labels),
            "num_evidence_cards": len(selection['cards']),
            "card_indices": selection['cards'],
            "panel_indices": selection['panel'],
            "decision_status": status,
            "used_decision_program": assembled is not None,
            "inferred_list_separator": self._separator,
            "num_answer_components": len(self._factor_vectors),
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
