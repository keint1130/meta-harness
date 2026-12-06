"""Learn how deeply to inspect memory from source-excluded retrieval audits."""

import hashlib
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
from . import answer_bridge_memory as bridge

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


def _group_fold(example: dict[str, Any]) -> int:
    """All occurrences of the same raw source must leave the index together."""
    digest = hashlib.sha256(example_text(example).encode()).digest()
    return int.from_bytes(digest[:8], "big") % 5


def _recall_quantile(values: list[float]) -> float:
    if not values:
        return 1.0
    rank = min(len(values) - 1, math.ceil(.9 * (len(values) + 1)) - 1)
    return sorted(values)[rank]


def _rank_audits(examples: list[dict[str, Any]], separator: str | None
                 ) -> list[dict[str, Any]]:
    """Audit whole bundles against indexes that never saw their source group.

    These overlapping training-fold measurements are an empirical guide. They
    are neither answer probabilities nor a conformal coverage guarantee.
    """
    records = []
    for fold in range(5):
        fit = [ex for ex in examples if _group_fold(ex) != fold]
        retriever = bridge.AnswerBridgeMemory(lambda _: "{}")
        retriever.examples = fit
        cards, index = retriever._ensure_cards()
        for source, ex in enumerate(examples):
            if _group_fold(ex) != fold:
                continue
            text = query_text(ex["input"], fit)
            vector = index.vector(feature_counts(text))
            scores = [dot(vector, v) for v in retriever._factor_vectors]
            title_scores = retriever._title_index.scores(text)
            ranked = _bridge_order(scores, title_scores)
            ranks = {cards[i]["target"]: (r + 1) / max(1, len(cards))
                     for r, i in enumerate(ranked)}
            truth = _parts(ex["target"], separator)
            known = [ranks[target] for target in truth if target in ranks]
            records.append({
                "source": source, "fold": fold,
                "rank_fraction": max(known, default=1.0),
                "known": len(known), "unknown": len(truth) - len(known),
            })
    return records


class EmpiricalRecallMemory(MemorySystem):
    """Add a learned inspection band without pruning or relabeling candidates."""

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, Any]] = []
        self._cards: list[dict[str, Any]] | None = None
        self._card_index: SparseIndex | None = None
        self._factor_vectors: list[dict[str, float]] = []
        self._bundles: dict[str, list[str]] = {}
        self._separator: str | None = None
        self._title_index: SparseIndex | None = None
        self._audit_records: list[dict[str, Any]] | None = None
        self._audit_cutoff = 1.0
        self._index_lock = threading.Lock()

    def _ensure_audits(self) -> tuple[list[dict[str, Any]], float]:
        with self._index_lock:
            if self._audit_records is None:
                self._audit_records = _rank_audits(self.examples, self._separator)
                self._audit_cutoff = _recall_quantile([
                    row["rank_fraction"] for row in self._audit_records if row["known"]
                ])
            return self._audit_records, self._audit_cutoff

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

    def _context(self, input: str) -> tuple[str, list[str], list[int]]:
        self._prompt_local.title_matches = []
        self._prompt_local.recall_band = []
        self._prompt_local.recall_audit_count = 0
        self._prompt_local.recall_unknown_count = 0
        cards, index = self._ensure_cards()
        if not cards:
            return "", [], []
        vector = index.vector(feature_counts(query_text(input, self.examples)))
        scores = [dot(vector, factor) for factor in self._factor_vectors]
        assert self._title_index is not None
        title_scores = self._title_index.scores(query_text(input, self.examples))
        ranked = _bridge_order(scores, title_scores)
        audits, cutoff = self._ensure_audits()
        width = min(len(cards), math.ceil(cutoff * len(cards)))
        self._prompt_local.recall_audit_count = len(audits)
        self._prompt_local.recall_unknown_count = sum(row["unknown"] for row in audits)
        self._prompt_local.title_matches = [i for i in ranked if title_scores[i] > 0]
        atom_scores = {card["target"]: scores[i] for i, card in enumerate(cards)}
        bundle_order = sorted(self._bundles,
                              key=lambda target: -sum(atom_scores[part] for part in self._bundles[target])
                              / len(self._bundles[target]))
        catalogue, labels = pack_items([
            (target, json.dumps(target, ensure_ascii=False)) for target in bundle_order
        ], 8000)
        header = (
            "Empirical inspection guide from source-group-excluded training audits: "
            f"inspect the first {width} ranked components as an initial recall band, "
            "then scan the remaining cards for omissions. This band estimates "
            "retrieval breadth for previously seen components, not applicability "
            "or answer confidence. Unseen components remain possible. "
            f"Audited sources: {len(audits)}; components absent from their audit "
            f"index: {self._prompt_local.recall_unknown_count}. The band has no "
            "guaranteed coverage on the current problem.\n\n"
            "Observed COMPLETE answer bundles (not an exhaustive answer space):\n"
        )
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
        band = set(ranked[:width])
        self._prompt_local.recall_band = [i for i in selected if i in band]
        return header + catalogue + divider + evidence, labels, selected

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        context, labels, selected = self._context(input)
        prompt = (
            "Solve the current problem. Use the empirical recall band to plan a "
            "broad first inspection, then explicitly check the rest for omitted "
            "components. Band membership does not imply that an answer applies. "
            "Memory order combines a search over source "
            "facts with a separate search over verified answer wording. A wording "
            "match is only a search hint, not evidence that an answer applies. "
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
            "memory_context_chars": len(context),
            "llm_calls": 1,
            "answer_wording_match_indices": getattr(self._prompt_local, "title_matches", []),
            "recall_band_card_indices": getattr(self._prompt_local, "recall_band", []),
            "recall_rank_fraction": self._audit_cutoff,
            "recall_audited_sources": getattr(self._prompt_local, "recall_audit_count", 0),
            "recall_unknown_training_components": getattr(self._prompt_local, "recall_unknown_count", 0),
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        with self._index_lock:
            if add_examples(self.examples, batch_results):
                self._cards = None
                self._card_index = None
                self._title_index = None
                self._audit_records = None
                self._audit_cutoff = 1.0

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
            self._audit_records = None
            self._audit_cutoff = 1.0
