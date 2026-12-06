"""Distill a global solving procedure when the observed component vocabulary grows."""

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


def _teaching_cover(examples: list[dict[str, Any]]) -> tuple[str, list[int]]:
    """Cover diverse verified answers with exact, explicitly partial source excerpts."""
    separator = _separator([ex["target"] for ex in examples])
    index = SparseIndex(examples)
    bundles = [set(_parts(ex["target"], separator)) for ex in examples]
    items = []
    for i, ex in enumerate(examples):
        fragments = _fragments(example_text(ex))
        scored = sorted(enumerate(fragments), key=lambda p: (
            -sum(index.idf.get(t, 0) for t in feature_counts(p[1]))
            / math.sqrt(len(p[1]) + 1), p[0]))[:2]
        # Separate fragments remain separate quotations, never joined as a fact.
        items.append(json.dumps({"source_id": i,
                                 "partial_input_fragments": [f for _, f in sorted(scored)],
                                 "complete_answer": ex["target"]}, ensure_ascii=False))
    selected = []
    covered: set[str] = set()
    remaining = set(range(len(examples)))
    used = 0
    while remaining:
        feasible = [i for i in remaining
                    if used + len(items[i]) + (2 if selected else 0) <= 12000]
        if not feasible:
            break
        chosen = max(feasible, key=lambda i: (
            len(bundles[i] - covered) / (len(items[i]) + 2),
            len(bundles[i] - covered), -i))
        selected.append(chosen)
        covered.update(bundles[chosen])
        used += len(items[chosen]) + (2 if len(selected) > 1 else 0)
        remaining.remove(chosen)
    return "\n\n".join(items[i] for i in selected), selected


def _parse_rubric(response: str, supplied: list[int]) -> dict[str, Any] | None:
    try:
        text = response.strip()
        if text.startswith("```") and text.endswith("```"):
            text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
        data = json.loads(text)
    except (ValueError, IndexError):
        return None
    if not isinstance(data, dict):
        return None
    procedure, sources = data.get("procedure"), data.get("source_ids")
    if (not isinstance(procedure, str) or not 1 <= len(procedure.strip()) <= 1600
            or not isinstance(sources, list) or len(sources) < 2
            or any(type(i) is not int or i not in supplied for i in sources)
            or len(set(sources)) != len(sources)):
        return None
    return {"procedure": procedure.strip(), "source_ids": sources}


class InducedRubricMemory(MemorySystem):
    """Keep verified bridge evidence and a revisable cross-example procedure."""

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
        self.rubric: dict[str, Any] | None = None
        self._last_attempt_components = 0
        self._learning_calls = 0
        self._learning_failures = 0

    def _distill(self, component_count: int) -> None:
        teaching, supplied = _teaching_cover(self.examples)
        # Persist the attempt even on failure; repeated batches cannot retry it.
        self._last_attempt_components = component_count
        if len(supplied) < 2:
            return
        previous = self.rubric["procedure"] if self.rubric else ""
        prompt = (
            "Infer a concise reusable SOLVING PROCEDURE from these verified examples. "
            "Describe how to analyze inputs, distinguish necessary from incidental "
            "conditions, and assemble the requested complete answer. Replace the "
            "previous procedure; do not merely append to it. Learn transferable "
            "reasoning steps, not a list of labels, case-specific names, a frequency "
            "prior, or universal rules inferred from co-occurrence. Excerpts are "
            "partial; absent details cannot establish a negative. Cite at least two "
            "distinct supplied source IDs motivating the procedure. Do not generate "
            "new training examples or answers. The result remains a fallible hypothesis.\n\n"
            f"Previous procedure:\n{previous}\n\nVerified examples:\n{teaching}\n\n"
            'Return JSON: {"procedure":"at most 1600 characters", "source_ids":[0,1]}'
        )
        self._learning_calls += 1
        try:
            accepted = _parse_rubric(self.call_llm(prompt), supplied)
            if accepted:
                self.rubric = accepted
            else:
                self._learning_failures += 1
        except Exception:
            self._learning_failures += 1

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
        cards, index = self._ensure_cards()
        if not cards:
            return "", [], []
        prefix = ("Learned cross-example solving procedure (fallible; current facts "
                  "and instructions take precedence):\n" + self.rubric["procedure"]
                  + "\n\n") if self.rubric else ""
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
        ], MAX_CHARS - len(prefix) - len(header) - len(divider) - len(catalogue))
        return prefix + header + catalogue + divider + evidence, labels, selected

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        context, labels, selected = self._context(input)
        prompt = (
            "Solve the current problem. If a learned procedure is supplied, use it "
            "as a revisable plan for analyzing the current facts and assembling the "
            "answer. It is generated advice, not verified evidence or a constraint "
            "on allowed answers. Memory order combines a search over source "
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
            "has_learned_rubric": self.rubric is not None,
            "learning_llm_calls": self._learning_calls,
            "learning_failures": self._learning_failures,
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        with self._index_lock:
            if add_examples(self.examples, batch_results):
                self._cards = None
                self._card_index = None
                self._title_index = None
                separator = _separator([ex["target"] for ex in self.examples])
                count = len({part for ex in self.examples
                             for part in _parts(ex["target"], separator)})
                if count >= max(8, 2 * self._last_attempt_components):
                    self._distill(count)

    def get_context_length(self) -> int:
        return getattr(self._prompt_local, "context_chars", 0)

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples, "rubric": self.rubric,
                           "last_attempt_components": self._last_attempt_components,
                           "learning_calls": self._learning_calls,
                           "learning_failures": self._learning_failures}, ensure_ascii=False)

    def set_state(self, state: str) -> None:
        with self._index_lock:
            data = json.loads(state)
            self.examples = data.get("examples", [])
            saved = data.get("rubric")
            self.rubric = _parse_rubric(json.dumps(saved), list(range(len(self.examples))))
            self._last_attempt_components = data.get("last_attempt_components", 0)
            self._learning_calls = data.get("learning_calls", 0)
            self._learning_failures = data.get("learning_failures", 0)
            self._cards = None
            self._card_index = None
            self._title_index = None
