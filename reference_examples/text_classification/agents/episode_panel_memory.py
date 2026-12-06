"""Organize component evidence into panels anchored in the current problem."""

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


def _blocks(text: str) -> list[str]:
    """Preserve contiguous current text without assuming semantic event boundaries."""
    blocks, buffer = [], ""
    for piece in re.split(r"(?<=[.!?。！？;；\n])", text):
        for start in range(0, len(piece), 260):
            fragment = piece[start:start + 260]
            if buffer and len(buffer) + len(fragment) > 520:
                blocks.append(buffer)
                buffer = ""
            buffer += fragment
    if buffer:
        blocks.append(buffer)
    return blocks or [text]


class EpisodePanelMemory(MemorySystem):
    """Allocate evidence across text blocks and reason through each panel."""

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, Any]] = []
        self._cards: list[dict[str, Any]] | None = None
        self._card_index: SparseIndex | None = None
        self._factor_vectors: list[dict[str, float]] = []
        self._bundles: dict[str, list[str]] = {}
        self._separator: str | None = None
        self._source_spans: list[list[tuple[str, dict[str, float]]]] = []
        self._sources: dict[str, list[int]] = {}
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
                self._sources = dict(groups)
                self._source_spans = [
                    [(text, index.vector(feature_counts(text)))
                     for text in _fragments(example_text(ex))]
                    for ex in self.examples
                ]
                self._cards = cards
            assert self._card_index is not None
            return self._cards, self._card_index

    def _panel_order(self, input: str):
        _, index = self._ensure_cards()
        blocks = _blocks(query_text(input, self.examples))
        queries = [index.vector(feature_counts(block)) for block in blocks]
        matches = [[dot(query, vector) for query in queries]
                   for vector in self._factor_vectors]
        owners = [max(range(len(blocks)), key=lambda j: values[j]) for values in matches]
        queues = {j: sorted([i for i, owner in enumerate(owners) if owner == j],
                            key=lambda i: (-matches[i][j], i)) for j in set(owners)}
        order = []
        while any(queues.values()):
            # First let each represented block receive one card, then revisit it.
            for j in sorted(queues, key=lambda j: (
                    -max((matches[i][j] for i in queues[j]), default=-1.0), j)):
                if queues[j]:
                    order.append(queues[j].pop(0))
        return blocks, queries, owners, order

    @staticmethod
    def _render_panels(blocks: list[str], panels: dict[int, list[str]]) -> str:
        return "\n\n".join(
            f"CURRENT TEXT BLOCK {j + 1} (verbatim; boundaries are mechanical):\n"
            f"{blocks[j]}\n\nAssociated component evidence:\n" + "\n\n".join(panels[j])
            for j in sorted(panels)
        )

    def _context(self, input: str) -> tuple[str, list[str], list[dict[str, Any]]]:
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
        divider = "\n\nEvidence organized around the current problem:\n"
        prefix = header + catalogue + divider
        blocks, queries, owners, order = self._panel_order(input)
        panels: dict[int, list[str]] = {}
        selected = []
        for i in order:
            owner = owners[i]
            query = queries[owner]
            atom = cards[i]["target"]
            choices = ((source, text, span_vector)
                       for source in self._sources[atom]
                       for text, span_vector in self._source_spans[source])
            source, text, _ = max(choices, key=lambda item: dot(query, item[2]),
                                  default=(cards[i]["source"], cards[i]["input"], {}))
            item = (f"Component to consider: {json.dumps(atom, ensure_ascii=False)}\n"
                    f"Source {source} COMPLETE correct answer: "
                    f"{json.dumps(self.examples[source]['target'], ensure_ascii=False)}\n"
                    f"Source verbatim span matched to this current block: {text}")
            proposal = {j: list(items) for j, items in panels.items()}
            proposal.setdefault(owner, []).append(item)
            if len(prefix) + len(self._render_panels(blocks, proposal)) <= MAX_CHARS:
                panels = proposal
                selected.append({"card": i, "block": owner, "source": source})
        return prefix + self._render_panels(blocks, panels), labels, selected

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        context, labels, selected = self._context(input)
        prompt = (
            "Solve the complete current problem by reviewing its text-block panels. "
            "For each block, identify the circumstances that require an answer "
            "component and compare the associated source evidence. After reviewing "
            "every part of the full problem, reconcile the components across blocks: "
            "carry necessary conditions across block boundaries, combine independent "
            "requirements, and remove duplicate components. Text boundaries and "
            "card ownership are mechanical retrieval aids, not claims about separate "
            "events, people, or causal attribution. Evidence assigned to one block "
            "may also help another. A component in a source bundle is only weakly "
            "associated with a partial source span. Do not copy an entire bundle "
            "or omit a component simply because its block has no panel. Preserve "
            "applicable spellings and internal punctuation. New answers and new "
            "combinations are allowed.\n\n"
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
            "panel_assignments": selected,
            "num_represented_blocks": len({item["block"] for item in selected}),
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
