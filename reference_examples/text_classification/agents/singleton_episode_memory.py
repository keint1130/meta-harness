"""Delay consolidation of singly witnessed components into partial factor evidence."""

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


class SingletonEpisodeMemory(MemorySystem):
    """Keep singleton episodes intact and consolidate independently repeated components."""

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
        self._singleton_components: set[str] = set()
        self._source_components: list[set[str]] = []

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
                self._source_components = [set(bundles[ex['target']]) for ex in self.examples]
                independent: dict[str, set[str]] = defaultdict(set)
                for ex, parts in zip(self.examples, self._source_components):
                    for part in parts:
                        independent[part].add(example_text(ex))
                self._singleton_components = {part for part, sources in independent.items()
                                              if len(sources) == 1}
                self._cards = cards
            assert self._card_index is not None
            return self._cards, self._card_index

    def _context(self, input: str) -> tuple[str, list[str], list[int]]:
        self._prompt_local.title_matches = []
        self._prompt_local.intact_sources = []
        self._prompt_local.covered_components = []
        cards, index = self._ensure_cards()
        if not cards:
            return "", [], []
        query = query_text(input, self.examples)
        vector = index.vector(feature_counts(query))
        scores = [dot(vector, factor) for factor in self._factor_vectors]
        assert self._title_index is not None
        title_scores = self._title_index.scores(query)
        ranked = _bridge_order(scores, title_scores)
        self._prompt_local.title_matches = [i for i in ranked if title_scores[i] > 0]
        selected: list[int] = []
        complete: set[int] = set()
        covered: set[str] = set()
        pieces: list[str] = []
        used = 0
        for i in ranked:
            card = cards[i]
            if card['target'] in covered:
                continue
            full = card['target'] in self._singleton_components
            source = card['source']
            partial = (f"Component: {json.dumps(card['target'], ensure_ascii=False)}\n"
                       f"Source {source} COMPLETE answer: "
                       f"{json.dumps(card['source_bundle'], ensure_ascii=False)}\n"
                       f"Partial quote: {card['input']}")
            part = (f"Intact singleton episode S{source}\n"
                    f"Input: {example_text(self.examples[source])}\n"
                    f"COMPLETE answer: {json.dumps(card['source_bundle'], ensure_ascii=False)}"
                    if full else partial)
            gap = 2 if pieces else 0
            if used + gap + len(part) > MAX_CHARS and full:
                part, full = partial, False
            if used + gap + len(part) > MAX_CHARS:
                continue
            pieces.append(part)
            used += gap + len(part)
            selected.append(i)
            if full:
                complete.add(source)
                covered.update(self._source_components[source])
            else:
                covered.add(card['target'])
        self._prompt_local.intact_sources = sorted(complete)
        self._prompt_local.covered_components = sorted(covered)
        return "\n\n".join(pieces), [], selected

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        context, labels, selected = self._context(input)
        prompt = (
            "Memory keeps singly witnessed answer components in intact source "
            "episodes until a second distinct raw source supports the component; "
            "repeated components use consolidated partial factor cards. Both pools "
            "share query priority. A partial card can substitute when an intact "
            "episode cannot fit. Compare the full qualifying circumstances of "
            "intact episodes; an episode's complete answer is still case specific. "
            "Solve the current problem. Memory order combines a search over source "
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
            "singleton_components": sorted(self._singleton_components),
            "intact_episode_sources": getattr(self._prompt_local, "intact_sources", []),
            "covered_components": getattr(self._prompt_local, "covered_components", []),
            "num_catalogue_labels": len(labels),
            "num_evidence_cards": len(selected),
            "card_indices": selected,
            "inferred_list_separator": self._separator,
            "num_answer_components": len(self._factor_vectors),
            "memory_context_chars": len(context),
            "llm_calls": 1,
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
