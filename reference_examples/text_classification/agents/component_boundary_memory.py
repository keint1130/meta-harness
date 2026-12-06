"""Ground component decisions in supporting and component-absent near misses."""

import json
import math
import threading
from collections import Counter, defaultdict
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field
from ..memory_features import (
    SparseIndex, add_examples, dot, example_text, feature_counts, pack_items, query_text,
)

MAX_CHARS = 30000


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


class ComponentBoundaryMemory(MemorySystem):
    """Learn component boundaries and expose both sides with complete provenance."""

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, Any]] = []
        self._cards: list[dict[str, Any]] | None = None
        self._card_index: SparseIndex | None = None
        self._factor_vectors: list[dict[str, float]] = []
        self._bundles: dict[str, list[str]] = {}
        self._separator: str | None = None
        self._sources: dict[str, list[int]] = {}
        self._rivals: list[list[int]] = []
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
                rivals = []
                for target, indices in groups.items():
                    centroid: Counter[str] = Counter()
                    for i in indices:
                        centroid.update(index.vectors[i])
                    norm = math.sqrt(sum(value * value for value in centroid.values())) or 1.0
                    center = {term: value / norm for term, value in centroid.items()}
                    # Near misses share input cues but lack this component in their
                    # complete verified target. They need not be causally minimal.
                    absent = [i for i, ex in enumerate(self.examples)
                              if target not in bundles[ex["target"]]]
                    nearest = sorted(absent, key=lambda i: (-dot(center, index.vectors[i]), i))[:4]
                    rivals.append(nearest)
                    positive = Counter(term for i in indices for term in index.counts[i])
                    negative = Counter(term for i in nearest for term in index.counts[i])
                    residual = {
                        term: (count / len(indices)) * (count / index.df[term]) * index.idf[term]
                        / (1.0 + negative[term] / max(1, len(nearest)))
                        for term, count in positive.items()
                    }
                    norm = math.sqrt(sum(value * value for value in residual.values())) or 1.0
                    vectors.append({term: value / norm for term, value in residual.items()})
                    cards.append({"target": target})
                self._card_index = index
                self._factor_vectors = vectors
                self._bundles = bundles
                self._separator = separator
                self._sources = dict(groups)
                self._rivals = rivals
                self._cards = cards
            assert self._card_index is not None
            return self._cards, self._card_index

    def _quote(self, source: int, query: dict[str, float], index: SparseIndex) -> str:
        text = example_text(self.examples[source])
        windows = [text[start:start + 520] for start in range(0, len(text), 260)] or [""]
        return max(windows, key=lambda text: dot(query, index.vector(feature_counts(text))))

    def _context(self, input: str) -> tuple[str, list[str], list[dict[str, Any]]]:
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
        divider = "\n\nComponent boundary witnesses (all answers are complete source targets):\n"
        items = []
        for i in ranked:
            atom = cards[i]["target"]
            positive = max(self._sources[atom], key=lambda j: dot(vector, index.vectors[j]))
            negative = max(self._rivals[i], key=lambda j: dot(vector, index.vectors[j]), default=None)
            cues = sorted((term for term in vector if term in self._factor_vectors[i]),
                          key=lambda term: (-vector[term] * self._factor_vectors[i][term], term))[:4]
            content = (
                f"Consider component: {json.dumps(atom, ensure_ascii=False)}\n"
                f"Distinguishing query cues (empirical, not rules): "
                f"{json.dumps([term[2:] for term in cues], ensure_ascii=False)}\n"
                f"WITH component — source {positive} complete answer: "
                f"{json.dumps(self.examples[positive]['target'], ensure_ascii=False)}\n"
                f"Verbatim source window: {self._quote(positive, vector, index)}"
            )
            if negative is not None:
                content += (
                    f"\nWITHOUT component — near-miss source {negative} complete answer: "
                    f"{json.dumps(self.examples[negative]['target'], ensure_ascii=False)}\n"
                    f"Verbatim source window: {self._quote(negative, vector, index)}"
                )
            items.append(({"component": atom, "positive": positive, "negative": negative}, content))
        evidence, selected = pack_items(items, MAX_CHARS - len(header) - len(divider) - len(catalogue))
        return header + catalogue + divider + evidence, labels, selected

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        context, labels, selected = self._context(input)
        prompt = (
            "Solve the current problem using component boundary comparisons. For "
            "each plausible answer component, compare the supporting source with a "
            "similar source whose COMPLETE target omits it. Identify the difference "
            "that actually matters in the current facts before including or excluding "
            "the component. These are observational near misses, not controlled "
            "counterfactuals: omission from a source target is not a universal "
            "exclusion rule, and partial windows may omit decisive facts. Learned "
            "cues are correlations. Components in combined targets have weak, joint "
            "provenance. Check every required component independently, then assemble "
            "the complete answer. Preserve exact answer spellings and internal "
            "punctuation when applicable. New answers and combinations are allowed.\n\n"
            f"Memory:\n{context}\n\nProblem:\n{input}\n\n"
            "Honor the problem's answer format inside final_answer. Return JSON: "
            '{"reasoning": "brief explanation", "final_answer": "answer"}'
        )
        response = self.call_llm(prompt)
        self._prompt_local.context_chars = len(context)
        return extract_json_field(response, "final_answer"), {
            "full_response": response,
            "num_catalogue_labels": len(labels),
            "num_boundary_pairs": len(selected),
            "boundary_sources": selected,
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
