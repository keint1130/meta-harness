"""Retrieve through a bipartite graph of sources and verified answer components."""

import json
import math
import threading
from collections import defaultdict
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


class SourceGraphMemory(MemorySystem):
    """Restart a source/component walk at the current query's source matches."""

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, Any]] = []
        self._cards: list[dict[str, Any]] | None = None
        self._card_index: SparseIndex | None = None
        self._bundles: dict[str, list[str]] = {}
        self._separator: str | None = None
        self._sources: dict[str, list[int]] = {}
        self._source_parts: list[list[str]] = []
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
                cards = [{"target": target} for target in groups]
                self._card_index = index
                self._bundles = bundles
                self._separator = separator
                self._sources = dict(groups)
                self._source_parts = [bundles[ex["target"]] for ex in self.examples]
                self._cards = cards
            assert self._card_index is not None
            return self._cards, self._card_index

    def _walk(self, query: str, index: SparseIndex) -> tuple[list[float], list[float], list[float]]:
        seed = [max(0.0, score) for score in index.scores(query)]
        total = sum(seed) or 1.0
        seed = [score / total for score in seed]
        source = seed
        for _ in range(2):
            masses = {
                atom: sum(source[i] / len(self._source_parts[i]) for i in indices)
                / math.sqrt(len(indices))
                for atom, indices in self._sources.items()
            }
            bridge = [0.0] * len(source)
            for atom, mass in masses.items():
                for i in self._sources[atom]:
                    bridge[i] += mass / len(self._sources[atom])
            norm = sum(bridge) or 1.0
            source = [(seed[i] + bridge[i] / norm) / 2.0 for i in range(len(source))]
        scores = [sum(source[i] / len(self._source_parts[i]) for i in indices)
                  / math.sqrt(len(indices)) for indices in self._sources.values()]
        return scores, seed, source

    def _quote(self, source: int, query: dict[str, float], index: SparseIndex) -> str:
        text = example_text(self.examples[source])
        windows = [text[start:start + 380] for start in range(0, len(text), 190)] or [""]
        return max(windows, key=lambda text: dot(query, index.vector(feature_counts(text))))

    def _context(self, input: str) -> tuple[str, list[str], list[dict[str, Any]]]:
        cards, index = self._ensure_cards()
        if not cards:
            return "", [], []
        query = query_text(input, self.examples)
        vector = index.vector(feature_counts(query))
        scores, seed, source_mass = self._walk(query, index)
        ranked = sorted(range(len(cards)), key=lambda i: (-scores[i], i))
        atom_scores = {card["target"]: scores[i] for i, card in enumerate(cards)}
        bundle_order = sorted(self._bundles,
                              key=lambda target: -sum(atom_scores[part] for part in self._bundles[target])
                              / len(self._bundles[target]))
        catalogue, labels = pack_items([
            (target, json.dumps(target, ensure_ascii=False)) for target in bundle_order
        ], 8000)
        header = "Observed COMPLETE answer bundles (not an exhaustive answer space):\n"
        divider = "\n\nGraph paths: matching source -> shared component -> component witness:\n"
        items = []
        for i in ranked:
            atom = cards[i]["target"]
            witness = max(self._sources[atom], key=lambda j: source_mass[j])
            paths = [(seed[j] / len(self._source_parts[j]) / len(self._sources[shared]), j, shared)
                     for shared in self._source_parts[witness] for j in self._sources[shared]]
            _, origin, shared = max(paths, key=lambda path: (path[0], -path[1], path[2]))
            content = (
                f"Candidate component: {json.dumps(atom, ensure_ascii=False)}\n"
                f"Path: source {origin} -> shared component {json.dumps(shared, ensure_ascii=False)} "
                f"-> source {witness} -> candidate component\n"
                f"Source {origin} complete answer: "
                f"{json.dumps(self.examples[origin]['target'], ensure_ascii=False)}\n"
                f"Verbatim source window: {self._quote(origin, vector, index)}"
            )
            if witness != origin:
                content += (
                    f"\nWitness {witness} complete answer: "
                    f"{json.dumps(self.examples[witness]['target'], ensure_ascii=False)}\n"
                    f"Verbatim witness window: {self._quote(witness, vector, index)}"
                )
            items.append(({"component": atom, "origin": origin, "shared": shared,
                           "witness": witness}, content))
        evidence, selected = pack_items(items, MAX_CHARS - len(header) - len(divider) - len(catalogue))
        return header + catalogue + divider + evidence, labels, selected

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        context, labels, selected = self._context(input)
        prompt = (
            "Solve the current problem. Memory candidates come from a graph walk "
            "that starts at similar training inputs, crosses their verified answer "
            "components, and reaches other sources sharing those components. Paths "
            "expose why a component was retrieved, not a logical implication: a "
            "shared component does not require another component from either source. "
            "Read the source windows and current facts to decide each component "
            "independently. Partial quotations may omit decisive details, and "
            "components from a combined answer have only joint provenance. Assemble "
            "every required component, preserve applicable observed spellings and "
            "internal punctuation, and allow unseen answers or combinations.\n\n"
            f"Memory:\n{context}\n\nProblem:\n{input}\n\n"
            "Honor the problem's answer format inside final_answer. Return JSON: "
            '{"reasoning": "brief explanation", "final_answer": "answer"}'
        )
        response = self.call_llm(prompt)
        self._prompt_local.context_chars = len(context)
        return extract_json_field(response, "final_answer"), {
            "full_response": response,
            "num_catalogue_labels": len(labels),
            "num_graph_paths": len(selected),
            "graph_paths": selected,
            "inferred_list_separator": self._separator,
            "num_answer_components": len(self._sources),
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
