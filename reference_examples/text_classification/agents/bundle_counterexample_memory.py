"""Remember witnessed exceptions to recurring answer-component co-occurrence."""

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


class BundleCounterexampleMemory(MemorySystem):
    """Store paired witnesses that show a recurring bundle is not compulsory."""

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, Any]] = []
        self._cards: list[dict[str, Any]] | None = None
        self._card_index: SparseIndex | None = None
        self._factor_vectors: list[dict[str, float]] = []
        self._counterexamples: list[dict[str, Any]] = []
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
                support = {target: set(ids) for target, ids in groups.items()}
                self._counterexamples = [
                    {"antecedent": a, "consequent": b,
                     "joint": sorted(aa & bb), "separate": sorted(aa - bb)}
                    for a, aa in support.items() for b, bb in support.items()
                    if a != b and len(aa & bb) >= 2 and aa - bb
                ]
                self._bundles = bundles
                self._separator = separator
                self._cards = cards
            assert self._card_index is not None
            return self._cards, self._card_index

    def _factor_context(self, input: str, budget: int) -> tuple[str, list[str], list[int]]:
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

    def _context(self, input: str) -> tuple[str, list[str], list[int], list[dict[str, Any]]]:
        cards, index = self._ensure_cards()
        vector = index.vector(feature_counts(query_text(input, self.examples)))
        scores = {card["target"]: dot(vector, factor)
                  for card, factor in zip(cards, self._factor_vectors)}
        ordered = sorted(
            (rule for rule in self._counterexamples if scores[rule["antecedent"]] > 0),
            key=lambda rule: (-scores[rule["antecedent"]], rule["antecedent"], rule["consequent"]),
        )[:4]
        items = []
        for rule in ordered:
            joint = max(rule["joint"], key=lambda i: (dot(vector, index.vectors[i]), -i))
            separate = max(rule["separate"], key=lambda i: (dot(vector, index.vectors[i]), -i))
            record = {"antecedent": rule["antecedent"], "consequent": rule["consequent"],
                      "joint_source": joint, "separate_source": separate}
            text = (f"Recurring components {json.dumps(rule['antecedent'], ensure_ascii=False)} and "
                    f"{json.dumps(rule['consequent'], ensure_ascii=False)} occur together in "
                    f"{len(rule['joint'])} sources; {len(rule['separate'])} sources contain "
                    "the first without the second. The second is not a necessary training companion.\n")
            for role, source in (("Together", joint), ("Separated", separate)):
                fragments = _fragments(example_text(self.examples[source]))
                fragment = max(fragments, key=lambda value: dot(vector, index.vector(feature_counts(value))), default="")
                text += (f"{role} source {source} COMPLETE correct answer: "
                         f"{json.dumps(self.examples[source]['target'], ensure_ascii=False)}\n"
                         f"Source verbatim evidence fragment: {fragment}\n")
            items.append((record, text.rstrip()))
        panels, selected_pairs = pack_items(items, 6000)
        prefix = ("Witnessed exceptions to bundle completion. These compare training targets; "
                  "a partial source quotation does not prove component-level applicability. "
                  "Check both components independently on the current facts.\n" + panels + "\n\n") if panels else ""
        context, labels, selected = self._factor_context(input, MAX_CHARS - len(prefix))
        return prefix + context, labels, selected, selected_pairs

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        context, labels, selected, pairs = self._context(input)
        prompt = (
            "Solve the current problem. Before transferring components together, "
            "inspect witnessed bundle exceptions: a recurring pair can have verified "
            "sources containing only its first member. This disproves automatic "
            "completion in the training memory; it neither excludes nor requires the "
            "second member in the current problem. Decide each member from current "
            "facts. No component is promoted or suppressed by these comparisons. "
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
            "bundle_counterexamples": pairs,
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
