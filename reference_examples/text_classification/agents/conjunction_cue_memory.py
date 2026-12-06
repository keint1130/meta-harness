"""Learn nonlinear cue conjunctions and expose their empirical source support."""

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


def _fit_conjunctions(examples, cards, index, bundles):
    """Keep cue intersections whose precision exceeds either marginal cue."""
    labels = [set(bundles[ex['target']]) for ex in examples]
    postings = defaultdict(set)
    for source, counts in enumerate(index.counts):
        for term in counts:
            postings[term].add(source)
    rules = {}
    for card_id, card in enumerate(cards):
        positives = {i for i, parts in enumerate(labels) if card['target'] in parts}
        if len(positives) < 2:
            continue
        candidates = []
        for term, sources in postings.items():
            hits = len(sources & positives)
            if hits >= 2 and len(sources) < len(labels):
                precision = hits / len(sources)
                candidates.append((hits * precision, precision, term, sources))
        candidates.sort(key=lambda row: (-row[0], -row[1], row[2]))
        pool, signatures = [], set()
        for _, precision, term, sources in candidates:
            signature = frozenset(sources)
            if signature not in signatures:
                pool.append((term, sources, precision))
                signatures.add(signature)
            if len(pool) == 16:
                break
        choices = []
        for a, (left, left_ids, lp) in enumerate(pool):
            for right, right_ids, rp in pool[a + 1:]:
                sources = left_ids & right_ids
                hits = len(sources & positives)
                precision = hits / len(sources) if sources else 0.0
                if (hits < 2 or sources in (left_ids, right_ids)
                        or precision <= max(lp, rp)):
                    continue
                choices.append((hits * precision, (left, right), sources,
                                hits, precision, max(lp, rp)))
        if choices:
            choices.sort(key=lambda row: (-row[0], -row[4], row[1]))
            _, terms, sources, hits, precision, marginal = choices[0]
            rules[card_id] = {
                'terms': terms, 'sources': sorted(sources),
                'positive_sources': sorted(sources & positives),
                'hits': hits, 'precision': precision,
                'best_marginal_precision': marginal,
            }
    return rules


class ConjunctionCueMemory(MemorySystem):
    """Retain factor order and annotate matched, training-derived cue interactions."""

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, Any]] = []
        self._cards: list[dict[str, Any]] | None = None
        self._card_index: SparseIndex | None = None
        self._factor_vectors: list[dict[str, float]] = []
        self._bundles: dict[str, list[str]] = {}
        self._separator: str | None = None
        self._index_lock = threading.Lock()
        self._rules: dict[int, dict[str, Any]] = {}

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
                self._rules = _fit_conjunctions(self.examples, cards, index, bundles)
                self._cards = cards
            assert self._card_index is not None
            return self._cards, self._card_index

    def _context(self, input: str) -> tuple[str, list[str], list[int]]:
        self._prompt_local.rule_ids = []
        cards, index = self._ensure_cards()
        if not cards:
            return "", [], []
        counts = feature_counts(query_text(input, self.examples))
        vector = index.vector(counts)
        scores = [dot(vector, factor) for factor in self._factor_vectors]
        ranked = sorted(range(len(cards)), key=lambda i: (-scores[i], i))
        active = [i for i in ranked if i in self._rules
                  and all(term in counts for term in self._rules[i]['terms'])]
        notes = []
        for i in active:
            rule = self._rules[i]
            source = max(rule['positive_sources'],
                         key=lambda s: (dot(vector, index.vectors[s]), -s))
            fragments = _fragments(example_text(self.examples[source]))
            # These can be separate quotations; a document-level conjunction
            # does not establish that the cues describe the same event.
            quotes = list(dict.fromkeys(
                max(fragments, key=lambda text: (term in feature_counts(text),
                                                dot(vector, index.vector(feature_counts(text)))),
                    default='')
                for term in rule['terms']))
            notes.append((i, json.dumps({
                'component': cards[i]['target'],
                'both_cues_present': [term[2:] for term in rule['terms']],
                'matching_sources_with_component': rule['hits'],
                'all_matching_sources': len(rule['sources']),
                'best_single_cue_training_fraction': rule['best_marginal_precision'],
                'source': source, 'complete_source_answer': self.examples[source]['target'],
                'separate_verbatim_source_fragments': quotes,
            }, ensure_ascii=False)))
        rule_text, rule_ids = pack_items(notes, 3000)
        self._prompt_local.rule_ids = rule_ids
        rule_header = 'Empirical document-level cue conjunctions (fallible associations):\n' if rule_text else ''
        rule_section = rule_header + rule_text + ('\n\n' if rule_text else '')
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
        ], MAX_CHARS - len(rule_section) - len(header) - len(divider) - len(catalogue))
        return rule_section + header + catalogue + divider + evidence, labels, selected

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        context, labels, selected = self._context(input)
        prompt = (
            "Solve the current problem. Any cue-conjunction notes show learned "
            "document-level intersections with more precise training support than "
            "either cue alone. They can generalize poorly and are not rules or "
            "calibrated probabilities. Check whether both cues concern the same "
            "relevant circumstances; absence of a cue does not exclude an answer. "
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
            "num_learned_conjunctions": len(self._rules),
            "active_rule_card_indices": getattr(self._prompt_local, 'rule_ids', []),
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        with self._index_lock:
            if add_examples(self.examples, batch_results):
                self._cards = None
                self._card_index = None
                self._rules = {}

    def get_context_length(self) -> int:
        return getattr(self._prompt_local, "context_chars", 0)

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, ensure_ascii=False)

    def set_state(self, state: str) -> None:
        with self._index_lock:
            self.examples = json.loads(state).get("examples", [])
            self._cards = None
            self._card_index = None
            self._rules = {}
