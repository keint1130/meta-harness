"""Store directed verified answer edits between nearby complete source cases."""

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


def _edit_partner(source: int, vectors: list[dict[str, float]],
                  bundles: list[set[str]], raw: list[str]) -> int | None:
    nearby = sorted((j for j in range(len(raw))
                     if raw[j] != raw[source] and bundles[j] != bundles[source]),
                    key=lambda j: (-dot(vectors[source], vectors[j]), j))[:8]
    if not nearby:
        return None
    return min(nearby, key=lambda j: (len(bundles[source] ^ bundles[j]),
                                     -dot(vectors[source], vectors[j]), j))


def _edit_record(left: int, right: int, examples: list[dict[str, Any]],
                 bundles: list[set[str]], index: SparseIndex, query: str) -> dict[str, Any]:
    """A directed training association, not a causal counterfactual."""
    from difflib import SequenceMatcher
    source_fragments = [_fragments(example_text(examples[s])) for s in (left, right)]
    vector = index.vector(feature_counts(query))
    quotes = [max(fragments, key=lambda f: dot(vector, index.vector(feature_counts(f))),
                  default='') for fragments in source_fragments]
    # Preserve offsets of changed substrings; disconnected pieces stay separate.
    changes = [{'operation': tag, 'left_span': [a, b], 'right_span': [c, d],
                'left_text': quotes[0][a:b], 'right_text': quotes[1][c:d]}
               for tag, a, b, c, d in SequenceMatcher(None, *quotes, autojunk=False).get_opcodes()
               if tag != 'equal']
    return {'from_source': left, 'to_source': right,
            'from_partial_quote': quotes[0], 'to_partial_quote': quotes[1],
            'quote_changes': changes,
            'from_complete_answer': examples[left]['target'],
            'to_complete_answer': examples[right]['target'],
            'shared_components': sorted(bundles[left] & bundles[right]),
            'removed_components': sorted(bundles[left] - bundles[right]),
            'added_components': sorted(bundles[right] - bundles[left])}


class TargetEditMemory(MemorySystem):
    """Recall transformations of complete answers alongside ordinary factor memory."""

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
        self._edit_partners: list[int | None] = []
        self._source_bundles: list[set[str]] = []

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
                self._source_bundles = [set(bundles[ex['target']]) for ex in self.examples]
                raw = [example_text(ex) for ex in self.examples]
                self._edit_partners = [_edit_partner(i, index.vectors, self._source_bundles, raw)
                                       for i in range(len(self.examples))]
                self._cards = cards
            assert self._card_index is not None
            return self._cards, self._card_index

    def _context(self, input: str) -> tuple[str, list[str], list[int]]:
        self._prompt_local.title_matches = []
        self._prompt_local.edits = []
        cards, index = self._ensure_cards()
        if not cards:
            return "", [], []
        query = query_text(input, self.examples)
        source_scores = index.scores(query)
        anchors = sorted(range(len(self.examples)), key=lambda i: (-source_scores[i], i))
        pairs = []
        seen = set()
        for source in anchors:
            partner = self._edit_partners[source]
            if partner is None or tuple(sorted((source, partner))) in seen:
                continue
            seen.add(tuple(sorted((source, partner))))
            pairs.append((source, partner))
            if len(pairs) == 3:
                break
        records = [_edit_record(a, b, self.examples, self._source_bundles, index, query)
                   for a, b in pairs]
        edit_header = ('Directed answer edits between different observed cases. These are '
                       'associations, not controlled interventions. Quotes are partial; '
                       'a text difference does not prove the cause of an answer change.\n')
        edits, included = pack_items([(i, json.dumps(record, ensure_ascii=False))
                                      for i, record in enumerate(records)], 6000 - len(edit_header))
        prefix = edit_header + edits + '\n\n' if included else ''
        self._prompt_local.edits = [records[i] for i in included]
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
            "Solve the current problem. When a directed case edit is supplied, "
            "compare the changed source facts with its added and removed answer "
            "components, and check whether those distinctions actually hold in "
            "the current problem. Shared components may still be irrelevant. "
            "Do not mechanically apply the edit or treat it as causal proof. "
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
            "directed_edit_records": getattr(self._prompt_local, "edits", []),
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
