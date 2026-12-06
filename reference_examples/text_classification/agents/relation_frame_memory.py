"""Learn source-bound relational role annotations alongside verified factors."""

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
RELATION_CHARS = 7000
TEACH_BATCH = 16
ROLES = ("subject", "predicate", "object", "condition")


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


def _relation_payload(examples: list[dict[str, Any]], sources: list[int]) -> list[dict[str, Any]]:
    """Expose answer-blind partial facts with local salience selection."""
    index = SparseIndex([examples[i] for i in sources])
    payload = []
    for source in sources:
        fragments = _fragments(example_text(examples[source]))
        salient = sorted(enumerate(fragments), key=lambda item: (
            -sum(index.idf.get(t, 0) for t in feature_counts(item[1]))
            / math.sqrt(len(item[1]) + 1), item[0]))[:2]
        payload.append({"source_id": source,
                        "partial_quotes": [text for _, text in sorted(salient)]})
    return payload


def _parse_relations(response: str, payload: list[dict[str, Any]]) -> dict[int, dict[str, Any]] | None:
    """Validate a complete batch, exact anchors, and nonoverlapping core roles."""
    try:
        data = json.loads(response)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get('relations'), list):
        return None
    supplied = {row['source_id']: row['partial_quotes'] for row in payload}
    seen = set()
    learned = {}
    for row in data['relations']:
        if not isinstance(row, dict):
            return None
        source = row.get('source_id')
        if type(source) is not int or source not in supplied or source in seen:
            return None
        seen.add(source)
        quote = row.get('quote')
        fields = {role: row.get(role) for role in ROLES}
        if not isinstance(quote, str) or any(not isinstance(v, str) for v in fields.values()):
            return None
        # Explicit abstention is valid but never fabricates an empty record.
        if quote == '' and all(value == '' for value in fields.values()):
            continue
        if (not quote.strip() or len(quote) > 480
                or not any(quote in text for text in supplied[source])
                or any(not fields[role].strip() for role in ROLES[:3])):
            return None
        spans = {}
        for role, value in fields.items():
            if value == '' and role == 'condition':
                continue
            start = quote.find(value)
            if start < 0 or not value.strip():
                return None
            end = start + len(value)
            if role != 'condition' and any(
                start < b and a < end for a, b in spans.values()
            ):
                return None
            spans[role] = [start, end]
        learned[source] = {'quote': quote, 'roles': spans}
    return learned if seen == set(supplied) else None


def _restore_relation(source: int, frame: Any, examples: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    """Revalidate stored offsets against the raw source before reuse."""
    if not isinstance(frame, dict) or not isinstance(frame.get('quote'), str):
        return {}
    quote = frame['quote']
    spans = frame.get('roles')
    if not isinstance(spans, dict) or set(spans) - set(ROLES):
        return {}
    row = {'source_id': source, 'quote': quote}
    for role in ROLES:
        span = spans.get(role)
        if span is None and role == 'condition':
            row[role] = ''
            continue
        if (not isinstance(span, list) or len(span) != 2
                or any(type(i) is not int for i in span)
                or not 0 <= span[0] < span[1] <= len(quote)):
            return {}
        row[role] = quote[span[0]:span[1]]
    payload = [{'source_id': source, 'partial_quotes': [example_text(examples[source])]}]
    result = _parse_relations(json.dumps({'relations': [row]}), payload)
    return result or {}


class RelationFrameMemory(MemorySystem):
    """Annotate who did what to what, with an optional quoted qualification."""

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
        self.relations: dict[int, dict[str, Any]] = {}
        self._attempted_sources = 0
        self._learning_calls = 0
        self._learning_failures = 0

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
        self._prompt_local.relation_sources = []
        cards, index = self._ensure_cards()
        if not cards:
            return "", [], []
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
        # Structured annotations have their own deduplicated, source-bound table.
        # A source is offered once even when several components refer to it.
        relation_order = list(dict.fromkeys(cards[i]['source'] for i in ranked))
        relation_items = []
        for source in relation_order:
            if source not in self.relations:
                continue
            frame = self.relations[source]
            relation_items.append((source,
                f"Source {source} COMPLETE correct answer: "
                + json.dumps(self.examples[source]['target'], ensure_ascii=False)
                + "\nExact source quotation with fallible role annotations: "
                + json.dumps(frame['quote'], ensure_ascii=False)
                + "\nQuoted role values (condition omitted if not extracted): "
                + json.dumps({role: frame['quote'][start:end]
                              for role, (start, end) in frame['roles'].items()},
                             ensure_ascii=False)))
        relation_header = "\n\nSource relation records (annotations are not verified rules):\n"
        relation_budget = min(RELATION_CHARS, max(0, MAX_CHARS - len(header)
            - len(divider) - len(catalogue) - len(relation_header)))
        relation_text, relation_sources = pack_items(relation_items, relation_budget)
        relation_section = relation_header + relation_text if relation_sources else ""
        self._prompt_local.relation_sources = relation_sources
        evidence, selected = pack_items([
            (i, f"Answer component: {json.dumps(cards[i]['target'], ensure_ascii=False)}\n"
                f"Sources with this component: {cards[i]['support_count']}; "
                f"sources with it alone: {cards[i]['solo_support']}\n"
                f"Source {cards[i]['source']} COMPLETE correct answer: "
                f"{json.dumps(cards[i]['source_bundle'], ensure_ascii=False)}\n"
                f"Source verbatim evidence fragment: {cards[i]['input']}")
            for i in ranked
        ], MAX_CHARS - len(header) - len(divider) - len(catalogue) - len(relation_section))
        return header + catalogue + divider + evidence + relation_section, labels, selected

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        context, labels, selected = self._context(input)
        prompt = (
            "Solve the current problem. Source relation records annotate exact "
            "quotation spans as subject, predicate, object, and optional condition. "
            "Compare these roles and qualifications with the current facts; the "
            "same action word can involve different participants or objects. "
            "These role assignments are fallible generated interpretations, "
            "not verified applicability rules. An omitted condition means none "
            "was extracted from that partial quote, not that none exists. "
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
            "relation_sources": getattr(self._prompt_local, "relation_sources", []),
            "num_learned_relations": len(self.relations),
            "learning_llm_calls": self._learning_calls,
            "learning_failures": self._learning_failures,
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        with self._index_lock:
            if add_examples(self.examples, batch_results):
                self._cards = None
                self._card_index = None
                self._title_index = None
                while len(self.examples) - self._attempted_sources >= TEACH_BATCH:
                    sources = list(range(self._attempted_sources,
                                         self._attempted_sources + TEACH_BATCH))
                    # Consume failed attempts too; repeated learning/checkpoint
                    # replay must not silently repeat expensive calls.
                    self._attempted_sources += TEACH_BATCH
                    payload = _relation_payload(self.examples, sources)
                    self._learning_calls += 1
                    prompt = (
                        'Extract one observable subject-predicate-object relation '
                        'and an optional explicit condition for each supplied source. '
                        'Use only a single supplied partial quotation per source; '
                        'copy a nonempty exact substring as quote, at most 480 characters. '
                        'Every role value must be an exact substring of that quote. '
                        'The subject, predicate, and object spans must not overlap. '
                        'Keep explicit qualifiers, negations, and participant identities. '
                        'Do not infer answers, missing events, causal rules, or missing '
                        'conditions. Use condition="" when absent. If no clear relation '
                        'is present, abstain with quote and all four roles equal to "". '
                        'Include every source_id exactly once. Return JSON only: '
                        '{"relations":[{"source_id":0,"quote":"exact source text",'
                        '"subject":"exact subject","predicate":"exact action or relation",'
                        '"object":"exact object","condition":"exact qualifier or empty"}]}'
                        '\nSources:\n' + json.dumps(payload, ensure_ascii=False))
                    try:
                        learned = _parse_relations(self.call_llm(prompt), payload)
                    except Exception:
                        learned = None
                    if learned is None:
                        self._learning_failures += 1
                    else:
                        self.relations.update(learned)

    def get_context_length(self) -> int:
        return getattr(self._prompt_local, "context_chars", 0)

    def get_state(self) -> str:
        return json.dumps({'examples': self.examples, 'relations': self.relations,
                           'attempted_sources': self._attempted_sources,
                           'learning_calls': self._learning_calls,
                           'learning_failures': self._learning_failures}, ensure_ascii=False)

    def set_state(self, state: str) -> None:
        with self._index_lock:
            data = json.loads(state)
            self.examples = data.get('examples', [])
            self.relations = {}
            for key, frame in data.get('relations', {}).items():
                try:
                    source = int(key)
                except (ValueError, TypeError):
                    continue
                if 0 <= source < len(self.examples):
                    self.relations.update(_restore_relation(source, frame, self.examples))
            self._attempted_sources = max(0, min(len(self.examples), data.get('attempted_sources', 0)))
            self._learning_calls = data.get('learning_calls', 0)
            self._learning_failures = data.get('learning_failures', 0)
            self._cards = None
            self._card_index = None
            self._title_index = None
