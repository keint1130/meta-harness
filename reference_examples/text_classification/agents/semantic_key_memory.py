"""Learn answer-blind source search keys, separate from verified solver evidence."""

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


def _key_payload(examples: list[dict[str, Any]], sources: list[int]) -> list[dict[str, Any]]:
    index = SparseIndex(examples)
    payload = []
    for source in sources:
        fragments = _fragments(example_text(examples[source]))
        best = sorted(enumerate(fragments), key=lambda p: (
            -sum(index.idf.get(t, 0.0) for t in feature_counts(p[1]))
            / math.sqrt(len(p[1]) + 1), p[0]))[:2]
        payload.append({'source_id': source, 'partial_quotes': [f for _, f in sorted(best)]})
    return payload


def _parse_keys(response: str, payload: list[dict[str, Any]]) -> dict[int, dict[str, str]] | None:
    """Require a complete batch with exact source-bound anchors; prose is fallible."""
    try:
        data = json.loads(response)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get('keys'), list):
        return None
    supplied = {row['source_id']: row['partial_quotes'] for row in payload}
    result = {}
    for row in data['keys']:
        if not isinstance(row, dict):
            return None
        source, quote, description = (row.get('source_id'), row.get('quote'), row.get('description'))
        if (type(source) is not int or source not in supplied or source in result
                or not isinstance(quote, str) or not quote.strip()
                or not any(quote in fragment for fragment in supplied[source])
                or not isinstance(description, str) or not description.strip()
                or len(description) > 400):
            return None
        result[source] = {'quote': quote, 'description': description}
    return result if set(result) == set(supplied) else None


def _key_order(original: list[int], scores: list[float]) -> list[int]:
    if not any(score > 0 for score in scores):
        return original
    rank = {c: r + 1 for r, c in enumerate(original)}
    auxiliary = sorted(range(len(scores)), key=lambda c: (-scores[c], c))
    aux_rank = {c: r + 1 for r, c in enumerate(auxiliary)}
    return sorted(original, key=lambda c: (
        -(1 / rank[c] + (1 / aux_rank[c] if scores[c] > 0 else 0)), rank[c]))


class SemanticKeyMemory(MemorySystem):
    """Generate source descriptions at learning time and retrieve verified answers."""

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
        self.keys: dict[int, dict[str, str]] = {}
        self._attempted_sources = 0
        self._learning_calls = 0
        self._learning_failures = 0
        self._key_index: SparseIndex | None = None
        self._key_sources: list[int] = []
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
                self._key_sources = sorted(self.keys)
                self._key_index = SparseIndex([
                    {'input': self.keys[source]['quote'] + '\n' + self.keys[source]['description']}
                    for source in self._key_sources])
                self._source_bundles = [set(bundles[ex['target']]) for ex in self.examples]
                self._cards = cards
            assert self._card_index is not None
            return self._cards, self._card_index

    def _context(self, input: str) -> tuple[str, list[str], list[int]]:
        self._prompt_local.title_matches = []
        self._prompt_local.key_matches = []
        cards, index = self._ensure_cards()
        if not cards:
            return "", [], []
        vector = index.vector(feature_counts(query_text(input, self.examples)))
        scores = [dot(vector, factor) for factor in self._factor_vectors]
        assert self._title_index is not None
        title_scores = self._title_index.scores(query_text(input, self.examples))
        ranked = _bridge_order(scores, title_scores)
        assert self._key_index is not None
        key_scores = self._key_index.scores(query_text(input, self.examples))
        component_scores = [max((key_scores[j] for j, source in enumerate(self._key_sources)
                                 if card['target'] in self._source_bundles[source]), default=0.0)
                            for card in cards]
        ranked = _key_order(ranked, component_scores)
        self._prompt_local.key_matches = [i for i in ranked if component_scores[i] > 0]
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
        ], MAX_CHARS - len(header) - len(divider) - len(catalogue))
        return header + catalogue + divider + evidence, labels, selected

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        context, labels, selected = self._context(input)
        prompt = (
            "Solve the current problem. Memory ordering also uses answer-blind "
            "source descriptions generated during learning. They are fallible "
            "search keys and are excluded from the evidence below. Memory order "
            "combines a search over source "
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
            "semantic_key_match_indices": getattr(self._prompt_local, "key_matches", []),
            "num_semantic_keys": len(self.keys),
            "learning_llm_calls": self._learning_calls,
            "learning_failures": self._learning_failures,
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        with self._index_lock:
            if add_examples(self.examples, batch_results):
                self._cards = None
                self._card_index = None
                self._title_index = None
                while len(self.examples) - self._attempted_sources >= 8:
                    sources = list(range(self._attempted_sources, self._attempted_sources + 8))
                    self._attempted_sources += 8
                    payload = _key_payload(self.examples, sources)
                    self._learning_calls += 1
                    prompt = (
                        'Create one semantic search key for each supplied source. '
                        'Describe the observable actions, relations, and conditions '
                        'in abstract wording useful for finding similar inputs. '
                        'These are partial quotations. Do not infer missing events, '
                        'guess an answer, or name a dataset. No correct answers '
                        'are supplied. Copy one nonempty exact substring from a '
                        'supplied partial quote as the anchor. Description <=400 '
                        'characters. Return JSON only: {"keys":[{"source_id":0,'
                        '"quote":"exact supplied substring","description":"search description"}]}. '
                        'Include every supplied source_id exactly once.\nSources:\n'
                        + json.dumps(payload, ensure_ascii=False))
                    try:
                        learned = _parse_keys(self.call_llm(prompt), payload)
                    except Exception:
                        learned = None
                    if learned is None:
                        self._learning_failures += 1
                    else:
                        self.keys.update(learned)

    def get_context_length(self) -> int:
        return getattr(self._prompt_local, "context_chars", 0)

    def get_state(self) -> str:
        return json.dumps({'examples': self.examples, 'keys': self.keys,
                           'attempted_sources': self._attempted_sources,
                           'learning_calls': self._learning_calls,
                           'learning_failures': self._learning_failures}, ensure_ascii=False)

    def set_state(self, state: str) -> None:
        with self._index_lock:
            data = json.loads(state)
            self.examples = data.get('examples', [])
            self.keys = {}
            for identifier, key in data.get('keys', {}).items():
                try:
                    source = int(identifier)
                except (ValueError, TypeError):
                    continue
                if not 0 <= source < len(self.examples):
                    continue
                payload = [{'source_id': source, 'partial_quotes': [example_text(self.examples[source])]}]
                parsed = _parse_keys(json.dumps({'keys': [dict(key, source_id=source)]}), payload) if isinstance(key, dict) else None
                if parsed:
                    self.keys.update(parsed)
            self._attempted_sources = max(0, min(len(self.examples), data.get('attempted_sources', 0)))
            self._learning_calls = data.get('learning_calls', 0)
            self._learning_failures = data.get('learning_failures', 0)
            self._cards = None
            self._card_index = None
            self._title_index = None
