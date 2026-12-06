"""Pack evidence through reversible source-copy patches and complete upgrades."""

import json
import math
import re
import threading
from difflib import SequenceMatcher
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


def _dump(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'))


def _decode_quote(value, anchors):
    """Strictly decode inert literals and slices from earlier literal anchors."""
    if isinstance(value, str):
        return value
    if not isinstance(value, dict):
        raise ValueError('Invalid quotation')
    if set(value) == {'copy'}:
        return anchors[value['copy']]
    if set(value) != {'from', 'pieces'} or not isinstance(value['pieces'], list):
        raise ValueError('Invalid patch')
    anchor = anchors[value['from']]
    decoded = []
    for piece in value['pieces']:
        if isinstance(piece, str):
            decoded.append(piece)
        elif (isinstance(piece, list) and len(piece) == 2
              and all(type(v) is int for v in piece)
              and 0 <= piece[0] < piece[1] <= len(anchor)):
            decoded.append(anchor[piece[0]:piece[1]])
        else:
            raise ValueError('Invalid slice')
    return ''.join(decoded)


def _encode_quote(text, anchors):
    """Use a single earlier literal source as a base, only on actual savings."""
    best = text
    for key, anchor in anchors.items():
        if text == anchor:
            trial = {'copy': key}
            if len(_dump(trial)) < len(_dump(best)):
                best = trial
    for key, anchor in list(anchors.items())[-16:]:
        blocks = [b for b in SequenceMatcher(None, anchor, text, autojunk=False)
                  .get_matching_blocks() if b.size >= 12]
        pieces, end = [], 0
        for start, offset, length in blocks:
            if offset > end:
                pieces.append(text[end:offset])
            pieces.append([start, start + length])
            end = offset + length
        if end < len(text):
            pieces.append(text[end:])
        trial = {'from': key, 'pieces': pieces}
        if len(_dump(trial)) < len(_dump(best)):
            best = trial
    if _decode_quote(best, anchors) != text:
        return text
    return best


class SourcePatchMemory(MemorySystem):
    """Share literal evidence and reinvest space in complete-source detail."""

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
        self._prompt_local.patch_count = 0
        self._prompt_local.patch_saved_chars = 0
        self._prompt_local.upgraded_sources = []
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
        divider = (
            '\n\nEvidence records: component, support_count, solo_support, source, '
            'complete_answer, and quote. A string quote is literal. '
            '{"copy":"E0"} copies E0\'s literal quote. '
            '{"from":"E0","pieces":[[a,b],"literal"]} concatenates '
            'zero-based half-open slices of E0\'s literal quote and literal strings. '
            'References always point backward to literal quotes. Reconstruct each '
            'source separately before comparing; shared text does not merge cases.\n'
        )
        context = header + catalogue + divider
        anchors, records, selected = {}, [], []
        for i in ranked:
            card = cards[i]
            key = f'E{i}'
            quote = _encode_quote(card['input'], anchors)
            record = {'id': key, 'component': card['target'],
                      'support_count': card['support_count'],
                      'solo_support': card['solo_support'], 'source': card['source'],
                      'complete_answer': card['source_bundle'], 'quote': quote}
            rendered = _dump(record)
            if len(context) + sum(len(r) + 1 for r in records) + len(rendered) + 1 > MAX_CHARS:
                continue
            records.append(rendered)
            selected.append(i)
            if isinstance(quote, str):
                anchors[key] = quote
            else:
                self._prompt_local.patch_count += 1
                self._prompt_local.patch_saved_chars += len(_dump(card['input'])) - len(_dump(quote))
        context += '\n'.join(records)
        # Breadth is admitted first. Remaining space can restore intact source
        # context, encoded against the exact snippets already in the prompt.
        upgraded = []
        seen_sources = set()
        for i in selected:
            source = cards[i]['source']
            if source in seen_sources:
                continue
            seen_sources.add(source)
            text = example_text(self.examples[source])
            if any(text == value for value in anchors.values()):
                continue
            quote = _encode_quote(text, anchors)
            record = {'complete_source_upgrade': source,
                      'complete_answer': self.examples[source]['target'], 'quote': quote}
            rendered = '\n' + _dump(record)
            if len(context) + len(rendered) <= MAX_CHARS:
                context += rendered
                upgraded.append(source)
                if not isinstance(quote, str):
                    self._prompt_local.patch_count += 1
                    self._prompt_local.patch_saved_chars += len(_dump(text)) - len(_dump(quote))
        self._prompt_local.upgraded_sources = upgraded
        return context, labels, selected

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        context, labels, selected = self._context(input)
        prompt = (
            "Solve the current problem. Memory order combines a search over source "
            "facts with a separate search over verified answer wording. A wording "
            "match is only a search hint, not evidence that an answer applies. "
            "Evidence quotes may use lossless copies from earlier literal quotes. "
            "Decode every copy or slice before reasoning. A complete_source_upgrade "
            "restores the entire original source for that source ID only. "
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
            "quote_patch_count": self._prompt_local.patch_count,
            "quote_patch_saved_chars": self._prompt_local.patch_saved_chars,
            "complete_source_upgrade_indices": self._prompt_local.upgraded_sources,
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
