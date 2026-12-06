"""Admit generated component procedures only after a blind training-case exam."""

import hashlib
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


def _object(response):
    text = response.strip()
    if text.startswith('```') and text.endswith('```'):
        text = text.split('\n', 1)[-1].rsplit('```', 1)[0].strip()
    value = json.loads(text)
    if not isinstance(value, dict):
        raise ValueError('Expected object')
    return value


def _exam_tasks(examples, attempted, limit=2):
    """Two teaching positives/negatives; two independent exam cases of each."""
    separator = _separator([ex['target'] for ex in examples])
    raw = {}
    for i, ex in enumerate(examples):
        text = example_text(ex)
        if text not in raw:
            raw[text] = [i, set()]
        raw[text][1].update(_parts(ex['target'], separator))
    components = dict.fromkeys(part for _, parts in raw.values() for part in sorted(parts))
    tasks = []
    for component in components:
        if component in attempted:
            continue
        positive = [i for i, parts in raw.values() if component in parts]
        negative = [i for i, parts in raw.values() if component not in parts]
        if len(positive) < 4 or len(negative) < 4:
            continue
        tasks.append({'component': component,
                      'teach': positive[:2] + negative[:2],
                      'exam': positive[2:4] + negative[2:4],
                      'expected': [True, True, False, False]})
        if len(tasks) == limit:
            break
    return tasks


def _parse_procedure(response, supplied):
    obj = _object(response)
    instruction, anchors = obj.get('instruction'), obj.get('anchors')
    if not isinstance(instruction, str) or not instruction.strip() or len(instruction) > 600:
        raise ValueError('Invalid procedure')
    sources = {row['source_id']: row['text'] for row in supplied}
    if not isinstance(anchors, list) or len(anchors) != len(sources):
        raise ValueError('Incomplete teaching anchors')
    seen = set()
    for row in anchors:
        if not isinstance(row, dict):
            raise ValueError('Invalid anchor')
        source, quote = row.get('source_id'), row.get('quote')
        if type(source) is not int or source not in sources or source in seen:
            raise ValueError('Invalid teaching source')
        if not isinstance(quote, str) or not quote.strip() or len(quote) > 260 or quote not in sources[source]:
            raise ValueError('Ungrounded teaching anchor')
        seen.add(source)
    return {'instruction': instruction, 'anchors': anchors}


def _parse_exam(response, source_ids):
    rows = _object(response).get('decisions')
    if not isinstance(rows, list) or len(rows) != len(source_ids):
        raise ValueError('Incomplete exam')
    decisions = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError('Invalid decision')
        source, present = row.get('source_id'), row.get('present')
        if type(source) is not int or source not in source_ids or source in decisions or type(present) is not bool:
            raise ValueError('Invalid exam decision')
        decisions[source] = present
    return [decisions[source] for source in source_ids]


class CrossExaminedMemory(MemorySystem):
    """Generated advice needs exact success on four withheld training sources."""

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
        self._learning_lock = threading.Lock()
        self._procedures: dict[str, dict[str, Any]] = {}
        self._attempted: set[str] = set()
        self._teaching_cursor = 0
        self._exam_rejections = 0
        self._teaching_failures = 0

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
        self._prompt_local.procedure_count = 0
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
        # Procedures remain fallible advice and consume the same memory budget.
        procedure_text, procedure_ids = pack_items([
            (i, f"Component: {json.dumps(cards[i]['target'], ensure_ascii=False)}\n"
                f"Fallible generated applicability procedure: {self._procedures[cards[i]['target']]['instruction']}\n"
                "Passed 4/4 withheld training-case binary checks; not a general guarantee.\n"
                + '\n'.join(
                    f"Teaching source {anchor['source_id']} COMPLETE answer: "
                    f"{json.dumps(self.examples[anchor['source_id']]['target'], ensure_ascii=False)}; "
                    f"exact partial quote: {anchor['quote']}"
                    for anchor in self._procedures[cards[i]['target']]['anchors']))
            for i in ranked if cards[i]['target'] in self._procedures
        ], 4500)
        procedure_section = ('\n\nCross-examined generated advice:\n' + procedure_text
                             if procedure_text else '')
        self._prompt_local.procedure_count = len(procedure_ids)
        evidence, selected = pack_items([
            (i, f"Answer component: {json.dumps(cards[i]['target'], ensure_ascii=False)}\n"
                f"Sources with this component: {cards[i]['support_count']}; "
                f"sources with it alone: {cards[i]['solo_support']}\n"
                f"Source {cards[i]['source']} COMPLETE correct answer: "
                f"{json.dumps(cards[i]['source_bundle'], ensure_ascii=False)}\n"
                f"Source verbatim evidence fragment: {cards[i]['input']}")
            for i in ranked
        ], MAX_CHARS - len(header) - len(divider) - len(catalogue) - len(procedure_section))
        return header + catalogue + divider + evidence + procedure_section, labels, selected

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        context, labels, selected = self._context(input)
        prompt = (
            "Solve the current problem. Memory order combines a search over source "
            "facts with a separate search over verified answer wording. A wording "
            "match is only a search hint, not evidence that an answer applies. "
            "Generated applicability procedures, when present, passed a small "
            "withheld training-source exam. They can still be incomplete or wrong; "
            "decide from the current facts and verified source answers. Teaching "
            "quotes in advice are partial evidence, not complete source rules. "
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
            "num_examined_procedures": getattr(self._prompt_local, 'procedure_count', 0),
            "answer_wording_match_indices": getattr(self._prompt_local, "title_matches", []),
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        with self._learning_lock:
            with self._index_lock:
                if add_examples(self.examples, batch_results):
                    self._cards = None
                    self._card_index = None
                    self._title_index = None
            # Process deterministic prefixes, so batch and streaming learning agree.
            while self._teaching_cursor + 32 <= len(self.examples):
                end = self._teaching_cursor + 32
                prefix = self.examples[:end]
                self._teaching_cursor = end
                for task in _exam_tasks(prefix, self._attempted):
                    component = task['component']
                    self._attempted.add(component)  # Consume malformed or failed attempts.
                    supplied = [{'source_id': i, 'text': example_text(prefix[i]),
                                 'complete_answer': prefix[i]['target'],
                                 'component_present': k < 2}
                                for k, i in enumerate(task['teach'])]
                    prompt = (
                        'Learn a short general applicability procedure for the specified '
                        'answer component from these verified positive and negative sources. '
                        'Do not memorize identities, numbers, or exact case wording. '
                        'Return JSON with instruction (at most 600 characters) and anchors '
                        '(one per teaching source, source_id and an exact nonempty quote '
                        'of at most 260 characters from its text). This is fallible advice.\n'
                        f'Component: {json.dumps(component, ensure_ascii=False)}\n'
                        f'Teaching sources:\n{json.dumps(supplied, ensure_ascii=False)}')
                    try:
                        procedure = _parse_procedure(self.call_llm(prompt), supplied)
                        # Ordering depends on source content, never its expected decision.
                        order = sorted(range(4), key=lambda k: hashlib.sha256(
                            (component + '\0' + example_text(prefix[task['exam'][k]])).encode()).digest())
                        ids = [task['exam'][i] for i in order]
                        expected = [task['expected'][i] for i in order]
                        exam = [{'source_id': i, 'text': example_text(prefix[i])} for i in ids]
                        response = self.call_llm(
                            'Apply the proposed procedure independently to each source. '
                            'Determine whether the component is required by its facts. '
                            'Return JSON decisions, exactly one object per source, with '
                            'source_id and present (a JSON boolean). No source answers '
                            'or desired decisions are supplied.\n'
                            f'Component: {json.dumps(component, ensure_ascii=False)}\n'
                            f'Procedure: {procedure["instruction"]}\n'
                            f'Exam sources:\n{json.dumps(exam, ensure_ascii=False)}')
                        if _parse_exam(response, ids) != expected:
                            self._exam_rejections += 1
                            continue
                        self._procedures[component] = dict(procedure, exam_source_ids=ids,
                                                          exam_decisions=expected)
                    except Exception:
                        self._teaching_failures += 1

    def get_context_length(self) -> int:
        return getattr(self._prompt_local, "context_chars", 0)

    def get_state(self) -> str:
        return json.dumps({'examples': self.examples, 'procedures': self._procedures,
                           'attempted': sorted(self._attempted),
                           'teaching_cursor': self._teaching_cursor,
                           'exam_rejections': self._exam_rejections,
                           'teaching_failures': self._teaching_failures}, ensure_ascii=False)

    def set_state(self, state: str) -> None:
        with self._learning_lock:
            with self._index_lock:
                data = json.loads(state)
                self.examples = data.get('examples', [])
                self._procedures = {}
                for component, procedure in data.get('procedures', {}).items():
                    try:
                        anchors = procedure['anchors']
                        exam = procedure['exam_source_ids']
                        decisions = procedure['exam_decisions']
                        ids = [anchor['source_id'] for anchor in anchors]
                        if len(set(ids)) != 4 or len(set(exam)) != 4:
                            continue
                        if any(type(i) is not int or not 0 <= i < len(self.examples) for i in ids + exam):
                            continue
                        if len({example_text(self.examples[i]) for i in ids + exam}) != 8:
                            continue
                        separator = _separator([ex['target'] for ex in self.examples])
                        raw_parts = defaultdict(set)
                        for ex in self.examples:
                            raw_parts[example_text(ex)].update(_parts(ex['target'], separator))
                        expected = [component in raw_parts[example_text(self.examples[i])] for i in exam]
                        if (not isinstance(decisions, list) or len(decisions) != 4
                                or any(type(v) is not bool for v in decisions)
                                or decisions != expected or sum(decisions) != 2):
                            continue
                        supplied = [{'source_id': i, 'text': example_text(self.examples[i])} for i in ids]
                        valid = _parse_procedure(json.dumps(procedure), supplied)
                        self._procedures[component] = dict(valid, exam_source_ids=exam,
                                                          exam_decisions=decisions)
                    except (ValueError, KeyError, TypeError):
                        continue
                self._attempted = set(data.get('attempted', [])) | set(self._procedures)
                self._teaching_cursor = min(max(0, int(data.get('teaching_cursor', 0))), len(self.examples))
                self._exam_rejections = data.get('exam_rejections', 0)
                self._teaching_failures = data.get('teaching_failures', 0)
                self._cards = None
                self._card_index = None
                self._title_index = None
