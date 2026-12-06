"""Learn source-anchored diagnostic questions from positive and absent-target contrasts."""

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


def _teaching_triples(examples: list[dict[str, Any]], attempted: set[str],
                      limit: int = 4) -> list[dict[str, Any]]:
    """Use two independent positives and a lexically nearby absent-target case."""
    index = SparseIndex(examples)
    separator = _separator([ex['target'] for ex in examples])
    bundles = [set(_parts(ex['target'], separator)) for ex in examples]
    candidates = []
    for component in dict.fromkeys(p for ex in examples for p in _parts(ex['target'], separator)):
        if component in attempted:
            continue
        positives = [i for i, parts in enumerate(bundles) if component in parts]
        a = positives[0]
        b = next((i for i in positives if example_text(examples[i]) != example_text(examples[a])), None)
        if b is None:
            continue
        excluded = {example_text(examples[a]), example_text(examples[b])}
        negatives = [i for i, parts in enumerate(bundles)
                     if component not in parts and example_text(examples[i]) not in excluded]
        if not negatives:
            continue
        n = max(negatives, key=lambda i: (dot(index.vectors[a], index.vectors[i]), -i))
        similarity = dot(index.vectors[a], index.vectors[n])
        if similarity <= 0:
            continue
        def source(i: int) -> dict[str, Any]:
            fragments = _fragments(example_text(examples[i]))
            quote = max(fragments,
                        key=lambda f: dot(index.vector(feature_counts(f)), index.vectors[a]),
                        default="")
            return {"source": i, "quote": quote, "complete_answer": examples[i]['target']}
        candidates.append((similarity, {"component": component,
                                        "positives": [source(a), source(b)],
                                        "absent": source(n)}))
    return [row for _, row in sorted(candidates, key=lambda x: -x[0])[:limit]]


def _parse_questions(response: str, supplied: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Accept only complete, exactly anchored contrast questions from the batch."""
    try:
        text = response.strip()
        if text.startswith('```') and text.endswith('```'):
            text = text.split('\n', 1)[1].rsplit('```', 1)[0].strip()
        data = json.loads(text)
        rows = data.get('questions') if isinstance(data, dict) else None
        if not isinstance(rows, list) or len(rows) != len(supplied):
            return []
        expected = {row['component']: row for row in supplied}
        accepted = []
        seen: set[str] = set()
        for row in rows:
            if not isinstance(row, dict):
                return []
            component = row.get('component')
            if not isinstance(component, str) or component not in expected or component in seen:
                return []
            question = row.get('question')
            if (not isinstance(question, str) or not question.strip()
                    or len(question) > 500 or not question.rstrip().endswith(('?', '？'))):
                return []
            teaching = expected[component]
            anchors = row.get('anchors')
            sources = teaching['positives'] + [teaching['absent']]
            if not isinstance(anchors, list) or len(anchors) != 3:
                return []
            source_map = {item['source']: item for item in sources}
            anchor_ids: set[int] = set()
            for anchor in anchors:
                if not isinstance(anchor, dict):
                    return []
                source = anchor.get('source')
                quote = anchor.get('quote')
                if (type(source) is not int or source not in source_map or source in anchor_ids
                        or not isinstance(quote, str) or not quote.strip()
                        or quote not in source_map[source]['quote']):
                    return []
                anchor_ids.add(source)
            accepted.append({"component": component, "question": question.strip(),
                             "anchors": [{"source": a['source'], "quote": a['quote']} for a in anchors],
                             "positive_sources": [a['source'] for a in teaching['positives']],
                             "absent_source": teaching['absent']['source']})
            seen.add(component)
        return accepted
    except (ValueError, TypeError, KeyError, IndexError):
        return []


class ContrastQuestionMemory(MemorySystem):
    """Store fallible diagnostic questions tied to three verified source anchors."""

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
        self.questions: list[dict[str, Any]] = []
        self._question_cursor = 0
        self._attempted_components: set[str] = set()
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

    def _factor_context(self, input: str, budget: int = MAX_CHARS) -> tuple[str, list[str], list[int]]:
        self._prompt_local.title_matches = []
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

    def _context(self, input: str) -> tuple[str, list[str], list[int]]:
        self._prompt_local.question_components = []
        self._ensure_cards()
        if not self.examples or not self.questions:
            return self._factor_context(input)
        # Question prose never controls retrieval: use only verified anchor facts.
        cards, index = self._ensure_cards()
        query = query_text(input, self.examples)
        vector = index.vector(feature_counts(query))
        scores = [dot(vector, factor) for factor in self._factor_vectors]
        assert self._title_index is not None
        ranked = _bridge_order(scores, self._title_index.scores(query))
        rank = {cards[c]['target']: i for i, c in enumerate(ranked)}
        items = []
        for row in sorted(self.questions, key=lambda r: rank.get(r['component'], len(cards))):
            records = [{"source": anchor['source'], "partial_quote": anchor['quote'],
                        "COMPLETE_verified_answer": self.examples[anchor['source']]['target']}
                       for anchor in row['anchors']]
            item = {"component_to_check": row['component'],
                    "generated_question_not_a_rule": row['question'],
                    "positive_sources": row['positive_sources'],
                    "source_with_component_absent_from_complete_answer": row['absent_source'],
                    "verified_training_contrast": records}
            items.append((row['component'], json.dumps(item, ensure_ascii=False)))
        notes, selected = pack_items(items, 6000)
        prefix = ("Fallible contrast questions; answer from current facts. "
                  "Target absence is not proof of a universal exclusion rule.\n" + notes + "\n\n"
                  if notes else "")
        context, labels, selected_cards = self._factor_context(input, MAX_CHARS - len(prefix))
        self._prompt_local.question_components = selected
        return prefix + context, labels, selected_cards


    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        context, labels, selected = self._context(input)
        prompt = (
            "Use the learned contrast questions to inspect the current facts for "
            "each applicable condition before assembling an answer. Questions are "
            "generated hypotheses, not verified rules; a question's anchors do "
            "not prove that it isolates the correct distinction. Target omission "
            "in one source is not universal negative evidence. Reject misleading "
            "questions and prioritize original facts and verified source answers. "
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
            "question_components": getattr(self._prompt_local, "question_components", []),
            "learned_questions": len(self.questions),
            "learning_call_attempts": self._learning_calls,
            "learning_failures": self._learning_failures,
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
            changed = add_examples(self.examples, batch_results)
            if changed:
                self._cards = self._card_index = self._title_index = None
        # Use each completed prefix once. Replaying a checkpoint cannot retry a
        # failed teacher batch. Prefix slicing makes batch and stream equivalent.
        while self._question_cursor + 32 <= len(self.examples):
            self._question_cursor += 32
            supplied = _teaching_triples(self.examples[:self._question_cursor], self._attempted_components)
            if not supplied:
                continue
            self._attempted_components.update(row['component'] for row in supplied)
            self._learning_calls += 1
            prompt = (
                "Write one short diagnostic QUESTION for each supplied component. "
                "Compare two independent training sources containing the component "
                "with a nearby source whose COMPLETE verified answer omits it. Ask "
                "which factual condition the current problem must establish before "
                "including this component. Use at most 500 characters per question "
                "and end with a question mark; do not assert "
                "a universal rule or infer causality from these observations. "
                "Whole-source answers do not attribute individual quotations to "
                "individual components. Copy one nonempty exact quotation from "
                "each supplied partial quote, preserving its integer source ID. "
                "Return every supplied component exactly once.\nContrasts:\n"
                + json.dumps(supplied, ensure_ascii=False)
                + '\nReturn JSON: {"questions":[{"component":"exact component",'
                '"question":"factual applicability question?",'
                '"anchors":[{"source":0,"quote":"exact quotation"}]}]}'
            )
            try:
                accepted = _parse_questions(self.call_llm(prompt), supplied)
            except Exception:
                accepted = []
            if accepted:
                self.questions.extend(accepted)
            else:
                self._learning_failures += 1

    def get_context_length(self) -> int:
        return getattr(self._prompt_local, "context_chars", 0)

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples, "questions": self.questions,
                           "question_cursor": self._question_cursor,
                           "attempted_components": sorted(self._attempted_components),
                           "learning_calls": self._learning_calls,
                           "learning_failures": self._learning_failures}, ensure_ascii=False)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        with self._index_lock:
            self.examples = data.get("examples", [])
            self.questions = data.get("questions", [])
            # Legacy examples-only states remain usable without teaching on load.
            self._question_cursor = data.get("question_cursor", len(self.examples))
            self._attempted_components = set(data.get("attempted_components", []))
            self._learning_calls = data.get("learning_calls", 0)
            self._learning_failures = data.get("learning_failures", 0)
            self._cards = self._card_index = self._title_index = None
