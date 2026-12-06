"""Consolidate source-linked worked traces attached to individual verified episodes."""

import json
import hashlib
import math
import re
from collections import Counter
from typing import Any

from ..llm import LLMCallable
from ..memory_features import (
    SparseIndex, add_examples, dot, example_text, feature_counts, pack_items, query_text,
)
from ..memory_system import MemorySystem, extract_json_field


class WorkedTraceMemory(MemorySystem):
    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, Any]] = []
        self._index: SparseIndex | None = None
        self._schema: dict[str, Any] | None = None
        self._metric: dict[str, float] | None = None
        self._metric_vectors: list[dict[str, float]] | None = None
        self._passage_index: SparseIndex | None = None
        self._spans: list[tuple[int, int]] = []
        self._by_case: dict[int, list[int]] = {}
        self._context_chars = 0
        self._contract: dict[str, Any] | None = None
        self._contract_built = False
        self._traces: dict[int, list[dict[str, str]]] = {}
        self._trace_checkpoint = 0
        self._trace_calls = 0
        self._trace_history: list[dict[str, Any]] = []

    @staticmethod
    def _accepts(kind: str, answer: str) -> bool:
        if not answer.strip():
            return False
        if kind.startswith('json_'):
            try:
                parsed = json.loads(answer)
            except (ValueError, TypeError):
                return False
            return isinstance(parsed, dict if kind == 'json_object' else list)
        if kind == 'integer':
            return bool(re.fullmatch(r'[+-]?\d+', answer.strip()))
        if kind == 'number':
            return bool(re.fullmatch(
                r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?', answer.strip()))
        if kind == 'single_token':
            return not any(character.isspace() for character in answer)
        return '\n' not in answer and '\r' not in answer

    def _get_contract(self) -> dict[str, Any] | None:
        if self._contract_built:
            return self._contract
        sources: dict[str, set[str]] = {}
        for example in self.examples:
            sources.setdefault(example_text(example), set()).add(example['target'])
        buckets: list[list[str]] = [[], []]
        source_counts = [0, 0]
        for source, targets in sources.items():
            partition = int(hashlib.sha256(source.encode()).hexdigest(), 16) % 2
            buckets[partition].extend(targets)
            source_counts[partition] += 1
        contract = None
        if min(source_counts) >= 2:
            kinds = ('json_object', 'json_array', 'integer', 'number',
                     'single_token', 'single_line')
            kind = next((kind for kind in kinds
                         if all(self._accepts(kind, answer)
                                for bucket in buckets for answer in bucket)), None)
            if kind:
                descriptions = {
                    'json_object': 'a nonempty answer string encoding a JSON object',
                    'json_array': 'a nonempty answer string encoding a JSON array',
                    'integer': 'a signed or unsigned integer, without surrounding explanation',
                    'number': 'a number, optionally signed, decimal, or in scientific notation',
                    'single_token': 'a nonempty answer containing no whitespace',
                    'single_line': 'a nonempty answer on one line',
                }
                contract = {'kind': kind, 'description': descriptions[kind],
                            'source_counts': source_counts}
        # Publish the cache only after constructing it completely.
        self._contract = contract
        self._contract_built = True
        return contract

    def _get_index(self) -> SparseIndex:
        if self._index is None:
            self._index = SparseIndex(self.examples)
        return self._index

    def _get_schema(self) -> dict[str, Any]:
        if self._schema is not None:
            return self._schema
        targets = sorted({example["target"] for example in self.examples})

        def compile_parts(separator: str) -> tuple[int, dict[str, tuple[str, ...]]] | None:
            parts = {
                target: tuple(part.strip() for part in target.split(separator))
                if separator else (target,)
                for target in targets
            }
            if any(not part for pieces in parts.values() for part in pieces):
                return None
            vocabulary = {part for pieces in parts.values() for part in pieces}
            references = sum(len(pieces) for pieces in parts.values())
            cost = (
                sum(len(part) for part in vocabulary)
                + references * (len(str(len(vocabulary))) + 1)
                + len(separator)
            )
            return cost, parts

        whole = {target: (target,) for target in targets}
        candidates = [(sum(len(target) for target in targets)
                       + len(targets) * (len(str(len(targets))) + 1), "", whole)]
        for separator in (";", "|", "\n", ",", "."):
            if sum(separator in target for target in targets) < 2:
                continue
            result = compile_parts(separator)
            if result is not None:
                cost, parts = result
                candidates.append((cost, separator, parts))
        cost, separator, parts = min(candidates, key=lambda item: (item[0], item[1]))
        support = Counter(
            part
            for example in self.examples
            for part in set(parts[example["target"]])
        )
        self._schema = {
            "separator": separator,
            "parts": parts,
            "support": support,
            "description_chars": cost,
        }
        return self._schema

    @staticmethod
    def _split_spans(text: str) -> list[tuple[int, int]]:
        spans: list[tuple[int, int]] = []
        start = 0
        boundaries = [
            match.end()
            for match in re.finditer(r"\n|[.!?](?=\s|$)|[\u3002\uff01\uff1f]", text)
        ]
        for end in sorted(set(boundaries + [len(text)])):
            while end - start > 400:
                cut = text.rfind(" ", start + 200, start + 400)
                cut = cut + 1 if cut >= 0 else start + 400
                spans.append((start, cut))
                start = cut
            if end > start and text[start:end].strip():
                spans.append((start, end))
            start = end
        return spans

    def _get_passage_index(self) -> SparseIndex:
        if self._passage_index is None:
            passages = []
            spans = []
            by_case = {}
            for position, example in enumerate(self.examples):
                text = example_text(example)
                by_case[position] = []
                for start, end in self._split_spans(text):
                    by_case[position].append(len(passages))
                    passages.append({"input": text[start:end]})
                    spans.append((start, end))
            index = SparseIndex(passages)
            self._spans = spans
            self._by_case = by_case
            self._passage_index = index
        return self._passage_index

    def _windows(self, position: int, scores: list[float]) -> list[tuple[int, int]]:
        text = example_text(self.examples[position])
        positions = self._by_case.get(position, [])
        if len(text) <= 800 or not positions:
            return [(0, len(text))]
        ranking = sorted(positions, key=lambda offset: (-scores[offset], offset))
        if not scores[ranking[0]]:
            return [(0, len(text))]
        chosen = set()
        for offset in ranking[:2]:
            local = positions.index(offset)
            chosen.update(positions[max(0, local - 1):local + 2])
        intervals: list[tuple[int, int]] = []
        for offset in sorted(chosen):
            start, end = self._spans[offset]
            if intervals and start <= intervals[-1][1]:
                intervals[-1] = (intervals[-1][0], max(end, intervals[-1][1]))
            else:
                intervals.append((start, end))
        return intervals

    def _case(self, position: int, passage_scores: list[float] | None = None) -> str:
        example = self.examples[position]
        text = example_text(example)
        answer = f"\nVerified answer: {example['target']}"
        if "mistake" in example:
            answer += f"\nPreviously incorrect answer: {example['mistake']}"
        full = f"Input: {text}{answer}"
        if passage_scores is None:
            return full
        windows = self._windows(position, passage_scores)
        if windows == [(0, len(text))]:
            return full
        excerpted = (
            f"Input excerpts from {len(text)} source characters; other spans omitted:\n"
            + "\n".join(
                f"Source characters [{start}:{end}]: {text[start:end]}"
                for start, end in windows
            )
            + answer
        )
        return excerpted if len(excerpted) < len(full) else full

    def _get_metric(self) -> dict[str, float]:
        if self._metric is not None:
            return self._metric
        index = self._get_index()
        schema = self._get_schema()
        size = len(self.examples)
        reusable = {
            component: support for component, support in schema["support"].items()
            if 1 < support < size
        }
        overlaps: dict[str, Counter[str]] = {}
        for position, counts in enumerate(index.counts):
            components = set(schema["parts"][self.examples[position]["target"]]) & reusable.keys()
            for component in components:
                overlaps.setdefault(component, Counter()).update(counts.keys())
        quality: dict[str, float] = {}
        for component, counts in overlaps.items():
            support = reusable[component]
            for term, overlap in counts.items():
                frequency = index.df[term]
                if overlap < 2 or frequency == size:
                    continue
                covariance = size * overlap - frequency * support
                if covariance <= 0:
                    continue
                denominator = frequency * (size - frequency) * support * (size - support)
                score = covariance * covariance / denominator
                quality[term] = max(quality.get(term, 0.0), score)
        self._metric = quality
        return quality

    def _metric_vector(self, counts: Counter[str]) -> dict[str, float]:
        index = self._get_index()
        metric = self._get_metric()
        vector = {
            term: (1 + math.log(count)) * index.idf[term]
            * math.sqrt(1 + metric.get(term, 0.0))
            for term, count in counts.items() if term in index.idf
        }
        norm = math.sqrt(sum(weight * weight for weight in vector.values())) or 1.0
        return {term: weight / norm for term, weight in vector.items()}

    def _rank(self, query: str, scores: list[float]) -> list[int]:
        ranking = sorted(range(len(scores)), key=lambda position: (-scores[position], position))
        if not self._get_metric():
            return ranking
        if self._metric_vectors is None:
            self._metric_vectors = [
                self._metric_vector(counts) for counts in self._get_index().counts
            ]
        query_vector = self._metric_vector(feature_counts(query))
        if not query_vector:
            return ranking
        metric_scores = [dot(query_vector, stored) for stored in self._metric_vectors]
        learned = sorted(ranking, key=lambda position: (-metric_scores[position], position))
        anchors = ranking[:2]
        return anchors + [position for position in learned if position not in anchors]

    def _context(
        self, query: str, passage_scores: list[float] | None = None
    ) -> tuple[str, list[int]]:
        scores = self._get_index().scores(query)
        ranking = self._rank(query, scores)
        if not ranking:
            return "", []
        if passage_scores is None:
            passage_scores = self._get_passage_index().scores(query)
        schema = self._get_schema()
        case_context, selected = pack_items([
            (position, f"Verified case {position}:\n{self._case(position, passage_scores)}")
            for position in ranking[:6]
        ])
        if not selected:
            return "", []
        support = schema["support"]
        best_scores: dict[str, float] = {}
        for position in ranking:
            for component in schema["parts"][self.examples[position]["target"]]:
                best_scores[component] = max(
                    best_scores.get(component, 0.0), scores[position]
                )
        components = sorted(
            (component for component, count in support.items() if count > 1),
            key=lambda component: (-best_scores[component], component),
        )
        grammar_parts: list[tuple[str, str]] = []
        if schema["separator"]:
            grammar_parts.append((
                "grammar", "Inferred output composition: observed components may be joined "
                f"with {json.dumps(schema['separator'])}. Preserve requested answer formatting."
            ))
        for component in components:
            sources = [
                position for position in selected
                if component in schema["parts"][self.examples[position]["target"]]
            ]
            grammar_parts.append((
                component, f"Observed output component: {json.dumps(component, ensure_ascii=False)}; "
                f"training support: {support[component]}; supplied case IDs: {sources}"
            ))
        remaining = 30000 - len(case_context) - 2
        grammar_context, _ = pack_items(grammar_parts, remaining)
        context = "\n\n".join(part for part in (case_context, grammar_context) if part)
        return context, selected

    def _validate_trace(self, record: Any) -> list[dict[str, str]] | None:
        if (not isinstance(record, dict) or type(record.get('case_id')) is not int
                or not 0 <= record['case_id'] < len(self.examples)):
            return None
        example = self.examples[record['case_id']]
        source = example_text(example)
        steps = record.get('steps')
        if not isinstance(steps, list) or not 1 <= len(steps) <= 4:
            return None
        validated = []
        for step in steps:
            if not isinstance(step, dict):
                return None
            quote = step.get('source_quote')
            target = step.get('target_quote')
            explanation = step.get('explanation')
            if (not isinstance(quote, str)
                    or len(quote.strip()) < min(12, len(source.strip()))
                    or not quote.strip() or quote not in source
                    or not isinstance(target, str) or not target.strip()
                    or target not in example['target']
                    or not isinstance(explanation, str)
                    or not 0 < len(explanation.strip()) <= 800):
                return None
            validated.append({'source_quote': quote, 'target_quote': target,
                              'explanation': explanation.strip()})
        return validated

    def _trace_sources(self) -> list[int]:
        index = self._get_index()
        represented = list(self._traces)
        sources = {example_text(self.examples[i]) for i in represented}
        selected = []
        while len(selected) < 6:
            eligible = [i for i in range(len(self.examples))
                        if example_text(self.examples[i]) not in sources]
            if not eligible:
                break
            # Cover source-space gaps instead of repeatedly explaining a hub.
            pivot = min(eligible, key=lambda i: (
                max((dot(index.vectors[i], index.vectors[j])
                     for j in represented + selected), default=0.0), i))
            selected.append(pivot)
            sources.add(example_text(self.examples[pivot]))
        return selected

    def _consolidate_traces(self) -> None:
        count = len(self.examples)
        if count < max(8, 2 * self._trace_checkpoint):
            return
        self._trace_checkpoint = count
        # Oversized sources stay episodic; never truncate a purported full source.
        source_ids = self._trace_sources()
        packed, supplied = pack_items([
            (i, json.dumps({'case_id': i, 'input': example_text(self.examples[i]),
                            'verified_answer': self.examples[i]['target']}, ensure_ascii=False))
            for i in source_ids
        ], 24000)
        if not supplied:
            return
        prompt = (
            'Write a short worked trace for each supplied verified case. Explain the '
            'case-specific reasoning connecting its facts to its verified answer. '
            'Do not propose general rules or facts about other cases. Every step must '
            'have an exact source_quote from that case input (at least 12 characters '
            'unless the whole input is shorter), an exact nonempty target_quote from '
            'its verified answer, and a short explanation of their relationship. '
            'Use one to four steps per case. Never invent a quote. These explanations '
            'will be labeled model-generated analogies requiring independent review. '
            'Return JSON {"worked_traces":[{"case_id":0,"steps":[{"source_quote":"...",'
            '"target_quote":"...","explanation":"..."}]}]}.\n\n' + packed
        )
        record: dict[str, Any] = {'checkpoint': count, 'supplied': supplied, 'accepted': []}
        try:
            self._trace_calls += 1
            response = self.call_llm(prompt)
            parsed = json.loads(response)
            proposals = parsed.get('worked_traces') if isinstance(parsed, dict) else None
            if isinstance(proposals, list):
                counts = Counter(p.get('case_id') for p in proposals
                                 if isinstance(p, dict) and type(p.get('case_id')) is int)
                for proposal in proposals:
                    steps = self._validate_trace(proposal)
                    if steps is None:
                        continue
                    position = proposal['case_id']
                    if position not in supplied or counts[position] != 1:
                        continue
                    self._traces[position] = steps
                    record['accepted'].append(position)
        except Exception as error:
            record['error_type'] = type(error).__name__
        self._trace_history.append(record)

    def _worked_context(self, context: str, selected: list[int]) -> tuple[str, list[int]]:
        parts = []
        for position in selected:
            if position not in self._traces:
                continue
            source = example_text(self.examples[position])
            lines = [f'Model-generated worked trace for verified case {position}. '
                     'Quotes and output fragments are checked against that case; '
                     'the explanation itself is unverified. Recheck each reasoning step '
                     'against the complete current problem before using this analogy.']
            for step in self._traces[position]:
                start = source.index(step['source_quote'])
                lines.append(json.dumps({**step, 'source_offsets':
                                         [start, start + len(step['source_quote'])]}, ensure_ascii=False))
            parts.append((position, '\n'.join(lines)))
        addition, included = pack_items(parts, max(0, 30000 - len(context) - 2))
        return (context + '\n\n' + addition if addition else context), included

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        query = query_text(input, self.examples)
        passage_scores = self._get_passage_index().scores(query)
        context, selected = self._context(query, passage_scores)
        context, traced = self._worked_context(context, selected)
        excerpted = [
            position for position in selected
            if self._case(position, passage_scores) != self._case(position)
        ]
        excerpt_policy = (
            "Long sources below use exact character-offset excerpts with neighboring context. "
            "Omitted spans are unknown, not evidence of absence. A complete verified answer "
            "may depend on omitted facts; assess each component against the complete current "
            "problem rather than assuming the excerpt justifies every component. "
            if excerpted else ""
        )
        self._context_chars = len(context)
        prompt = (
            "Solve the problem using exact verified cases and their observed output grammar.\n"
            + excerpt_policy
            + "Output components are reusable spellings, not a closed answer list or predictions. "
            "For each proposed component, require independent support from the current facts; "
            "do not copy a whole compound answer because only one component is justified. "
            "Do not combine components merely because they co-occur in an example. "
            "A missing component is not negative evidence; novel or structured outputs remain "
            "valid when required by the problem. Counts describe memory, not confidence.\n\n"
            f"Reference memory:\n{context}\n\nProblem:\n{input}\n\n"
            'Return JSON with "reasoning" and "final_answer". Follow the problem\'s '
            "answer conventions within final_answer."
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, 'final_answer')
        initial_response = response
        contract = self._get_contract()
        attempted = contract is not None and not self._accepts(contract['kind'], answer)
        repair_response = None
        repair_accepted = False
        if attempted:
            repair_prompt = (
                'Review the serialization of a proposed answer to the complete problem below.\n'
                f"Independent source groups consistently used {contract['description']}. "
                'This is an observed output-shape convention, not a restriction on answer values. '
                'The proposed answer violates that convention. The current problem\'s explicit '
                'answer instructions take precedence over the inferred convention. '
                'Preserve the substantive answer when possible; repair only its presentation. '
                'If the current instructions require a different shape, follow them.\n\n'
                f'Problem:\n{input}\n\n'
                f'Proposed final_answer as data: {json.dumps(answer, ensure_ascii=False)}\n\n'
                'Return JSON with "reasoning" and "final_answer".'
            )
            repair_response = self.call_llm(repair_prompt)
            repaired = extract_json_field(repair_response, 'final_answer')
            if self._accepts(contract['kind'], repaired):
                answer = repaired
                response = repair_response
                repair_accepted = True
        return answer, {
            "full_response": response,
            "num_examples": len(self.examples),
            "retrieved_examples": selected,
            "inferred_separator": self._get_schema()["separator"],
            "memory_context_chars": len(context),
            "supervised_metric_features": len(self._get_metric()),
            "excerpted_examples": excerpted,
            "output_contract": contract,
            "worked_trace_examples": traced,
            "worked_trace_learning_calls": self._trace_calls,
            "repair_attempted": attempted,
            "repair_accepted": repair_accepted,
            "initial_full_response": initial_response,
            "repair_full_response": repair_response,
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        if add_examples(self.examples, batch_results):
            self._contract = None
            self._contract_built = False
            self._index = None
            self._schema = None
            self._metric = None
            self._metric_vectors = None
            self._passage_index = None
            self._spans = []
            self._by_case = {}
            self._context_chars = 0
            self._consolidate_traces()

    def get_context_length(self) -> int:
        return self._context_chars

    def get_state(self) -> str:
        return json.dumps({'examples': self.examples, 'traces': self._traces,
                           'trace_checkpoint': self._trace_checkpoint,
                           'trace_calls': self._trace_calls,
                           'trace_history': self._trace_history}, ensure_ascii=False)

    def set_state(self, state: str) -> None:
        self._contract = None
        self._contract_built = False
        data = json.loads(state)
        self.examples = data.get('examples', [])
        self._traces = {}
        for key, steps in data.get('traces', {}).items():
            try:
                position = int(key)
            except (ValueError, TypeError):
                continue
            valid = self._validate_trace({'case_id': position, 'steps': steps})
            if valid is not None:
                self._traces[position] = valid
        self._trace_checkpoint = data.get('trace_checkpoint', 0)
        self._trace_calls = data.get('trace_calls', 0)
        self._trace_history = data.get('trace_history', [])
        self._index = None
        self._schema = None
        self._metric = None
        self._metric_vectors = None
        self._passage_index = None
        self._spans = []
        self._by_case = {}
        self._context_chars = 0
