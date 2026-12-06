"""Learn a shared semantic questionnaire and retrieve by grounded role-value facts."""

import json
import hashlib
import math
import re
from collections import Counter
from typing import Any

from ..llm import LLMCallable
from ..memory_features import (
    SparseIndex, add_examples, dot, example_text, feature_counts, pack_items, query_text, normalize,
)
from ..memory_system import MemorySystem, extract_json_field


class SemanticSlotMemory(MemorySystem):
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
        self.slot_schema: list[dict[str, str]] = []
        self.slot_records: dict[int, list[dict[str, Any]]] = {}
        self.next_slot_checkpoint = 8
        self.slot_learning_calls = 0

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

    @staticmethod
    def _parse_object(response):
        try:
            parsed = json.loads(response)
            return parsed if isinstance(parsed, dict) else {}
        except (ValueError, TypeError):
            return {}

    @staticmethod
    def _validate_schema(raw):
        if not isinstance(raw, list) or not 1 <= len(raw) <= 6:
            return []
        schema = []
        for i, row in enumerate(raw):
            if (not isinstance(row, dict) or row.get('id') != f's{i}'
                    or not isinstance(row.get('question'), str)
                    or not 4 <= len(row['question'].strip()) <= 240):
                return []
            schema.append({'id': row['id'], 'question': row['question'].strip()})
        return schema

    def _validate_facts(self, source, raw, schema=None):
        if not isinstance(raw, list) or len(raw) > 6:
            return []
        allowed = {row['id'] for row in (schema if schema is not None else self.slot_schema)}
        facts = []
        used = set()
        for row in raw:
            if not isinstance(row, dict):
                return []
            role, value, quote = row.get('slot'), row.get('value'), row.get('quote')
            if (not isinstance(role, str) or role not in allowed or role in used
                    or not isinstance(value, str) or not 1 <= len(value.strip()) <= 160
                    or not isinstance(quote, str) or not 2 <= len(quote) <= 400
                    or source.count(quote) != 1):
                return []
            start = source.index(quote)
            facts.append({'slot': role, 'value': normalize(value).strip(),
                          'quote': quote, 'start': start, 'end': start + len(quote)})
            used.add(role)
        return facts

    @staticmethod
    def _slot_counts(facts):
        counts = Counter()
        for fact in facts:
            # Values in different semantic roles are different coordinates.
            for term, n in feature_counts(fact['value']).items():
                counts[(fact['slot'], term)] += n
        return counts

    def _slot_relevance(self, query, relevance):
        current = getattr(self._prompt_local, 'semantic_query', None)
        if not current or current[0] != query or not current[1]:
            return relevance
        records = {i: self._slot_counts(facts) for i, facts in self.slot_records.items()}
        df = Counter(term for counts in records.values() for term in counts)
        idf = {term: math.log((len(records) + 1) / (n + 0.5)) for term, n in df.items()}
        def vector(counts):
            v = {term: (1 + math.log(n)) * idf[term]
                 for term, n in counts.items() if term in idf}
            norm = math.sqrt(dot(v, v)) or 1.0
            return {term: w / norm for term, w in v.items()}
        query_vector = vector(current[1])
        return [score * (1 + dot(query_vector, vector(records.get(i, {}))))
                for i, score in enumerate(relevance)]

    def _query_slots(self, query):
        self._prompt_local.semantic_query = (query, Counter())
        self._prompt_local.slot_schema_chars = 0
        self._prompt_local.slot_projection_attempted = False
        self._prompt_local.slot_projection_accepted = False
        if not self.slot_schema or len(self.slot_records) < 2:
            return
        schema = json.dumps(self.slot_schema, ensure_ascii=False)
        prompt = ('Answer the reusable source-fact questions using ONLY the current source. '
                  'For each supported slot give its id, a short canonical value, and a unique '
                  'literal quote of 2 to 400 source characters. Omit unknown slots; never infer '
                  'missing facts or the task answer. Preserve distinctions between roles. '
                  'Return a raw JSON object {"facts":[{"slot":"s0","value":"...",'
                  '"quote":"..."}]} with no other text.\n\n'
                  f'Slot schema:\n{schema}\n\nCurrent source:\n{query}')
        self._prompt_local.slot_projection_attempted = True
        self._prompt_local.slot_schema_chars = len(schema)
        try:
            data = self._parse_object(self.call_llm(prompt))
        except Exception:
            return
        facts = self._validate_facts(query, data.get('facts'))
        self._prompt_local.semantic_query = (query, self._slot_counts(facts))
        self._prompt_local.slot_projection_accepted = bool(facts)

    def _learn_slots(self):
        if len(self.examples) < self.next_slot_checkpoint:
            return
        while self.next_slot_checkpoint <= len(self.examples):
            self.next_slot_checkpoint *= 2
        indexed_sources = {example_text(self.examples[i]) for i in self.slot_records}
        eligible = [i for i, e in enumerate(self.examples)
                    if example_text(e) not in indexed_sources]
        index = self._get_index()
        chosen = []
        sources = set()
        while eligible and len(chosen) < 8:
            i = max(eligible, key=lambda i: (
                self.examples[i]['target'] not in {self.examples[j]['target'] for j in chosen},
                -max((dot(index.vectors[i], index.vectors[j]) for j in chosen), default=0), -i))
            eligible.remove(i)
            source = example_text(self.examples[i])
            if source not in sources:
                chosen.append(i)
                sources.add(source)
        cases, supplied = pack_items([
            (i, json.dumps({'case_id': i, 'source': example_text(self.examples[i]),
                            'verified_answer': self.examples[i]['target']}, ensure_ascii=False))
            for i in chosen], 20000)
        if len(supplied) < 2:
            return
        if self.slot_schema:
            instruction = ('Use this existing slot schema unchanged: '
                           + json.dumps(self.slot_schema, ensure_ascii=False))
        else:
            instruction = ('Induce 1 to 6 reusable source-fact questions useful for distinguishing '
                           'the supplied verified answers. Use slot ids s0, s1, ... in order. '
                           'Questions must concern source facts, not the final answer. Include '
                           'the schema as "slots":[{"id":"s0","question":"..."}].')
        prompt = ('Build a shared semantic index of the supplied sources. ' + instruction
                  + ' For each case answer supported slots with a short canonical value and a '
                  'unique literal quote of 2 to 400 source characters. Use the same value for '
                  'equivalent facts across sources. Omit unknown facts. Quotes certify occurrence, '
                  'so also check their semantic support carefully. Never invent facts. '
                  'Return raw JSON with "records":[{"case_id":0,"facts":'
                  '[{"slot":"s0","value":"...","quote":"..."}]}].\n\nSources:\n' + cases)
        self.slot_learning_calls += 1
        try:
            data = self._parse_object(self.call_llm(prompt))
        except Exception:
            return
        schema = self.slot_schema or self._validate_schema(data.get('slots'))
        if not schema or not isinstance(data.get('records'), list):
            return
        accepted = {}
        seen = set()
        for row in data['records']:
            if not isinstance(row, dict):
                continue
            i = row.get('case_id')
            if type(i) is not int or i not in supplied or i in seen:
                return
            seen.add(i)
            facts = self._validate_facts(example_text(self.examples[i]), row.get('facts'), schema)
            if facts:
                accepted[i] = facts
        if accepted:
            self.slot_schema = schema
            self.slot_records.update(accepted)

    def _rank(self, query: str, scores: list[float]) -> list[int]:
        raw = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
        if not raw:
            return raw
        # Preserve the proven supervised metric and both raw-input anchors.
        if self._metric_vectors is None:
            self._metric_vectors = [
                self._metric_vector(counts) for counts in self._get_index().counts
            ]
        vectors = self._metric_vectors
        query_vector = self._metric_vector(feature_counts(query))
        relevance = [dot(query_vector, vector) for vector in vectors]
        if not any(relevance):
            return raw
        relevance = self._slot_relevance(query, relevance)
        learned = sorted(raw, key=lambda i: (-relevance[i], i))
        anchors = raw[:2]
        base = anchors + [i for i in learned if i not in anchors]
        coefficients: list[list[float]] = [[] for _ in vectors]
        residual = [dot(vector, vector) for vector in vectors]

        def condition(pivot: int) -> None:
            if residual[pivot] <= 1e-12:
                return
            denominator = math.sqrt(residual[pivot])
            # Compute every update before mutating the pivot's coefficients.
            updates = [
                (dot(vector, vectors[pivot])
                 - sum(a * b for a, b in zip(coefficients[i], coefficients[pivot])))
                / denominator
                for i, vector in enumerate(vectors)
            ]
            for i, value in enumerate(updates):
                coefficients[i].append(value)
                residual[i] = max(0.0, residual[i] - value * value)

        selected = anchors[:]
        sources = {example_text(self.examples[i]) for i in selected}
        for pivot in anchors:
            condition(pivot)
        order = {position: rank for rank, position in enumerate(base)}
        while len(selected) < min(6, len(base)):
            eligible = [i for i in base if i not in selected and relevance[i] > 0
                        and residual[i] > 1e-12
                        and example_text(self.examples[i]) not in sources]
            if not eligible:
                break
            # Conditional determinant gain for a relevance-weighted Gram kernel.
            pivot = max(eligible, key=lambda i: (
                relevance[i] ** 2 * residual[i], -order[i]))
            selected.append(pivot)
            sources.add(example_text(self.examples[pivot]))
            condition(pivot)
        return selected + [i for i in base if i not in selected]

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

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        query = query_text(input, self.examples)
        self._query_slots(query)
        passage_scores = self._get_passage_index().scores(query)
        context, selected = self._context(query, passage_scores)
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
        total_chars = len(context) + self._prompt_local.slot_schema_chars
        self._prompt_local.context_chars = total_chars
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
            "memory_context_chars": total_chars,
            "solver_memory_context_chars": len(context),
            "slot_schema_context_chars": self._prompt_local.slot_schema_chars,
            "slot_projection_attempted": self._prompt_local.slot_projection_attempted,
            "slot_projection_accepted": self._prompt_local.slot_projection_accepted,
            "indexed_slot_sources": len(self.slot_records),
            "slot_learning_calls": self.slot_learning_calls,
            "supervised_metric_features": len(self._get_metric()),
            "excerpted_examples": excerpted,
            "output_contract": contract,
            "selection_mechanism": "grounded_semantic_role_conditioned_determinant",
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
            self._prompt_local.context_chars = 0
        self._learn_slots()

    def get_context_length(self) -> int:
        return getattr(self._prompt_local, "context_chars", 0)

    def get_state(self) -> str:
        return json.dumps({'examples': self.examples, 'slot_schema': self.slot_schema,
                           'slot_records': self.slot_records,
                           'next_slot_checkpoint': self.next_slot_checkpoint,
                           'slot_learning_calls': self.slot_learning_calls}, ensure_ascii=False)

    def set_state(self, state: str) -> None:
        self._contract = None
        self._contract_built = False
        data = json.loads(state)
        self.examples = data.get('examples', [])
        self.slot_schema = self._validate_schema(data.get('slot_schema'))
        self.slot_records = {}
        for key, rows in data.get('slot_records', {}).items():
            if not str(key).isdigit() or not 0 <= int(key) < len(self.examples):
                continue
            i = int(key)
            facts = self._validate_facts(example_text(self.examples[i]), rows)
            if facts:
                self.slot_records[i] = facts
        self.next_slot_checkpoint = max(8, int(data.get('next_slot_checkpoint', 8)))
        self.slot_learning_calls = int(data.get('slot_learning_calls', 0))
        self._prompt_local.semantic_query = None
        self._prompt_local.context_chars = 0
        self._index = None
        self._schema = None
        self._metric = None
        self._metric_vectors = None
        self._passage_index = None
        self._spans = []
        self._by_case = {}
        self._context_chars = 0
