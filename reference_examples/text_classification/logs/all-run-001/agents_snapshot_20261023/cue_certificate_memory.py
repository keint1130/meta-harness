"""Remember minimal literal cue certificates checked against every counterexample."""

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


class CueCertificateMemory(MemorySystem):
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
        self._certificates = None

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

    def _get_certificates(self) -> list[dict[str, Any]]:
        if self._certificates is not None:
            return self._certificates
        groups: dict[str, list[int]] = {}
        for i, example in enumerate(self.examples):
            groups.setdefault(example_text(example), []).append(i)
        groups = {s: ids for s, ids in groups.items()
                  if len({self.examples[i]['target'] for i in ids}) == 1}
        rows = list(groups.items())
        features = [set(feature_counts(source)) for source, _ in rows]
        frequency = Counter(term for terms in features for term in terms)
        schema = self._get_schema()
        certificates = []
        for component in sorted(schema['support']):
            positives = {j for j, (_, ids) in enumerate(rows)
                         if component in schema['parts'][self.examples[ids[0]]['target']]}
            negatives = set(range(len(rows))) - positives
            if len(positives) < 4 or not negatives:
                continue
            # A literal cue must hit EVERY negative-source difference set.
            # The prototype selected singleton hitting sets: two-cue clauses
            # generalized worse and absence predicates are unsafe for excerpts.
            support = Counter(t for j in positives for t in features[j])
            candidates = [t for t, count in support.items()
                          if count >= 4 and frequency[t] < len(rows)]
            candidates.sort(key=lambda t: (
                -(support[t] / len(positives)
                  - (frequency[t] - support[t]) / len(negatives)), len(t), t))
            for cue in candidates[:32]:
                if any(cue in features[j] for j in negatives):
                    continue
                witnesses = [j for j in positives if cue in features[j]]
                buckets = Counter(int(hashlib.sha256(rows[j][0].encode()).hexdigest(), 16) % 2
                                  for j in witnesses)
                if min(buckets.get(0, 0), buckets.get(1, 0)) < 2:
                    continue
                certificates.append({'component': component, 'cue': cue,
                                     'sources': [rows[j][1][0] for j in sorted(witnesses)],
                                     'negative_sources': len(negatives)})
        self._certificates = certificates
        return certificates

    @staticmethod
    def _cue_quote(text: str, cue: str):
        literal = ''.join(normalize(cue[2:]).split())
        mapped = [(character, offset) for offset, original in enumerate(text)
                  for character in normalize(original) if not character.isspace()]
        compact = ''.join(c for c, _ in mapped)
        if not literal:
            return None
        start = compact.find(literal)
        while start >= 0:
            left = max(0, mapped[start][1] - 24)
            right = min(len(text), mapped[start + len(literal) - 1][1] + 25)
            quote = text[left:right]
            if cue in feature_counts(quote):
                return {'start': left, 'end': right, 'quote': quote}
            start = compact.find(literal, start + 1)
        return None

    def _certificate_context(self, query, context, selected):
        features = feature_counts(query)
        options = []
        for card in self._get_certificates():
            if card['cue'] not in features:
                continue
            sources = [i for i in selected if i in card['sources']]
            quote = self._cue_quote(query, card['cue'])
            if len(sources) < 2 or quote is None:
                continue
            # Exact whole-source occurrences remain available even if a base
            # excerpt omitted the cue; quote them as additional evidence.
            witnesses = []
            for i in sources[:2]:
                span = self._cue_quote(example_text(self.examples[i]), card['cue'])
                if span is not None:
                    witnesses.append({'case_id': i, **span})
            if len(witnesses) == 2:
                options.append((card, quote, witnesses))
        options.sort(key=lambda row: (-len(row[0]['sources']), len(row[0]['cue']),
                                      row[0]['cue'], row[0]['component']))
        used = set()
        packed = []
        for card, quote, witnesses in options:
            if card['component'] in used:
                continue
            row = 'Literal cue certificate (association, not a decision rule): ' + json.dumps({
                'output_component': card['component'], 'cue': card['cue'][2:],
                'current_source_span': quote, 'supplied_source_spans': witnesses,
                'distinct_supporting_sources': len(card['sources']),
                'checked_counterexample_sources': card['negative_sources'],
            }, ensure_ascii=False)
            header = ('Observed cue associations below have no counterexamples in stored sources. '
                      'That does not establish entailment on the current problem. '
                      'Use the complete current facts and all applicable alternatives.\n')
            addition = header + '\n'.join(packed + [row])
            if len(context) + 2 + len(addition) <= 30000:
                packed.append(row)
                used.add(card['component'])
            if len(packed) == 4:
                break
        self._prompt_local.certificate_components = sorted(used)
        if not packed:
            return context
        return context + '\n\n' + header + '\n'.join(packed)

    def _context(
        self, query: str, passage_scores: list[float] | None = None
    ) -> tuple[str, list[int]]:
        self._prompt_local.certificate_components = []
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
        context = self._certificate_context(query, context, selected)
        return context, selected

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        query = query_text(input, self.examples)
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
        self._prompt_local.context_chars = len(context)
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
            "cue_certificate_components": getattr(self._prompt_local, "certificate_components", []),
            "retrieved_examples": selected,
            "inferred_separator": self._get_schema()["separator"],
            "memory_context_chars": len(context),
            "supervised_metric_features": len(self._get_metric()),
            "excerpted_examples": excerpted,
            "output_contract": contract,
            "selection_mechanism": "anchor_conditioned_determinant",
            "repair_attempted": attempted,
            "repair_accepted": repair_accepted,
            "initial_full_response": initial_response,
            "repair_full_response": repair_response,
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        if add_examples(self.examples, batch_results):
            self._contract = None
            self._contract_built = False
            self._certificates = None
            self._index = None
            self._schema = None
            self._metric = None
            self._metric_vectors = None
            self._passage_index = None
            self._spans = []
            self._by_case = {}
            self._context_chars = 0
            self._prompt_local.context_chars = 0

    def get_context_length(self) -> int:
        return getattr(self._prompt_local, "context_chars", 0)

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, ensure_ascii=False)

    def set_state(self, state: str) -> None:
        self._certificates = None
        self._prompt_local.context_chars = 0
        self._contract = None
        self._contract_built = False
        self.examples = json.loads(state).get("examples", [])
        self._index = None
        self._schema = None
        self._metric = None
        self._metric_vectors = None
        self._passage_index = None
        self._spans = []
        self._by_case = {}
        self._context_chars = 0
