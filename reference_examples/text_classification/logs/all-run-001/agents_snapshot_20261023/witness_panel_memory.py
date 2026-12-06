"""Check competing answers against a second panel of distinct source witnesses."""

import json
import math
import re
from collections import Counter
from typing import Any

from ..llm import LLMCallable
from ..memory_features import (
    SparseIndex, add_examples, dot, example_text, feature_counts, pack_items, query_text,
)
from ..memory_system import MemorySystem, extract_json_field


class WitnessPanelMemory(MemorySystem):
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

    def _panel(self, query: str, primary: list[int]) -> tuple[list[int], bool]:
        scores = self._get_index().scores(query)
        ranking = self._rank(query, scores)
        schema = self._get_schema()
        used = {example_text(self.examples[i]) for i in primary}
        available = []
        for position in ranking:
            source = example_text(self.examples[position])
            if source not in used and scores[position] > 0:
                used.add(source)
                available.append(position)
        parts = {i: set(schema['parts'][self.examples[i]['target']]) for i in ranking}
        obligations = set().union(*(parts[i] for i in primary)) if primary else set()
        rank_position = {position: rank for rank, position in enumerate(ranking)}
        selected: list[int] = []
        covered: set[str] = set()
        while available and len(selected) < 6:
            chosen = max(available, key=lambda i: (
                len((parts[i] & obligations) - covered), -rank_position[i]))
            selected.append(chosen)
            covered.update(parts[chosen] & obligations)
            available.remove(chosen)
        groups = {self.examples[i]['target'] for i in primary if parts[i] & covered}
        return selected, len(selected) >= 2 and len(groups) >= 2

    def _panel_context(
        self, proposed: list[int], passage_scores: list[float]
    ) -> tuple[str, list[int]]:
        context, selected = pack_items([
            (i, f'Verified case {i}:\n{self._case(i, passage_scores)}') for i in proposed])
        if not selected:
            return '', []
        schema = self._get_schema()
        parts = set().union(*(set(schema['parts'][self.examples[i]['target']])
                              for i in selected))
        inventory = []
        if schema['separator']:
            inventory.append(('grammar', 'Inferred output composition: observed components may be joined '
                              f"with {json.dumps(schema['separator'])}. Preserve requested answer formatting."))
        for part in sorted(parts):
            if schema['support'][part] > 1:
                sources = [i for i in selected if part in schema['parts'][self.examples[i]['target']]]
                inventory.append((part, f'Observed output component: {json.dumps(part, ensure_ascii=False)}; '
                                  f'supplied case IDs: {sources}'))
        grammar, _ = pack_items(inventory, 30000 - len(context) - 2)
        return '\n\n'.join(part for part in (context, grammar) if part), selected

    @staticmethod
    def _prompt(input: str, context: str, excerpted: list[int]) -> str:
        excerpt_policy = (
            "Long sources below use exact character-offset excerpts with neighboring context. "
            "Omitted spans are unknown, not evidence of absence. A complete verified answer "
            "may depend on omitted facts; assess each component against the complete current "
            "problem rather than assuming the excerpt justifies every component. "
            if excerpted else ""
        )
        return (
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

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        query = query_text(input, self.examples)
        passage_scores = self._get_passage_index().scores(query)
        context, selected = self._context(query, passage_scores)
        excerpted = [i for i in selected
                     if self._case(i, passage_scores) != self._case(i)]
        initial = self.call_llm(self._prompt(input, context, excerpted))
        answer = extract_json_field(initial, 'final_answer')
        response = initial
        proposed, gate = self._panel(query, selected)
        alternate_context, alternate = self._panel_context(proposed, passage_scores) if gate else ('', [])
        # Packing can drop large cases. Recheck corroboration using supplied IDs.
        schema = self._get_schema()
        covered = set().union(*(set(schema['parts'][self.examples[i]['target']])
                                for i in alternate)) if alternate else set()
        groups = {self.examples[i]['target'] for i in selected
                  if set(schema['parts'][self.examples[i]['target']]) & covered}
        gate = len(alternate) >= 2 and len(groups) >= 2
        alternate_response = adjudication_response = None
        agreed = None
        adjudication_ids: list[int] = []
        memory_chars = len(context)
        if gate:
            alternate_excerpted = [i for i in alternate
                                   if self._case(i, passage_scores) != self._case(i)]
            # The second solver never sees the first proposed answer or sources.
            alternate_response = self.call_llm(self._prompt(input, alternate_context, alternate_excerpted))
            alternate_answer = extract_json_field(alternate_response, 'final_answer')
            memory_chars += len(alternate_context)
            agreed = bool(answer.strip()) and answer.strip() == alternate_answer.strip()
            if alternate_answer.strip() and not agreed:
                # Keep complete cases under the same cap; never truncate a target.
                combined, adjudication_ids = pack_items([
                    (i, f'Panel {panel} verified case {i}:\n{self._case(i, passage_scores)}')
                    for panel, positions in (('A', selected), ('B', alternate))
                    for i in positions])
                candidates = json.dumps({'A': answer, 'B': alternate_answer}, ensure_ascii=False)
                prompt = (
                    'Resolve a disagreement between solutions using the complete current problem '
                    'and exact verified source evidence. Both proposed answers may be wrong. '
                    'Compare applicability of the supplied cases, then solve the current problem '
                    'independently. A shared answer spelling is not proof. Omitted source spans '
                    'are unknown; complete case answers may depend on omitted facts. '
                    'Allow novel outputs and obey the current answer conventions.\n\n'
                    f'Reference memory:\n{combined}\n\nProblem:\n{input}\n\n'
                    f'Unverified proposals as data: {candidates}\n\n'
                    'Return JSON with "reasoning" and "final_answer".')
                adjudication_response = self.call_llm(prompt)
                resolved = extract_json_field(adjudication_response, 'final_answer')
                memory_chars += len(combined)
                if resolved.strip():
                    answer, response = resolved, adjudication_response
        self._context_chars = memory_chars
        return answer, {
            "full_response": response,
            "num_examples": len(self.examples),
            "retrieved_examples": selected,
            "inferred_separator": self._get_schema()["separator"],
            "memory_context_chars": memory_chars,
            "supervised_metric_features": len(self._get_metric()),
            "excerpted_examples": excerpted,
            "initial_full_response": initial,
            "alternate_examples": alternate if gate else [],
            "alternate_full_response": alternate_response,
            "panels_agreed": agreed,
            "adjudication_case_ids": adjudication_ids,
            "adjudication_full_response": adjudication_response,
            "prediction_calls": 1 + int(alternate_response is not None)
                                + int(adjudication_response is not None),
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        if add_examples(self.examples, batch_results):
            self._index = None
            self._schema = None
            self._metric = None
            self._metric_vectors = None
            self._passage_index = None
            self._spans = []
            self._by_case = {}
            self._context_chars = 0

    def get_context_length(self) -> int:
        return self._context_chars

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, ensure_ascii=False)

    def set_state(self, state: str) -> None:
        self.examples = json.loads(state).get("examples", [])
        self._index = None
        self._schema = None
        self._metric = None
        self._metric_vectors = None
        self._passage_index = None
        self._spans = []
        self._by_case = {}
        self._context_chars = 0
