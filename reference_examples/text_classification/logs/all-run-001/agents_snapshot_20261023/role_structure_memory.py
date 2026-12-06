"""Retrieve renamed structural analogies through recurrent local variable roles."""

import json
import math
import re
import unicodedata
from collections import Counter
from typing import Any

from ..llm import LLMCallable
from ..memory_features import (
    SparseIndex, add_examples, dot, example_text, feature_counts, pack_items, query_text,
)
from ..memory_system import MemorySystem, extract_json_field


class RoleStructureMemory(MemorySystem):
    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, Any]] = []
        self._index: SparseIndex | None = None
        self._schema: dict[str, Any] | None = None
        self._metric: dict[str, float] | None = None
        self._metric_vectors: list[dict[str, float]] | None = None
        self._structure_index: tuple[
            dict[str, float], list[dict[str, float]]
        ] | None = None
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

    def _case(self, position: int) -> str:
        example = self.examples[position]
        part = f"Input: {example_text(example)}\nVerified answer: {example['target']}"
        if "mistake" in example:
            part += f"\nPreviously incorrect answer: {example['mistake']}"
        return part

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

    def _base_rank(self, query: str, scores: list[float]) -> list[int]:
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

    @staticmethod
    def _structure_counts(text: str) -> Counter[str]:
        tokens = re.findall(
            r"\d+|[^\W\d_]+|_|[^\w\s]", unicodedata.normalize("NFKC", text)
        )
        features: Counter[str] = Counter()
        for width in (2, 3, 4):
            for start in range(len(tokens) - width + 1):
                bindings = {}
                pattern = []
                for token in tokens[start:start + width]:
                    if token.isdigit():
                        kind = "number"
                    elif token.isalpha():
                        kind = "upper" if token.isupper() else "lower" if token.islower() else "word"
                    else:
                        pattern.append(("literal", token))
                        continue
                    key = (kind, token.casefold())
                    role = bindings.setdefault(key, len(bindings))
                    pattern.append((kind, role))
                variables = [part for part in pattern if part[0] != "literal"]
                if len(set(variables)) == len(variables):
                    continue
                features[json.dumps(
                    pattern, ensure_ascii=False, separators=(",", ":")
                )] += 1
        return features

    @staticmethod
    def _structure_vector(
        counts: Counter[str], weights: dict[str, float]
    ) -> dict[str, float]:
        vector = {
            term: (1 + math.log(count)) * weights[term]
            for term, count in counts.items() if term in weights
        }
        norm = math.sqrt(sum(weight * weight for weight in vector.values())) or 1.0
        return {term: weight / norm for term, weight in vector.items()}

    def _get_structure_index(self) -> tuple[dict[str, float], list[dict[str, float]]]:
        if self._structure_index is None:
            counts = [
                self._structure_counts(example_text(example)) for example in self.examples
            ]
            frequency = Counter(term for source in counts for term in source)
            weights = {
                term: math.log((len(counts) + 1) / (count + 0.5))
                for term, count in frequency.items()
            }
            vectors = [self._structure_vector(source, weights) for source in counts]
            self._structure_index = weights, vectors
        return self._structure_index

    def _rank(self, query: str, scores: list[float]) -> list[int]:
        baseline = self._base_rank(query, scores)
        weights, vectors = self._get_structure_index()
        structure_vector = self._structure_vector(self._structure_counts(query), weights)
        if not structure_vector:
            return baseline
        if self._metric_vectors is None:
            self._metric_vectors = [
                self._metric_vector(counts) for counts in self._get_index().counts
            ]
        query_vector = self._metric_vector(feature_counts(query))
        fused = [
            dot(query_vector, metric) * dot(structure_vector, structure)
            for metric, structure in zip(self._metric_vectors, vectors)
        ]
        if not any(fused):
            return baseline
        order = {position: rank for rank, position in enumerate(baseline)}
        ranking = sorted(baseline, key=lambda position: (-fused[position], order[position]))
        anchors = baseline[:2]
        return anchors + [position for position in ranking if position not in anchors]

    def _context(self, query: str) -> tuple[str, list[int]]:
        scores = self._get_index().scores(query)
        ranking = self._rank(query, scores)
        if not ranking:
            return "", []
        schema = self._get_schema()
        case_context, selected = pack_items([
            (position, f"Verified case {position}:\n{self._case(position)}")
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
        context, selected = self._context(query)
        self._context_chars = len(context)
        prompt = (
            "Solve the problem using exact verified cases and their observed output grammar.\n"
            "Output components are reusable spellings, not a closed answer list or predictions. "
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
        return extract_json_field(response, "final_answer"), {
            "full_response": response,
            "num_examples": len(self.examples),
            "retrieved_examples": selected,
            "inferred_separator": self._get_schema()["separator"],
            "memory_context_chars": len(context),
            "supervised_metric_features": len(self._get_metric()),
            "structural_features": len(self._get_structure_index()[0]),
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        if add_examples(self.examples, batch_results):
            self._index = None
            self._schema = None
            self._metric = None
            self._metric_vectors = None
            self._structure_index = None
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
        self._structure_index = None
        self._context_chars = 0
