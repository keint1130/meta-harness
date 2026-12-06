"""Learn categorical input partitions with payload indexes and a global fallback."""

import json
import re
from collections import Counter, defaultdict
from typing import Any

from ..llm import LLMCallable
from ..memory_features import (
    SparseIndex, add_examples, example_text, normalize, pack_items, query_text,
)
from ..memory_system import MemorySystem, extract_json_field


class FieldPartitionMemory(MemorySystem):
    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, Any]] = []
        self._index: SparseIndex | None = None
        self._schema: dict[str, Any] | None = None
        self._routes: dict[str, dict[str, list[int]]] | None = None
        self._payload_indexes: dict[tuple[str, str], SparseIndex] = {}
        self._context_chars = 0

    @staticmethod
    def _field_values(text: str) -> dict[str, str]:
        parsed = {}
        duplicates = set()
        for line in text.splitlines():
            match = re.fullmatch(r"\s*([^:：\n]{1,48})[:：]\s*(.+?)\s*", line)
            if match:
                key, value = (normalize(part.strip()) for part in match.groups())
                if key in parsed:
                    duplicates.add(key)
                parsed[key] = value
        return {
            key: value for key, value in parsed.items()
            if key and value and key not in duplicates
        }

    def _get_routes(self) -> dict[str, dict[str, list[int]]]:
        if self._routes is None:
            groups = defaultdict(lambda: defaultdict(list))
            for position, example in enumerate(self.examples):
                for key, value in self._field_values(example_text(example)).items():
                    groups[key][value].append(position)
            self._routes = {
                key: dict(values) for key, values in sorted(groups.items())
                if len(values) >= 2
                and len(values) * 2 <= sum(len(group) for group in values.values())
                and sum(len(group) for group in values.values()) * 2 >= len(self.examples)
            }
        return self._routes

    def _payload(self, text: str) -> str:
        keys = set(self._get_routes())
        return "\n".join(
            line for line in text.splitlines()
            if not (keys & set(self._field_values(line)))
        ) or text

    def _route_for(self, query: str) -> tuple[str, str, list[int]] | None:
        fields = self._field_values(query)
        matches = [
            (key, fields[key], values[fields[key]])
            for key, values in self._get_routes().items()
            if key in fields and len(values.get(fields[key], [])) >= 2
        ]
        return min(matches, key=lambda item: (len(item[2]), item[0])) if matches else None

    def _rank_cases(self, query: str) -> list[int]:
        scores = self._get_index().scores(query)
        global_order = sorted(range(len(scores)), key=lambda position: (-scores[position], position))
        route = self._route_for(query)
        if route is None:
            return global_order
        key, value, bucket = route
        if (key, value) not in self._payload_indexes:
            self._payload_indexes[key, value] = SparseIndex([
                {"input": self._payload(example_text(self.examples[position]))}
                for position in bucket
            ])
        local_scores = self._payload_indexes[key, value].scores(self._payload(query))
        local_order = sorted(range(len(bucket)), key=lambda offset: (-local_scores[offset], offset))
        chosen = [bucket[offset] for offset in local_order[:4]]
        return chosen + [position for position in global_order if position not in chosen]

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

    def _context(self, query: str) -> tuple[str, list[int]]:
        scores = self._get_index().scores(query)
        ranking = self._rank_cases(query)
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
        route = self._route_for(query)
        if route is not None:
            key, value, bucket = route
            same_route = [position for position in selected if position in bucket]
            fallback = [position for position in selected if position not in bucket]
            grammar_parts.append((
                "route", f"Observed input partition: {json.dumps({key: value}, ensure_ascii=False)}; "
                f"supplied same-partition case IDs: {same_route}; global fallback case IDs: {fallback}. "
                "The partition is an input observation, not a predicted answer."
            ))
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
        route = self._route_for(query)
        self._context_chars = len(context)
        prompt = (
            "Solve the problem using input-partitioned verified cases and their observed output grammar.\n"
            "Same-partition cases share a learned categorical input field; they are ranked by the "
            "remaining payload. Global fallback cases preserve alternative analogies. Do not import "
            "a different case's context into this problem, and do not treat the route as a label. "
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
            "routing_fields": list(self._get_routes()),
            "query_partition": {"field": route[0], "value": route[1]} if route else None,
            "memory_context_chars": len(context),
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        if add_examples(self.examples, batch_results):
            self._index = None
            self._schema = None
            self._routes = None
            self._payload_indexes = {}
            self._context_chars = 0

    def get_context_length(self) -> int:
        return self._context_chars

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, ensure_ascii=False)

    def set_state(self, state: str) -> None:
        self.examples = json.loads(state).get("examples", [])
        self._index = None
        self._schema = None
        self._routes = None
        self._payload_indexes = {}
        self._context_chars = 0
