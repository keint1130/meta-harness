"""Traverse a component-to-case graph for independently grounded output witnesses."""

import json
from collections import Counter, defaultdict
from typing import Any

from ..llm import LLMCallable
from ..memory_features import SparseIndex, add_examples, example_text, pack_items, query_text
from ..memory_system import MemorySystem, extract_json_field


class ComponentWitnessMemory(MemorySystem):
    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, Any]] = []
        self._index: SparseIndex | None = None
        self._schema: dict[str, Any] | None = None
        self._graph: dict[str, list[int]] | None = None
        self._context_chars = 0

    def _get_graph(self) -> dict[str, list[int]]:
        if self._graph is None:
            graph = defaultdict(list)
            parts = self._get_schema()["parts"]
            for position, example in enumerate(self.examples):
                for component in sorted(set(parts[example["target"]])):
                    graph[component].append(position)
            self._graph = dict(graph)
        return self._graph

    def _select_witnesses(self, query: str) -> list[int]:
        scores = self._get_index().scores(query)
        order = sorted(range(len(scores)), key=lambda position: (-scores[position], position))
        parts = self._get_schema()["parts"]
        graph = self._get_graph()
        active = list(dict.fromkeys(
            component for position in order[:6]
            for component in parts[self.examples[position]["target"]]
            if len(graph[component]) > 1
        ))
        chosen = order[:1]
        for component in active:
            sources = sorted(graph[component], key=lambda position: (-scores[position], position))
            first = sources[0]
            first_parts = set(parts[self.examples[first]["target"]])
            companions = first_parts - {component}
            alternatives = [
                position for position in sources[1:]
                if set(parts[self.examples[position]["target"]]) != first_parts
            ]

            def separation(position: int) -> tuple[float, float, int]:
                other = set(parts[self.examples[position]["target"]]) - {component}
                overlap = len(companions & other) / max(1, len(companions | other))
                return overlap, -scores[position], position

            alternatives.sort(key=separation)
            for position in [first] + alternatives[:1]:
                if position not in chosen and len(chosen) < 6 and scores[position] > 0:
                    chosen.append(position)
        chosen.extend(position for position in order if position not in chosen)
        return chosen[:6]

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
        ranking = self._select_witnesses(query)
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
        for position in range(len(self.examples)):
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
            companion_sets = {
                tuple(sorted(set(schema["parts"][self.examples[position]["target"]]) - {component}))
                for position in sources
            }
            witness_summary = (
                f"; distinct supplied companion sets: {len(companion_sets)}" if sources else ""
            )
            grammar_parts.append((
                component, f"Observed output component: {json.dumps(component, ensure_ascii=False)}; "
                f"training support: {support[component]}; supplied case IDs: {sources}{witness_summary}"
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
            "Solve the problem using a graph of output components and exact verified source cases.\n"
            "Some witnesses were reached through a shared component rather than input similarity. "
            "Compare witnesses with different companion outputs to isolate the facts supporting "
            "each component; do not transfer their other components. A case omitting a component "
            "is not proof that the component is impossible in the current problem. "
            "Different companion sets help assess a component separately; repeated co-occurrence "
            "alone does not establish independent support. "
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
            "witness_components": {
                component: [position for position in selected if position in sources]
                for component, sources in self._get_graph().items()
                if len(sources) > 1 and any(position in sources for position in selected)
            },
            "memory_context_chars": len(context),
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        if add_examples(self.examples, batch_results):
            self._index = None
            self._schema = None
            self._graph = None
            self._context_chars = 0

    def get_context_length(self) -> int:
        return self._context_chars

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, ensure_ascii=False)

    def set_state(self, state: str) -> None:
        self.examples = json.loads(state).get("examples", [])
        self._index = None
        self._schema = None
        self._graph = None
        self._context_chars = 0
