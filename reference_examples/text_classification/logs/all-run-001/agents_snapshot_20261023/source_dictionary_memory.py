"""Factor repeated source text into a lossless, query-local phrase dictionary."""

import json
import re
from collections import Counter
from difflib import SequenceMatcher
from typing import Any

from ..llm import LLMCallable
from ..memory_features import SparseIndex, add_examples, example_text, pack_items, query_text
from ..memory_system import MemorySystem, extract_json_field


class SourceDictionaryMemory(MemorySystem):
    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, Any]] = []
        self._index: SparseIndex | None = None
        self._schema: dict[str, Any] | None = None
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

    def _encode_sources(self, texts: list[str]) -> tuple[list[str], list[list[str | int]]]:
        tokens = [re.findall(r"\w+|\s+|[^\w\s]", text) for text in texts]
        candidates: set[str] = set()
        for left, left_tokens in enumerate(tokens):
            for right_tokens in tokens[left + 1:]:
                matcher = SequenceMatcher(None, left_tokens, right_tokens, autojunk=False)
                for block in matcher.get_matching_blocks():
                    if block.size:
                        candidates.add("".join(left_tokens[block.a:block.a + block.size]))
        dictionary: list[str] = []
        segments: list[list[str | int]] = [[text] for text in texts]

        def size(parts: list[list[str | int]], entries: list[str]) -> int:
            return len(json.dumps({"dictionary": entries, "sources": parts}, ensure_ascii=False))

        used = size(segments, dictionary)
        for phrase in sorted(candidates, key=lambda phrase: (-len(phrase), phrase)):
            identifier = len(dictionary)
            proposal: list[list[str | int]] = []
            occurrences = 0
            for source_parts in segments:
                replaced: list[str | int] = []
                for part in source_parts:
                    if not isinstance(part, str) or phrase not in part:
                        replaced.append(part)
                        continue
                    pieces = part.split(phrase)
                    occurrences += len(pieces) - 1
                    for offset, piece in enumerate(pieces):
                        if offset:
                            replaced.append(identifier)
                        if piece:
                            replaced.append(piece)
                proposal.append(replaced)
            if occurrences < 2:
                continue
            proposed_size = size(proposal, dictionary + [phrase])
            if proposed_size < used:
                dictionary.append(phrase)
                segments = proposal
                used = proposed_size
        return dictionary, segments

    def _pack_cases(self, ranking: list[int]) -> tuple[str, list[int]]:
        plain, selected = pack_items([
            (position, f"Verified case {position}:\n{self._case(position)}")
            for position in ranking[:6]
        ])
        if not selected:
            return plain, selected
        texts = [example_text(self.examples[position]) for position in selected]
        dictionary, segments = self._encode_sources(texts)
        if not dictionary:
            return plain, selected
        cases = []
        for position, parts in zip(selected, segments):
            case = [position, parts, self.examples[position]["target"]]
            if "mistake" in self.examples[position]:
                case.append(self.examples[position]["mistake"])
            cases.append(case)
        encoded = (
            "Lossless source dictionary: JSON cases are [id, input parts, verified answer, optional incorrect answer]. "
            "Reconstruct input by concatenating string parts and dictionary[integer]; nothing is omitted.\n"
            + json.dumps({"dictionary": dictionary, "cases": cases}, ensure_ascii=False, separators=(",", ":"))
        )
        return (encoded if len(encoded) < len(plain) else plain), selected

    def _context(self, query: str) -> tuple[str, list[int]]:
        scores = self._get_index().scores(query)
        ranking = sorted(
            range(len(scores)), key=lambda position: (-scores[position], position)
        )
        if not ranking:
            return "", []
        schema = self._get_schema()
        case_context, selected = self._pack_cases(ranking)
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
            "source_encoding": "dictionary" if context.startswith("Lossless source dictionary:") else "literal",
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        if add_examples(self.examples, batch_results):
            self._index = None
            self._schema = None
            self._context_chars = 0

    def get_context_length(self) -> int:
        return self._context_chars

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, ensure_ascii=False)

    def set_state(self, state: str) -> None:
        self.examples = json.loads(state).get("examples", [])
        self._index = None
        self._schema = None
        self._context_chars = 0
