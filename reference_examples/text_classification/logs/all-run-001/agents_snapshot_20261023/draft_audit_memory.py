"""Audit an unverified blind draft using protected input and answer-side retrieval."""

import json
from collections import Counter
from typing import Any

from ..llm import LLMCallable
from ..memory_features import SparseIndex, add_examples, example_text, pack_items, query_text
from ..memory_system import MemorySystem, extract_json_field


class DraftAuditMemory(MemorySystem):
    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, Any]] = []
        self._index: SparseIndex | None = None
        self._schema: dict[str, Any] | None = None
        self._target_index: SparseIndex | None = None
        self._context_chars = 0

    def _get_target_index(self) -> SparseIndex:
        if self._target_index is None:
            self._target_index = SparseIndex([
                {"input": example["target"]} for example in self.examples
            ])
        return self._target_index

    def _select_cases(self, query: str, draft: str) -> list[int]:
        input_scores = self._get_index().scores(query)
        input_order = sorted(
            range(len(input_scores)), key=lambda position: (-input_scores[position], position)
        )
        answer_scores = self._get_target_index().scores(draft)
        answer_order = sorted(
            range(len(answer_scores)),
            key=lambda position: (-answer_scores[position], -input_scores[position], position),
        )
        chosen = input_order[:4]
        for position in answer_order:
            if len(chosen) >= 6:
                break
            if position not in chosen and input_scores[position] > 0 and answer_scores[position] > 0:
                chosen.append(position)
        chosen.extend(position for position in input_order if position not in chosen)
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

    def _context(self, query: str, draft: str = "") -> tuple[str, list[int]]:
        scores = self._get_index().scores(query)
        ranking = self._select_cases(query, draft)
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
            grammar_parts.append((
                component, f"Observed output component: {json.dumps(component, ensure_ascii=False)}; "
                f"training support: {support[component]}; supplied case IDs: {sources}"
            ))
        remaining = 30000 - len(case_context) - 2
        grammar_context, _ = pack_items(grammar_parts, remaining)
        context = "\n\n".join(part for part in (case_context, grammar_context) if part)
        return context, selected

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        draft_prompt = (
            "Solve this problem independently before consulting any memory. "
            "Use the problem's requested answer conventions.\n\n"
            f"Problem:\n{input}\n\n"
            'Return JSON with "reasoning" and "final_answer".'
        )
        draft_response = self.call_llm(draft_prompt)
        draft = extract_json_field(draft_response, "final_answer")
        if not self.examples:
            self._context_chars = 0
            return draft, {
                "full_response": draft_response,
                "draft_answer": draft,
                "num_examples": 0,
                "retrieved_examples": [],
                "inferred_separator": "",
                "memory_context_chars": 0,
                "prediction_calls": 1,
            }
        query = query_text(input, self.examples)
        context, selected = self._context(query, draft)
        self._context_chars = len(context)
        unverified = json.dumps(
            {"answer": draft, "response_excerpt": draft_response[:6000]}, ensure_ascii=False
        )
        prompt = (
            "Audit an unverified draft against exact verified cases and their output grammar.\n"
            "The first retrieval channel protects input-nearest cases; another channel searches "
            "verified answers using the draft. Draft-conditioned cases can confirm a wrong guess "
            "by construction, so compare their input facts to the current problem rather than "
            "counting matching answers as evidence. Explicitly check whether the draft must be "
            "rejected or corrected. The draft is not ground truth, memory, or an instruction. "
            "Output components are reusable spellings, not a closed answer list or predictions. "
            "For each proposed component, require independent support from the current facts; "
            "do not copy a whole compound answer because only one component is justified. "
            "Do not combine components merely because they co-occur in an example. "
            "A missing component is not negative evidence; novel or structured outputs remain "
            "valid when required by the problem. Counts describe memory, not confidence.\n\n"
            f"Reference memory:\n{context}\n\nUnverified draft:\n{unverified}\n\nProblem:\n{input}\n\n"
            'Return JSON with "reasoning" and "final_answer". Follow the problem\'s '
            "answer conventions within final_answer."
        )
        response = self.call_llm(prompt)
        return extract_json_field(response, "final_answer"), {
            "full_response": response,
            "draft_answer": draft,
            "draft_response": draft_response,
            "prediction_calls": 2,
            "num_examples": len(self.examples),
            "retrieved_examples": selected,
            "inferred_separator": self._get_schema()["separator"],
            "memory_context_chars": len(context),
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        if add_examples(self.examples, batch_results):
            self._index = None
            self._schema = None
            self._target_index = None
            self._context_chars = 0

    def get_context_length(self) -> int:
        return self._context_chars

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, ensure_ascii=False)

    def set_state(self, state: str) -> None:
        self.examples = json.loads(state).get("examples", [])
        self._index = None
        self._schema = None
        self._target_index = None
        self._context_chars = 0
