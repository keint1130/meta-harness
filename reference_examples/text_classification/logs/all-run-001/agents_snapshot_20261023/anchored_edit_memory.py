"""Compile reversible source-bound edit ledgers for transformation analogies."""

import json
from difflib import SequenceMatcher
from typing import Any

from ..llm import LLMCallable
from ..memory_features import SparseIndex, add_examples, example_text, pack_items, query_text
from ..memory_system import MemorySystem, extract_json_field


class AnchoredEditMemory(MemorySystem):
    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, Any]] = []
        self._index: SparseIndex | None = None
        self._programs: dict[int, list[dict[str, Any]]] = {}
        self._context_chars = 0

    @staticmethod
    def _reconstruct(source: str, changes: list[dict[str, Any]]) -> str | None:
        cursor = 0
        pieces = []
        for change in changes:
            start, end = change["start"], change["end"]
            if not cursor <= start <= end <= len(source):
                return None
            if source[start:end] != change["old"]:
                return None
            pieces.extend((source[cursor:start], change["new"]))
            cursor = end
        pieces.append(source[cursor:])
        return "".join(pieces)

    @classmethod
    def _compile_program(cls, source: str, target: str) -> list[dict[str, Any]]:
        blocks = SequenceMatcher(None, source, target, autojunk=False).get_opcodes()
        equal = sum(end - start for tag, start, end, _, _ in blocks if tag == "equal")
        if equal * 2 < max(len(source), len(target)):
            return []
        changes = []
        for ordinal, (tag, start, end, target_start, target_end) in enumerate(blocks):
            if tag == "equal":
                continue
            left = ""
            right = ""
            if ordinal and blocks[ordinal - 1][0] == "equal":
                left = source[max(blocks[ordinal - 1][1], start - 8):start]
            if ordinal + 1 < len(blocks) and blocks[ordinal + 1][0] == "equal":
                right = source[end:min(blocks[ordinal + 1][2], end + 8)]
            changes.append({
                "start": start,
                "end": end,
                "old": source[start:end],
                "new": target[target_start:target_end],
                "left": left,
                "right": right,
            })
        return changes if cls._reconstruct(source, changes) == target else []

    @staticmethod
    def _matching_edits(query: str, changes: list[dict[str, Any]]) -> list[int]:
        matched = []
        for ordinal, change in enumerate(changes):
            pattern = change["left"] + change["old"] + change["right"]
            if not pattern or not (change["left"] or change["right"]):
                continue
            offset = query.find(pattern)
            if offset >= 0 and query.find(pattern, offset + 1) < 0:
                matched.append(ordinal)
        return matched

    def _get_index(self) -> SparseIndex:
        if self._index is None:
            self._index = SparseIndex(self.examples)
        return self._index

    def _case(self, position: int) -> str:
        example = self.examples[position]
        part = f"Input: {example_text(example)}\nVerified answer: {example['target']}"
        if "mistake" in example:
            part += f"\nPreviously incorrect answer: {example['mistake']}"
        return part

    def _context(self, query: str) -> tuple[str, list[int]]:
        scores = self._get_index().scores(query)
        matches = {
            position: self._matching_edits(query, changes)
            for position, changes in self._programs.items()
        }

        def rank(position: int) -> tuple[float, float, int]:
            changes = self._programs.get(position, [])
            coverage = len(matches.get(position, [])) / len(changes) if changes else 0.0
            return scores[position] * (1 + coverage), scores[position], -position

        ranking = sorted(range(len(scores)), key=rank, reverse=True)
        case_context, selected = pack_items([
            (position, f"Verified source case {position}:\n{self._case(position)}")
            for position in ranking[:6]
        ])
        ledgers = []
        for position in selected:
            changes = self._programs.get(position)
            if changes:
                ledgers.append((
                    position, f"Verified edit ledger for supplied case {position}:\n"
                    f"{json.dumps(changes, ensure_ascii=False)}\n"
                    f"Edits with unique source-context matches in this problem: {matches[position]}"
                ))
        ledger_context, _ = pack_items(ledgers, 30000 - len(case_context) - 2)
        return "\n\n".join(part for part in (case_context, ledger_context) if part), selected

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        query = query_text(input, self.examples)
        context, selected = self._context(query)
        self._context_chars = len(context)
        prompt = (
            "Solve the problem using verified source cases and source-bound edit analogies.\n"
            "Each edit ledger exactly reconstructs its own verified answer: retain untouched "
            "source spans and replace source[start:end] with new. Offsets refer ONLY to that "
            "source case, never to the current input. Anchors describe where its edit occurred; "
            "a matching anchor is a retrieval hint, not proof that the edit transfers. "
            "Reason about the current problem before adapting any change; do not execute "
            "these edits blindly or copy an old structured answer. Cases without ledgers "
            "are ordinary verified examples. Novel answers remain possible.\n\n"
            f"Reference memory:\n{context}\n\nProblem:\n{input}\n\n"
            'Return JSON with "reasoning" and "final_answer". Follow the problem\'s '
            "answer conventions within final_answer."
        )
        response = self.call_llm(prompt)
        return extract_json_field(response, "final_answer"), {
            "full_response": response,
            "num_examples": len(self.examples),
            "retrieved_examples": selected,
            "num_edit_programs": len(self._programs),
            "memory_context_chars": len(context),
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        previous = len(self.examples)
        if add_examples(self.examples, batch_results):
            for position in range(previous, len(self.examples)):
                example = self.examples[position]
                changes = self._compile_program(example_text(example), example["target"])
                if changes:
                    self._programs[position] = changes
            self._index = None
            self._context_chars = 0

    def get_context_length(self) -> int:
        return self._context_chars

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, ensure_ascii=False)

    def set_state(self, state: str) -> None:
        self.examples = json.loads(state).get("examples", [])
        self._programs = {}
        for position, example in enumerate(self.examples):
            changes = self._compile_program(example_text(example), example["target"])
            if changes:
                self._programs[position] = changes
        self._index = None
        self._context_chars = 0
