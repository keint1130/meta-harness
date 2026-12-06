"""Pair relevant demonstrations with nearby, differently labeled alternatives."""

import json
import threading
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field
from ..memory_features import (
    SparseIndex, add_examples, dot, example_text, pack_items, query_text,
)

MAX_CHARS = 30000


class ContrastivePairMemory(MemorySystem):
    """Keep retrieval coverage, then organize the evidence by decision boundaries."""

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, Any]] = []
        self._index: SparseIndex | None = None
        self._index_lock = threading.Lock()

    def _ensure_index(self) -> SparseIndex:
        with self._index_lock:
            if self._index is None:
                self._index = SparseIndex(self.examples)
            return self._index

    def _groups(self, input: str) -> list[tuple[int, ...]]:
        index = self._ensure_index()
        scores = index.scores(query_text(input, self.examples))
        pool = sorted(range(len(self.examples)), key=lambda i: (-scores[i], i))[:8]
        groups = []
        while pool:
            anchor = pool.pop(0)
            rivals = [
                i for i in pool
                if self.examples[i]["target"] != self.examples[anchor]["target"]
            ]
            if not rivals:
                groups.append((anchor,))
                continue
            rival = max(
                rivals,
                key=lambda i: (dot(index.vectors[anchor], index.vectors[i]), -i),
            )
            pool.remove(rival)
            groups.append((anchor, rival))
        return groups

    def _format_group(self, group: tuple[int, ...]) -> str:
        parts = []
        for i in group:
            ex = self.examples[i]
            parts.append(
                f"Input: {example_text(ex)}\n"
                f"Correct answer: {json.dumps(ex['target'], ensure_ascii=False)}"
            )
        heading = "Contrastive pair" if len(group) == 2 else "Additional evidence"
        return heading + "\n" + "\n--- versus ---\n".join(parts)

    def _context(self, input: str) -> tuple[str, list[tuple[int, ...]]]:
        items = []
        for group in self._groups(input):
            block = self._format_group(group)
            if len(block) <= MAX_CHARS:
                items.append((group, block))
            else:
                # An oversized pair must not prevent its smaller member fitting.
                items.extend(((i,), self._format_group((i,))) for i in group)
        return pack_items(items, MAX_CHARS)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        context, groups = self._context(input)
        prompt = (
            "Solve the problem using the labeled evidence below when relevant.\n"
            "Each contrastive pair has different correct answers despite similar inputs. "
            "Identify the decisive differences before applying either answer. "
            "Similarity alone is not sufficient; do not combine both answers unless "
            "the current problem independently supports both. Answers may be unseen.\n\n"
            f"Evidence:\n{context}\n\nProblem:\n{input}\n\n"
            "Preserve the problem's answer format inside final_answer. Return JSON: "
            '{"reasoning": "brief evidence comparison", "final_answer": "answer"}'
        )
        response = self.call_llm(prompt)
        self._prompt_local.context_chars = len(context)
        return extract_json_field(response, "final_answer"), {
            "full_response": response,
            "selected_indices": [i for group in groups for i in group],
            "num_pairs": sum(len(group) == 2 for group in groups),
            "memory_context_chars": len(context),
            "llm_calls": 1,
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        with self._index_lock:
            if add_examples(self.examples, batch_results):
                self._index = None

    def get_context_length(self) -> int:
        return getattr(self._prompt_local, "context_chars", 0)

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, ensure_ascii=False)

    def set_state(self, state: str) -> None:
        with self._index_lock:
            self.examples = json.loads(state).get("examples", [])
            self._index = None
