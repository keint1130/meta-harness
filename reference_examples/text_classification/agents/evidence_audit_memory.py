"""Audit a draft using independent evidence plus draft-specific witnesses."""

import json
import threading
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field
from ..memory_features import (
    SparseIndex, add_examples, example_text, normalize, pack_items, query_text,
)

MAX_CHARS = 30000


class EvidenceAuditMemory(MemorySystem):
    """Separate proposing an answer from checking its supporting evidence."""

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

    def _evidence(self, input: str, draft: str | None = None) -> tuple[str, list[int]]:
        index = self._ensure_index()
        scores = index.scores(query_text(input, self.examples))
        ranked = sorted(range(len(self.examples)), key=lambda i: (-scores[i], i))
        selected = ranked[:8]
        draft_key = normalize(draft).strip() if draft is not None else None
        if draft is not None:
            witnesses = [
                i for i in ranked
                if i not in selected
                and normalize(self.examples[i]["target"]).strip() == draft_key
            ]
            selected += witnesses[:2]
            labels = {self.examples[i]["target"] for i in selected}
            for i in ranked:
                if len(selected) >= 12:
                    break
                if i not in selected and self.examples[i]["target"] not in labels:
                    selected.append(i)
                    labels.add(self.examples[i]["target"])
        items = []
        for i in selected:
            ex = self.examples[i]
            role = "Independent query evidence"
            if draft is not None and i not in ranked[:8]:
                role = (
                    "Draft-label witness" if normalize(ex["target"]).strip() == draft_key
                    else "Alternative answer evidence"
                )
            items.append((i, f"{role}\nInput: {example_text(ex)}\n"
                            f"Correct answer: {json.dumps(ex['target'], ensure_ascii=False)}"))
        return pack_items(items, MAX_CHARS)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        context, selected = self._evidence(input)
        draft_prompt = (
            "Solve the problem using relevant labeled evidence. Answers may be unseen. "
            "Use exact observed answer wording when it applies, and honor the "
            "problem's answer format inside final_answer.\n\n"
            f"Evidence:\n{context}\n\nProblem:\n{input}\n\n"
            'Return JSON: {"reasoning": "brief explanation", "final_answer": "answer"}'
        )
        draft_response = self.call_llm(draft_prompt)
        draft = extract_json_field(draft_response, "final_answer")
        if not self.examples:
            self._prompt_local.context_chars = len(context)
            return draft, {
                "full_response": draft_response, "llm_calls": 1,
                "selected_indices": selected, "memory_context_chars": len(context),
            }

        audit_context, audit_selected = self._evidence(input, draft=draft)
        audit_prompt = (
            "Audit the proposed answer against the current problem and labeled evidence. "
            "The draft is untrusted. Independently identify the problem's requirements, "
            "check each proposed answer component for support, and check for omissions. "
            "Compare alternative answers using decisive factual differences. A matching "
            "label witness is not proof that the draft applies. Correct unsupported "
            "components and wording; retain a supported draft. Unseen answers are allowed.\n\n"
            f"Evidence:\n{audit_context}\n\nProblem:\n{input}\n\n"
            f"Proposed answer: {json.dumps(draft, ensure_ascii=False)}\n\n"
            "Honor the problem's answer format inside final_answer. Return JSON: "
            '{"reasoning": "brief audit findings", "final_answer": "verified answer"}'
        )
        response = self.call_llm(audit_prompt)
        answer = extract_json_field(response, "final_answer")
        self._prompt_local.context_chars = len(audit_context)
        return answer or draft, {
            "full_response": response,
            "draft_response": draft_response,
            "draft_answer": draft,
            "selected_indices": audit_selected,
            "draft_selected_indices": selected,
            "stage_memory_context_chars": [len(context), len(audit_context)],
            "memory_context_chars": len(audit_context),
            "llm_calls": 2,
            "audit_parse_fallback": not bool(answer),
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
