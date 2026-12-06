"""Contrastive Error Memory — prioritizes showing corrected mistakes.

Instead of treating all examples equally, this system separates examples into
"corrections" (where the model was wrong) and "references" (where it was right).
At prediction time, corrections are shown first in a contrastive
"wrong → correct" format, followed by standard reference examples.
This teaches the model what mistakes to avoid.
"""

import hashlib
import json
import random
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

PREDICT_PROMPT = """{corrections_section}Solve the problem below based on the examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Study any corrections above to avoid similar mistakes
- Follow the patterns shown in the examples
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

MAX_CHARS = 30000
CORRECTION_BUDGET_RATIO = 0.4


def _seed_for_input(text: str) -> int:
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")


class ContrastiveErrorMemory(MemorySystem):
    """Memory that prioritizes showing corrected mistakes over plain examples."""

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.corrections: list[dict[str, str]] = []
        self.references: list[dict[str, str]] = []

    def _format_corrections(self, seed: int | None = None) -> str:
        if not self.corrections:
            return ""

        to_use = list(self.corrections)
        if seed is not None:
            rng = random.Random(seed)
            rng.shuffle(to_use)

        budget = int(MAX_CHARS * CORRECTION_BUDGET_RATIO)
        parts = []
        total_chars = 0
        for c in to_use:
            question = c.get("raw_question", c["input"])
            part = (
                f"Q: {question}\n"
                f"Wrong answer: {c['wrong_prediction']}\n"
                f"Correct answer: {c['target']}"
            )
            if total_chars + len(part) > budget:
                break
            parts.append(part)
            total_chars += len(part) + 2

        if not parts:
            return ""
        corrections_text = "\n\n".join(parts)
        return (
            f"**Past mistakes to learn from (wrong → correct):**\n"
            f"{corrections_text}\n\n"
        )

    def _format_references(self, seed: int | None = None, remaining_budget: int = 0) -> str:
        if not self.references:
            return ""

        to_use = list(self.references)
        if seed is not None:
            rng = random.Random(seed)
            rng.shuffle(to_use)

        budget = remaining_budget if remaining_budget > 0 else int(MAX_CHARS * (1 - CORRECTION_BUDGET_RATIO))
        parts = []
        total_chars = 0
        for ex in to_use:
            question = ex.get("raw_question", ex["input"])
            part = f"Q: {question}\nA: {ex['target']}"
            if total_chars + len(part) > budget:
                break
            parts.append(part)
            total_chars += len(part) + 2

        return "\n\n".join(parts)

    def predict(self, input_text: str) -> tuple[str, dict[str, Any]]:
        seed = _seed_for_input(input_text)
        corrections_section = self._format_corrections(seed=seed)
        corrections_len = len(corrections_section)
        remaining = MAX_CHARS - corrections_len
        examples_section = self._format_references(seed=seed, remaining_budget=remaining)

        prompt = PREDICT_PROMPT.format(
            corrections_section=corrections_section,
            examples_section=examples_section,
            input=input_text,
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {
            "full_response": response,
            "num_corrections": len(self.corrections),
            "num_references": len(self.references),
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            base = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                base["raw_question"] = r["raw_question"]

            if r["was_correct"]:
                self.references.append(base)
            else:
                base["wrong_prediction"] = r["prediction"]
                self.corrections.append(base)

    def get_state(self) -> str:
        return json.dumps(
            {
                "corrections": self.corrections,
                "references": self.references,
            },
            indent=2,
        )

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.corrections = data.get("corrections", [])
        self.references = data.get("references", [])
