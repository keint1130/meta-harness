"""Reflexion Learner — few-shot + LLM-distilled error lessons.

After each training batch, uses the LLM to analyze errors and extract
compact decision rules. At prediction time, injects lessons before
few-shot examples so the model can avoid repeated mistakes.
"""

import hashlib
import json
import random
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

LESSON_PROMPT = """Analyze these classification errors and extract concise rules to avoid them in the future.

Errors:
{errors}

Write rules to help avoid these mistakes. Each rule should:
- Identify the specific pattern that led to the wrong answer
- State what the correct classification should be
- Be under 40 words

Format each rule on its own line starting with "RULE:"
Only output rules, nothing else."""

PREDICT_TEMPLATE = """{lessons_section}Solve the problem below based on the examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Apply any rules listed above to avoid common mistakes
- Follow the patterns shown in the examples
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

MAX_LESSON_CHARS = 4000
MAX_EXAMPLE_CHARS = 26000


def _seed_for_input(text: str) -> int:
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")


class ReflexionLearner(MemorySystem):
    """Few-shot memory augmented with LLM-generated error lessons."""

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self.lessons: list[str] = []
        self._error_buffer: list[dict[str, Any]] = []

    def _format_lessons_section(self) -> str:
        if not self.lessons:
            return ""
        parts = []
        total = 0
        for lesson in self.lessons:
            if total + len(lesson) > MAX_LESSON_CHARS:
                break
            parts.append(lesson)
            total += len(lesson) + 1
        header = "**Important rules learned from past errors:**\n"
        return header + "\n".join(f"- {r}" for r in parts) + "\n\n"

    def _format_examples_section(self, seed: int | None = None) -> str:
        if not self.examples:
            return ""
        to_use = list(self.examples)
        if seed is not None:
            rng = random.Random(seed)
            rng.shuffle(to_use)

        parts = []
        total = 0
        for ex in to_use:
            question = ex.get("raw_question", ex["input"])
            part = f"Q: {question}\nA: {ex['target']}"
            if total + len(part) > MAX_EXAMPLE_CHARS:
                break
            parts.append(part)
            total += len(part) + 2
        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        seed = _seed_for_input(input)
        lessons_section = self._format_lessons_section()
        examples_section = self._format_examples_section(seed=seed)
        prompt = PREDICT_TEMPLATE.format(
            lessons_section=lessons_section,
            examples_section=examples_section,
            input=input,
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {
            "full_response": response,
            "num_examples": len(self.examples),
            "num_lessons": len(self.lessons),
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)

        errors = [r for r in batch_results if not r["was_correct"]]
        self._error_buffer.extend(errors)

        if len(self._error_buffer) >= 5:
            self._distill_lessons()

    def _distill_lessons(self) -> None:
        if not self._error_buffer:
            return

        error_lines = []
        for e in self._error_buffer[-10:]:
            inp = e.get("raw_question", e["input"])[:150]
            error_lines.append(
                f'- Predicted "{e["prediction"]}" but correct was "{e["ground_truth"]}" for: {inp}'
            )

        prompt = LESSON_PROMPT.format(errors="\n".join(error_lines))
        response = self.call_llm(prompt)

        new_rules = []
        for line in response.split("\n"):
            line = line.strip()
            if line.upper().startswith("RULE:"):
                rule = line[5:].strip()
                if rule and rule not in self.lessons:
                    new_rules.append(rule)

        self.lessons.extend(new_rules)

        total_chars = sum(len(r) for r in self.lessons)
        while total_chars > MAX_LESSON_CHARS and len(self.lessons) > 5:
            removed = self.lessons.pop(0)
            total_chars -= len(removed)

        self._error_buffer.clear()

    def get_state(self) -> str:
        return json.dumps(
            {
                "examples": self.examples,
                "lessons": self.lessons,
                "error_buffer": [
                    {k: v for k, v in e.items() if k != "metadata"}
                    for e in self._error_buffer
                ],
            },
            indent=2,
        )

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self.lessons = data.get("lessons", [])
        self._error_buffer = data.get("error_buffer", [])
