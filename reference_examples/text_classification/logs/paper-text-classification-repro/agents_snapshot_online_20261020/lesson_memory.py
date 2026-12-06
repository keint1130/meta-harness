"""Lesson Memory — LLM-synthesized error rules + raw examples.

Instead of showing only raw Q/A pairs, this system uses the LLM to analyze
batches of errors and synthesize concise correction rules (lessons).
At prediction time, these lessons are injected as guidelines alongside
a small set of raw examples for grounding.
"""

import hashlib
import json
import random
import re
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

LESSON_GENERATION_PROMPT = """Analyze these prediction errors and extract 1-3 concise, general rules to avoid similar mistakes in the future.

{errors_section}

Write each rule as a single actionable sentence. Focus on PATTERNS across errors, not individual cases.
Each rule must start on a new line with "Rule:" prefix.
Do NOT reference specific examples. Write rules that generalize."""

PREDICT_PROMPT = """{guidelines_section}Solve the problem below.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Apply any guidelines above to avoid known mistakes
- Follow the patterns shown in the examples
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

MAX_CHARS = 30000
LESSON_BATCH_SIZE = 5
MAX_LESSONS = 30


def _seed_for_input(text: str) -> int:
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")


class LessonMemory(MemorySystem):
    """Memory system that synthesizes error lessons via LLM."""

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.lessons: list[str] = []
        self.examples: list[dict[str, str]] = []
        self.error_buffer: list[dict[str, Any]] = []

    def _format_guidelines(self) -> str:
        if not self.lessons:
            return ""
        lines = "\n".join(f"- {lesson}" for lesson in self.lessons[-MAX_LESSONS:])
        return f"**Guidelines (learned from past mistakes):**\n{lines}\n\n"

    def _format_examples(self, seed: int | None = None) -> str:
        if not self.examples:
            return ""
        to_use = list(self.examples)
        if seed is not None:
            rng = random.Random(seed)
            rng.shuffle(to_use)

        guidelines_budget = len(self._format_guidelines())
        char_budget = MAX_CHARS - guidelines_budget

        parts = []
        total_chars = 0
        for ex in to_use:
            question = ex.get("raw_question", ex["input"])
            part = f"Q: {question}\nA: {ex['target']}"
            if total_chars + len(part) > char_budget:
                break
            parts.append(part)
            total_chars += len(part) + 2
        return "\n\n".join(parts)

    def predict(self, input_text: str) -> tuple[str, dict[str, Any]]:
        seed = _seed_for_input(input_text)
        guidelines = self._format_guidelines()
        examples = self._format_examples(seed=seed)

        prompt = PREDICT_PROMPT.format(
            guidelines_section=guidelines,
            examples_section=examples,
            input=input_text,
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {
            "full_response": response,
            "num_lessons": len(self.lessons),
            "num_examples": len(self.examples),
        }

    def _generate_lessons(self, error_batch: list[dict[str, Any]]) -> list[str]:
        error_lines = []
        for i, e in enumerate(error_batch, 1):
            error_lines.append(f"Error {i}:")
            error_lines.append(f"  Predicted: {e['prediction']}")
            error_lines.append(f"  Correct:   {e['ground_truth']}")
        errors_text = "\n".join(error_lines)

        prompt = LESSON_GENERATION_PROMPT.format(errors_section=errors_text)
        response = self.call_llm(prompt)

        rules = []
        for line in response.split("\n"):
            line = line.strip()
            if line.lower().startswith("rule:"):
                rule_text = line[5:].strip()
                if rule_text:
                    rules.append(rule_text)

        return rules if rules else []

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)

            if not r["was_correct"]:
                self.error_buffer.append(r)

        while len(self.error_buffer) >= LESSON_BATCH_SIZE:
            batch = self.error_buffer[:LESSON_BATCH_SIZE]
            self.error_buffer = self.error_buffer[LESSON_BATCH_SIZE:]
            new_lessons = self._generate_lessons(batch)
            self.lessons.extend(new_lessons)

    def get_state(self) -> str:
        return json.dumps(
            {
                "lessons": self.lessons,
                "examples": self.examples,
                "error_buffer": [
                    {
                        "input": e["input"],
                        "prediction": e["prediction"],
                        "ground_truth": e["ground_truth"],
                    }
                    for e in self.error_buffer
                ],
            },
            indent=2,
        )

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.lessons = data.get("lessons", [])
        self.examples = data.get("examples", [])
        self.error_buffer = data.get("error_buffer", [])
