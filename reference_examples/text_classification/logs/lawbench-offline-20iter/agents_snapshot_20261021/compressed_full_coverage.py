"""Compressed full coverage: include ALL training examples in compressed form, no selection needed."""

import hashlib
import json
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

PROMPT_TEMPLATE = """Classify the case below based on the reference cases provided.

{examples_section}

**Case to classify:**
{input}

**Instructions:**
- Match the case to the most appropriate label(s) from the reference cases above
- Your answer must use the exact label names shown in the references
- If multiple labels apply, separate them with semicolons
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

MAX_CHARS = 30000
TRUNCATE_LEN = 120


def _char_bigrams(text: str) -> set[tuple[str, str]]:
    return set(zip(text, text[1:]))


def _bigram_similarity(a_bigrams: set, b_bigrams: set) -> float:
    if not a_bigrams or not b_bigrams:
        return 0.0
    return len(a_bigrams & b_bigrams) / len(a_bigrams | b_bigrams)


class CompressedFullCoverage(MemorySystem):
    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self._bigram_cache: list[set] = []

    def _rebuild_cache(self):
        self._bigram_cache = []
        for ex in self.examples:
            text = ex.get("raw_question", ex["input"])
            self._bigram_cache.append(_char_bigrams(text))

    def _truncate(self, text: str) -> str:
        if len(text) <= TRUNCATE_LEN:
            return text
        return text[:TRUNCATE_LEN]

    def _format_all_examples(self, query_text: str) -> str:
        if not self.examples:
            return ""

        query_bigrams = _char_bigrams(query_text)
        scored = []
        for i, ex in enumerate(self.examples):
            sim = _bigram_similarity(query_bigrams, self._bigram_cache[i])
            scored.append((i, sim))

        scored.sort(key=lambda x: x[1])

        lines = []
        for idx, _sim in scored:
            ex = self.examples[idx]
            q = self._truncate(ex.get("raw_question", ex["input"]))
            lines.append(f"{q} -> {ex['target']}")

        return "\n".join(lines)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        examples_section = self._format_all_examples(input)
        prompt = PROMPT_TEMPLATE.format(
            examples_section=examples_section,
            input=input,
        )

        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")

        return answer, {
            "full_response": response,
            "num_examples": len(self.examples),
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
        self._rebuild_cache()

    def get_context_length(self) -> int:
        total = 200
        for ex in self.examples:
            q = self._truncate(ex.get("raw_question", ex["input"]))
            total += len(f"{q} -> {ex['target']}") + 1
        return total

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, indent=2)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._rebuild_cache()
