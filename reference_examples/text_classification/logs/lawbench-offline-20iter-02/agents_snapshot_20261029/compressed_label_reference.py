"""Compressed label reference: all labels visible via snippets + detailed similar examples."""

import json
import re
from collections import defaultdict
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

PROMPT_TEMPLATE = """You are classifying criminal charges based on case facts.

**Quick reference — every known label with a case snippet:**
{reference_section}

**Detailed examples (most relevant to the current case):**
{detail_section}

**Case to classify:**
{input}

**Instructions:**
- Your answer MUST exactly match one of the labels from the quick reference above
- If multiple charges apply, separate with ";" exactly as shown
- Use the detailed examples for reasoning, the reference for label accuracy
- Respond in JSON format

{{"reasoning": "[analyze which charges apply using the examples]", "final_answer": "[exact label from reference]"}}"""

PROMPT_COLD = """Answer the following question.

{input}

**Answer in this exact JSON format:**
{{"reasoning": "[Your chain of thought / reasoning process]", "final_answer": "[Your concise final answer here]"}}"""

MAX_CHARS = 30000
SNIPPET_LEN = 100
DETAIL_BUDGET_RATIO = 0.35


def _tokenize(text: str) -> set[str]:
    tokens = set(re.findall(r"[a-zA-Z0-9]+", text.lower()))
    chinese = re.findall(r"[一-鿿]", text)
    tokens.update(chinese)
    for i in range(len(chinese) - 1):
        tokens.add(chinese[i] + chinese[i + 1])
    return tokens


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


class CompressedLabelReference(MemorySystem):
    """Two-section prompt: compressed reference for ALL labels + detailed similar examples."""

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self._label_to_indices: dict[str, list[int]] = defaultdict(list)
        self._token_cache: dict[int, set[str]] = {}

    def _get_tokens(self, idx: int, text: str) -> set[str]:
        if idx not in self._token_cache:
            self._token_cache[idx] = _tokenize(text)
        return self._token_cache[idx]

    def _build_reference_section(self, char_budget: int) -> str:
        if not self._label_to_indices:
            return ""

        parts = []
        total_chars = 0
        for label in sorted(self._label_to_indices.keys()):
            idx = self._label_to_indices[label][0]
            raw_q = self.examples[idx].get("raw_question", self.examples[idx]["input"])
            snippet = raw_q[:SNIPPET_LEN]
            if len(raw_q) > SNIPPET_LEN:
                snippet += "..."
            part = f"- [{snippet}] -> {label}"
            if total_chars + len(part) + 1 > char_budget:
                break
            parts.append(part)
            total_chars += len(part) + 1

        return "\n".join(parts)

    def _build_detail_section(self, input_text: str, char_budget: int) -> str:
        if not self.examples:
            return ""

        query_tokens = _tokenize(input_text)
        scored = []
        for i, ex in enumerate(self.examples):
            raw_q = ex.get("raw_question", ex["input"])
            sim = _jaccard(query_tokens, self._get_tokens(i, raw_q))
            scored.append((sim, i))
        scored.sort(reverse=True)

        parts = []
        total_chars = 0
        for _, i in scored:
            ex = self.examples[i]
            raw_q = ex.get("raw_question", ex["input"])
            part = f"Q: {raw_q}\nA: {ex['target']}"
            if total_chars + len(part) + 2 > char_budget:
                continue
            parts.append(part)
            total_chars += len(part) + 2

        if not parts:
            return "(no detailed examples fit)"
        return "\n\n".join(parts)

    def predict(self, input_text: str) -> tuple[str, dict[str, Any]]:
        if not self.examples:
            response = self.call_llm(PROMPT_COLD.format(input=input_text))
            answer = extract_json_field(response, "final_answer")
            return answer, {"full_response": response, "mode": "cold"}

        prompt_overhead = 600
        available = MAX_CHARS - prompt_overhead
        detail_budget = int(available * DETAIL_BUDGET_RATIO)
        ref_budget = available - detail_budget

        reference_section = self._build_reference_section(ref_budget)
        detail_section = self._build_detail_section(input_text, detail_budget)

        prompt = PROMPT_TEMPLATE.format(
            reference_section=reference_section,
            detail_section=detail_section,
            input=input_text,
        )

        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")

        return answer, {
            "full_response": response,
            "mode": "compressed_ref",
            "num_examples": len(self.examples),
            "num_labels": len(self._label_to_indices),
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            idx = len(self.examples)
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
            self._label_to_indices[r["ground_truth"]].append(idx)

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, indent=2)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._label_to_indices.clear()
        self._token_cache.clear()
        for i, ex in enumerate(self.examples):
            self._label_to_indices[ex["target"]].append(i)
