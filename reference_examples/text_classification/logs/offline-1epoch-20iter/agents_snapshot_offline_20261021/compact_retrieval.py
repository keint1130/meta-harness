"""Compact Retrieval — truncate examples to maximize label coverage.

Uses full example text for similarity computation but truncates examples
in the prompt to fit dramatically more examples within the context budget.
For high-cardinality tasks (many labels, few examples each), this increases
label coverage from ~40% to ~60%+, giving the model more categories to
match against.

Similarity computation uses full text (preserving retrieval quality).
Prompt injection uses truncated text (maximizing coverage).
"""

import json
import re
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

MAX_CHARS = 30000
MAX_EXAMPLE_CHARS = 200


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


def _truncate(text: str, max_len: int) -> str:
    if len(text) <= max_len:
        return text
    cut = text[:max_len]
    for sep in ("\n", "。", ".", "，", ",", " "):
        last = cut.rfind(sep)
        if last > max_len * 0.6:
            return cut[:last + 1].rstrip()
    return cut


class CompactRetrieval(MemorySystem):
    """Few-shot memory with truncated examples for maximum label coverage."""

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self._token_cache: list[set[str]] = []

    def _select_examples(self, query_tokens: set[str]) -> list[dict[str, str]]:
        if not self.examples:
            return []

        scored = []
        for i, ex in enumerate(self.examples):
            sim = _jaccard(query_tokens, self._token_cache[i])
            scored.append((sim, i))
        scored.sort(reverse=True)

        selected_indices: set[int] = set()
        total_chars = 0
        all_labels = set(ex["target"] for ex in self.examples)
        uncovered = set(all_labels)

        for sim, i in scored:
            label = self.examples[i]["target"]
            if label not in uncovered:
                continue
            raw_q = self.examples[i].get("raw_question", self.examples[i]["input"])
            display_q = _truncate(raw_q, MAX_EXAMPLE_CHARS)
            part_len = len(f"Q: {display_q}\nA: {label}") + 2
            if total_chars + part_len > MAX_CHARS:
                continue
            selected_indices.add(i)
            total_chars += part_len
            uncovered.discard(label)

        for sim, i in scored:
            if i in selected_indices:
                continue
            ex = self.examples[i]
            raw_q = ex.get("raw_question", ex["input"])
            display_q = _truncate(raw_q, MAX_EXAMPLE_CHARS)
            part_len = len(f"Q: {display_q}\nA: {ex['target']}") + 2
            if total_chars + part_len > MAX_CHARS:
                continue
            selected_indices.add(i)
            total_chars += part_len

        result = []
        for sim, i in scored:
            if i in selected_indices:
                result.append(self.examples[i])
        return result

    def predict(self, input_text: str) -> tuple[str, dict[str, Any]]:
        query_tokens = _tokenize(input_text)
        selected = self._select_examples(query_tokens)

        parts = []
        for ex in selected:
            raw_q = ex.get("raw_question", ex["input"])
            display_q = _truncate(raw_q, MAX_EXAMPLE_CHARS)
            parts.append(f"Q: {display_q}\nA: {ex['target']}")
        examples_section = "\n\n".join(parts)

        prompt = PROMPT_TEMPLATE.format(
            examples_section=examples_section,
            input=input_text,
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {
            "full_response": response,
            "num_examples": len(self.examples),
            "num_selected": len(selected),
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
            raw_q = ex.get("raw_question", ex["input"])
            self._token_cache.append(_tokenize(raw_q))

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, indent=2)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._token_cache = [
            _tokenize(ex.get("raw_question", ex["input"])) for ex in self.examples
        ]
