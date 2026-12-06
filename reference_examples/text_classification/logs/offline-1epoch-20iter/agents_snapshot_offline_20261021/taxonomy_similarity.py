"""Taxonomy Similarity — similarity retrieval with explicit label enumeration.

Adds a compact taxonomy section listing all known labels before the few-shot
examples. Uses pure similarity-based retrieval (no diversity pass) since the
label list already communicates the full label space. This frees the context
budget to show the most relevant examples instead of wasting it on one-per-label
coverage of distant categories.
"""

import json
import re
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

PROMPT_TEMPLATE = """Classify the input below into one of the known categories.

{taxonomy_section}{examples_section}

**Input to classify:**
{input}

**Instructions:**
- You MUST choose from the categories listed above
- Use the examples to understand what each category looks like
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

MAX_CHARS = 30000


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


class TaxonomySimilarity(MemorySystem):
    """Similarity retrieval with explicit label taxonomy in prompt."""

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self._token_cache: list[set[str]] = []
        self._labels: set[str] = set()

    def _format_taxonomy(self) -> str:
        if not self._labels:
            return ""
        sorted_labels = sorted(self._labels)
        label_lines = ", ".join(sorted_labels)
        return f"**Known categories ({len(sorted_labels)}):** {label_lines}\n\n"

    def _select_examples(self, query_tokens: set[str], budget: int) -> list[dict[str, str]]:
        if not self.examples:
            return []

        scored = []
        for i, ex in enumerate(self.examples):
            sim = _jaccard(query_tokens, self._token_cache[i])
            scored.append((sim, i))
        scored.sort(reverse=True)

        selected: list[dict[str, str]] = []
        total_chars = 0
        for sim, i in scored:
            ex = self.examples[i]
            raw_q = ex.get("raw_question", ex["input"])
            part_len = len(f"Q: {raw_q}\nA: {ex['target']}") + 2
            if total_chars + part_len > budget:
                continue
            selected.append(ex)
            total_chars += part_len

        return selected

    def predict(self, input_text: str) -> tuple[str, dict[str, Any]]:
        query_tokens = _tokenize(input_text)

        taxonomy_section = self._format_taxonomy()
        example_budget = MAX_CHARS - len(taxonomy_section)
        selected = self._select_examples(query_tokens, example_budget)

        parts = []
        for ex in selected:
            raw_q = ex.get("raw_question", ex["input"])
            parts.append(f"Q: {raw_q}\nA: {ex['target']}")
        examples_section = "\n\n".join(parts)

        prompt = PROMPT_TEMPLATE.format(
            taxonomy_section=taxonomy_section,
            examples_section=examples_section,
            input=input_text,
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {
            "full_response": response,
            "num_examples": len(self.examples),
            "num_selected": len(selected),
            "num_labels": len(self._labels),
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
            raw_q = ex.get("raw_question", ex["input"])
            self._token_cache.append(_tokenize(raw_q))
            self._labels.add(r["ground_truth"])

    def get_state(self) -> str:
        return json.dumps(
            {"examples": self.examples, "labels": sorted(self._labels)}, indent=2
        )

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._token_cache = [
            _tokenize(ex.get("raw_question", ex["input"])) for ex in self.examples
        ]
        self._labels = set(data.get("labels", []))
        if not self._labels:
            self._labels = set(ex["target"] for ex in self.examples)
