"""Label-Stratified Memory — examples organized and presented by label.

Instead of randomly sampling from a flat pool, organizes examples by their
ground truth label. At prediction time, selects representatives from every
known label to ensure full taxonomy coverage. Examples are presented grouped
by label with explicit headers, making the classification structure visible.
"""

import hashlib
import json
import random
from collections import defaultdict
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

PREDICT_TEMPLATE = """Solve the classification problem below. The known categories and examples for each are listed.

{grouped_examples}

**Problem:**
{input}

**Instructions:**
- Review the categories and their example patterns above
- Determine which category best fits the problem
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

MAX_CHARS = 30000


def _seed_for_input(text: str) -> int:
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")


class LabelStratified(MemorySystem):
    """Few-shot memory that organizes examples by label for full taxonomy coverage."""

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples_by_label: dict[str, list[dict[str, str]]] = defaultdict(list)
        self._all_examples: list[dict[str, str]] = []

    def _format_grouped_examples(self, seed: int | None = None) -> str:
        if not self.examples_by_label:
            return ""

        labels = sorted(self.examples_by_label.keys())
        n_labels = len(labels)
        if n_labels == 0:
            return ""

        total_budget = MAX_CHARS
        per_label_budget = total_budget // n_labels

        if seed is not None:
            rng = random.Random(seed)
        else:
            rng = None

        parts = []
        total_chars = 0
        for label in labels:
            exs = list(self.examples_by_label[label])
            if rng and len(exs) > 1:
                rng.shuffle(exs)

            label_header = f"### Category: {label}"
            label_chars = len(label_header) + 1
            example_parts = []

            for ex in exs:
                question = ex.get("raw_question", ex["input"])
                part = f"Q: {question}\nA: {label}"
                if label_chars + len(part) > per_label_budget:
                    break
                if total_chars + label_chars + len(part) > total_budget:
                    break
                example_parts.append(part)
                label_chars += len(part) + 2

            if example_parts:
                section = label_header + "\n" + "\n\n".join(example_parts)
                parts.append(section)
                total_chars += len(section) + 2

        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        seed = _seed_for_input(input)
        grouped_examples = self._format_grouped_examples(seed=seed)
        prompt = PREDICT_TEMPLATE.format(
            grouped_examples=grouped_examples,
            input=input,
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {
            "full_response": response,
            "num_labels": len(self.examples_by_label),
            "num_examples": len(self._all_examples),
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples_by_label[r["ground_truth"]].append(ex)
            self._all_examples.append(ex)

    def get_state(self) -> str:
        return json.dumps(
            {
                "examples_by_label": dict(self.examples_by_label),
                "all_examples": self._all_examples,
            },
            indent=2,
        )

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples_by_label = defaultdict(
            list, data.get("examples_by_label", {})
        )
        self._all_examples = data.get("all_examples", [])
