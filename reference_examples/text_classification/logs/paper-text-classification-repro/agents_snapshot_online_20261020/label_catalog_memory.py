"""Label Catalog Memory — label-aware prompting with diversity selection.

Changes prompt architecture by adding a reference catalog of all known
answer labels, and selects examples to maximize label coverage before
filling with additional examples. This addresses exact-match failures
where the model knows the right category but uses an incorrect name.
"""

import hashlib
import json
import random
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

PROMPT_TEMPLATE = """{catalog_section}Solve the problem below based on the examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- If a list of known categories is provided above, your answer MUST be one of those exact categories
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

MAX_CHARS = 30000
MAX_CATALOG_CHARS = 5000


def _seed_for_input(text: str) -> int:
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")


class LabelCatalogMemory(MemorySystem):
    """Memory with label catalog and diversity-first example selection."""

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self.label_to_indices: dict[str, list[int]] = {}
        self.labels: set[str] = set()

    def _format_catalog(self) -> str:
        if len(self.labels) < 2:
            return ""
        sorted_labels = sorted(self.labels)
        lines = "\n".join(f"- {label}" for label in sorted_labels)
        catalog = f"**Known answer categories (use exact names from this list):**\n{lines}\n\n"
        if len(catalog) > MAX_CATALOG_CHARS:
            return ""
        return catalog

    def _diversity_select(self, seed: int, char_budget: int) -> str:
        """Select examples: one per label first, then fill remaining budget."""
        if not self.examples:
            return ""

        rng = random.Random(seed)
        label_list = list(self.label_to_indices.keys())
        rng.shuffle(label_list)

        selected_parts: list[str] = []
        total_chars = 0
        used_indices: set[int] = set()

        # Phase 1: one example per label for coverage
        for label in label_list:
            candidates = self.label_to_indices[label]
            if not candidates:
                continue
            idx = rng.choice(candidates)
            ex = self.examples[idx]
            question = ex.get("raw_question", ex["input"])
            part = f"Q: {question}\nA: {ex['target']}"
            if total_chars + len(part) > char_budget:
                continue
            selected_parts.append(part)
            total_chars += len(part) + 2
            used_indices.add(idx)

        # Phase 2: fill with remaining examples (shuffled)
        remaining = [i for i in range(len(self.examples)) if i not in used_indices]
        rng.shuffle(remaining)
        for idx in remaining:
            ex = self.examples[idx]
            question = ex.get("raw_question", ex["input"])
            part = f"Q: {question}\nA: {ex['target']}"
            if total_chars + len(part) > char_budget:
                break
            selected_parts.append(part)
            total_chars += len(part) + 2

        return "\n\n".join(selected_parts)

    def predict(self, input_text: str) -> tuple[str, dict[str, Any]]:
        seed = _seed_for_input(input_text)
        catalog = self._format_catalog()
        char_budget = MAX_CHARS - len(catalog)
        examples_section = self._diversity_select(seed, char_budget)

        prompt = PROMPT_TEMPLATE.format(
            catalog_section=catalog,
            examples_section=examples_section,
            input=input_text,
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {
            "full_response": response,
            "num_examples": len(self.examples),
            "num_labels": len(self.labels),
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            idx = len(self.examples)
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)

            label = r["ground_truth"]
            self.labels.add(label)
            if label not in self.label_to_indices:
                self.label_to_indices[label] = []
            self.label_to_indices[label].append(idx)

    def get_state(self) -> str:
        return json.dumps({
            "examples": self.examples,
            "labels": sorted(self.labels),
            "label_to_indices": self.label_to_indices,
        }, indent=2)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self.labels = set(data.get("labels", []))
        self.label_to_indices = data.get("label_to_indices", {})
        if not self.label_to_indices and self.examples:
            self.label_to_indices = {}
            self.labels = set()
            for i, ex in enumerate(self.examples):
                label = ex["target"]
                self.labels.add(label)
                if label not in self.label_to_indices:
                    self.label_to_indices[label] = []
                self.label_to_indices[label].append(i)
