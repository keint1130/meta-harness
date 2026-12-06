"""Label-organized prompt: group examples by charge type as a structured catalog."""

import hashlib
import json
import random
from collections import defaultdict
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

PROMPT_TEMPLATE = """Below is a reference catalog of labels with example cases for each.
Use this catalog to classify the problem at the end.

{catalog_section}

**Problem to classify:**
{input}

**Instructions:**
- Match the problem to the most appropriate label(s) from the catalog above
- If multiple labels apply, separate them with semicolons
- Use the exact label names from the catalog
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

MAX_CHARS = 30000
MAX_QUESTION_LEN = 250


def _seed_for_input(input_text: str) -> int:
    return int.from_bytes(hashlib.sha256(input_text.encode()).digest()[:8], "big")


def _parse_labels(target: str) -> list[str]:
    target = target.replace("；", ";")
    return [c.strip() for c in target.split(";") if c.strip()]


class LabelOrganized(MemorySystem):
    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self._label_to_examples: dict[str, list[dict]] = defaultdict(list)

    def _rebuild_index(self):
        self._label_to_examples = defaultdict(list)
        seen_per_label: dict[str, set] = defaultdict(set)
        for ex in self.examples:
            labels = _parse_labels(ex["target"])
            for label in labels:
                q = ex.get("raw_question", ex["input"])
                ex_hash = hash(q)
                if ex_hash not in seen_per_label[label]:
                    seen_per_label[label].add(ex_hash)
                    self._label_to_examples[label].append(ex)

    def _build_catalog(self, seed: int) -> str:
        if not self._label_to_examples:
            return ""

        rng = random.Random(seed)
        labels = sorted(self._label_to_examples.keys())
        rng.shuffle(labels)

        sections = []
        total_chars = 0
        budget = MAX_CHARS - 500  # Reserve for prompt template

        # Phase 1: One compact example per label
        for label in labels:
            exs = list(self._label_to_examples[label])
            rng.shuffle(exs)
            ex = exs[0]
            q = ex.get("raw_question", ex["input"])
            if len(q) > MAX_QUESTION_LEN:
                q = q[:MAX_QUESTION_LEN] + "..."

            entry = f"[{label}]\n{q}\n"
            if total_chars + len(entry) > budget:
                continue
            sections.append(entry)
            total_chars += len(entry)

        # Phase 2: Add second examples for labels that have room
        if total_chars < budget * 0.7:
            extra_labels = list(labels)
            rng.shuffle(extra_labels)
            for label in extra_labels:
                exs = list(self._label_to_examples[label])
                if len(exs) < 2:
                    continue
                rng.shuffle(exs)
                ex = exs[1]
                q = ex.get("raw_question", ex["input"])
                if len(q) > MAX_QUESTION_LEN:
                    q = q[:MAX_QUESTION_LEN] + "..."

                entry = f"[{label}] (2)\n{q}\n"
                if total_chars + len(entry) > budget:
                    break
                sections.append(entry)
                total_chars += len(entry)

        return "\n".join(sections)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        seed = _seed_for_input(input)
        catalog = self._build_catalog(seed)
        prompt = PROMPT_TEMPLATE.format(
            catalog_section=catalog,
            input=input,
        )

        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")

        return answer, {
            "full_response": response,
            "num_labels": len(self._label_to_examples),
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
        self._rebuild_index()

    def get_context_length(self) -> int:
        return len(self._build_catalog(42))

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, indent=2)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._rebuild_index()
