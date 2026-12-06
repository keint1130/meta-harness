"""Two-pass adaptive classification: narrow candidates, then classify with focused examples."""

import json
import re
from collections import defaultdict
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

PASS1_TEMPLATE = """Given the following problem, identify the {n_candidates} most likely labels from the list below.

Known labels:
{label_list}

**Problem:**
{input}

**Instructions:**
- Select the {n_candidates} labels most likely to be the correct answer
- Consider all aspects of the problem carefully
- Respond in JSON format

{{"reasoning": "[brief reasoning]", "candidates": ["label1", "label2", ...]}}"""

PASS2_TEMPLATE = """Classify the problem below. Here are reference examples for the most relevant labels:

{focused_examples}

**Problem:**
{input}

**Instructions:**
- Choose from the labels shown in the examples above
- If multiple labels apply, separate them with semicolons
- Use the exact label names from the examples
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

FALLBACK_TEMPLATE = """Solve the problem below based on the examples provided.

Known labels:
{label_list}

{examples_section}

**Problem:**
{input}

**Instructions:**
- Use the examples above as reference for how to answer
- Your answer must use the exact label names shown
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

N_CANDIDATES = 7
MAX_EXAMPLES_PER_LABEL = 3
MAX_CHARS = 30000


class TwoPassClassify(MemorySystem):
    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self._label_to_examples: dict[str, list[dict]] = defaultdict(list)
        self._all_labels: set[str] = set()

    def _rebuild_index(self):
        self._label_to_examples = defaultdict(list)
        self._all_labels = set()
        seen_per_label: dict[str, set] = defaultdict(set)
        for ex in self.examples:
            labels = self._parse_labels(ex["target"])
            self._all_labels.update(labels)
            for label in labels:
                q = ex.get("raw_question", ex["input"])
                ex_hash = hash(q)
                if ex_hash not in seen_per_label[label]:
                    seen_per_label[label].add(ex_hash)
                    self._label_to_examples[label].append(ex)

    @staticmethod
    def _parse_labels(target: str) -> set[str]:
        target = target.replace("；", ";")
        return {c.strip() for c in target.split(";") if c.strip()}

    def _extract_candidates(self, response: str) -> list[str]:
        try:
            data = json.loads(response)
            if isinstance(data, dict) and "candidates" in data:
                return [str(c) for c in data["candidates"]]
        except json.JSONDecodeError:
            pass

        for match in re.finditer(r"```(?:json)?\s*([\s\S]*?)\s*```", response):
            try:
                data = json.loads(match.group(1))
                if isinstance(data, dict) and "candidates" in data:
                    return [str(c) for c in data["candidates"]]
            except json.JSONDecodeError:
                pass

        match = re.search(r'"candidates"\s*:\s*\[(.*?)\]', response, re.DOTALL)
        if match:
            items = re.findall(r'"([^"]+)"', match.group(1))
            if items:
                return items

        return []

    def _build_focused_examples(self, candidate_labels: list[str]) -> str:
        parts = []
        total_chars = 0
        budget = MAX_CHARS - 1000

        for label in candidate_labels:
            exs = self._label_to_examples.get(label, [])
            if not exs:
                parts.append(f"[{label}]\n(no examples available)\n")
                total_chars += len(parts[-1])
                continue

            for ex in exs[:MAX_EXAMPLES_PER_LABEL]:
                q = ex.get("raw_question", ex["input"])
                entry = f"[{label}]\nQ: {q}\nA: {ex['target']}\n"
                if total_chars + len(entry) > budget:
                    break
                parts.append(entry)
                total_chars += len(entry)

        return "\n".join(parts)

    def _fallback_predict(self, input_text: str) -> tuple[str, dict]:
        label_list = ", ".join(sorted(self._all_labels))
        parts = []
        total = 0
        for ex in self.examples:
            q = ex.get("raw_question", ex["input"])
            entry = f"Q: {q}\nA: {ex['target']}"
            if total + len(entry) > MAX_CHARS - 2000:
                break
            parts.append(entry)
            total += len(entry) + 2

        prompt = FALLBACK_TEMPLATE.format(
            label_list=label_list,
            examples_section="\n\n".join(parts),
            input=input_text,
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {"full_response": response, "pass": "fallback"}

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        if not self._all_labels:
            response = self.call_llm(
                f"Answer this question:\n{input}\n\n"
                '{"reasoning": "[reasoning]", "final_answer": "[answer]"}'
            )
            return extract_json_field(response, "final_answer"), {"full_response": response, "pass": "cold_start"}

        if not self._label_to_examples:
            return self._fallback_predict(input)

        # Pass 1: Identify candidate labels
        label_list = ", ".join(sorted(self._all_labels))
        pass1_prompt = PASS1_TEMPLATE.format(
            n_candidates=N_CANDIDATES,
            label_list=label_list,
            input=input,
        )
        pass1_response = self.call_llm(pass1_prompt)
        candidates = self._extract_candidates(pass1_response)

        if not candidates:
            return self._fallback_predict(input)

        valid_candidates = [c for c in candidates if c in self._all_labels]
        if not valid_candidates:
            valid_candidates = candidates[:N_CANDIDATES]

        # Pass 2: Classify with focused examples
        focused_examples = self._build_focused_examples(valid_candidates)
        pass2_prompt = PASS2_TEMPLATE.format(
            focused_examples=focused_examples,
            input=input,
        )
        pass2_response = self.call_llm(pass2_prompt)
        answer = extract_json_field(pass2_response, "final_answer")

        return answer, {
            "full_response": pass2_response,
            "pass1_candidates": valid_candidates,
            "pass": "two_pass",
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
        self._rebuild_index()

    def get_context_length(self) -> int:
        if not self._all_labels:
            return 0
        label_list = ", ".join(sorted(self._all_labels))
        return len(label_list) + 500

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, indent=2)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._rebuild_index()
