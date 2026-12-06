"""Decomposed charge classification: breaks compound labels into individual charges."""

import json
import re
from collections import defaultdict
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

PROMPT_TEMPLATE = """You are classifying criminal charges based on case facts.

**Individual charges you may select from:**
{charge_list}

**Known compound labels (exact combinations seen in training):**
{compound_list}

{examples_section}

**Case to classify:**
{input}

**Instructions:**
- Identify ALL individual charges that apply to this case
- If your combination of charges matches a known compound label above, use that exact format
- Separate multiple charges with ";"
- Order charges the same way as shown in the compound labels
- Respond in JSON format

{{"reasoning": "[analyze which individual charges apply]", "final_answer": "[charge1;charge2 or single charge]"}}"""

PROMPT_COLD = """Answer the following question.

{input}

**Answer in this exact JSON format:**
{{"reasoning": "[Your chain of thought / reasoning process]", "final_answer": "[Your concise final answer here]"}}"""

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


def _split_charges(label: str) -> list[str]:
    return [c.strip() for c in re.split(r"[;；]", label) if c.strip()]


class DecomposedCharge(MemorySystem):
    """Decomposes compound labels into individual charges for better retrieval and matching."""

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self._charge_to_examples: dict[str, list[int]] = defaultdict(list)
        self._all_labels: set[str] = set()
        self._individual_charges: set[str] = set()
        self._token_cache: dict[int, set[str]] = {}

    def _get_tokens(self, idx: int, text: str) -> set[str]:
        if idx not in self._token_cache:
            self._token_cache[idx] = _tokenize(text)
        return self._token_cache[idx]

    def _build_charge_list(self) -> str:
        if not self._individual_charges:
            return ""
        return "\n".join(f"- {c}" for c in sorted(self._individual_charges))

    def _build_compound_list(self) -> str:
        compounds = sorted(l for l in self._all_labels if ";" in l or "；" in l)
        if not compounds:
            return "(none seen yet)"
        return "\n".join(f"- {c}" for c in compounds)

    def _retrieve_examples(self, input_text: str, char_budget: int) -> str:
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
            charges = _split_charges(ex["target"])
            charge_str = " + ".join(charges) if len(charges) > 1 else charges[0]
            part = f"Q: {raw_q}\nCharges: {charge_str}\nFull label: {ex['target']}"
            if total_chars + len(part) + 2 > char_budget:
                continue
            parts.append(part)
            total_chars += len(part) + 2

        if not parts:
            return ""
        return "**Examples (most relevant first):**\n\n" + "\n\n".join(parts)

    def predict(self, input_text: str) -> tuple[str, dict[str, Any]]:
        if not self.examples:
            response = self.call_llm(PROMPT_COLD.format(input=input_text))
            answer = extract_json_field(response, "final_answer")
            return answer, {"full_response": response, "mode": "cold"}

        charge_list = self._build_charge_list()
        compound_list = self._build_compound_list()

        overhead = len(charge_list) + len(compound_list) + 800
        example_budget = max(MAX_CHARS - overhead, 5000)
        examples_section = self._retrieve_examples(input_text, example_budget)

        prompt = PROMPT_TEMPLATE.format(
            charge_list=charge_list,
            compound_list=compound_list,
            examples_section=examples_section,
            input=input_text,
        )

        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")

        return answer, {
            "full_response": response,
            "mode": "decomposed",
            "num_examples": len(self.examples),
            "num_charges": len(self._individual_charges),
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            idx = len(self.examples)
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)

            label = r["ground_truth"]
            self._all_labels.add(label)
            for charge in _split_charges(label):
                self._individual_charges.add(charge)
                self._charge_to_examples[charge].append(idx)

    def get_state(self) -> str:
        return json.dumps(
            {
                "examples": self.examples,
                "all_labels": sorted(self._all_labels),
                "individual_charges": sorted(self._individual_charges),
            },
            indent=2,
        )

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._all_labels = set(data.get("all_labels", []))
        self._individual_charges = set(data.get("individual_charges", []))
        self._charge_to_examples.clear()
        self._token_cache.clear()
        for i, ex in enumerate(self.examples):
            for charge in _split_charges(ex["target"]):
                self._charge_to_examples[charge].append(i)
