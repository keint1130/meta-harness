"""Label-informed retrieval: full label vocabulary + Jaccard similarity retrieval."""

import hashlib
import json
import re
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

PROMPT_TEMPLATE = """You are classifying criminal charges based on case facts.

**Known charge labels (you MUST choose from this list):**
{label_list}

{examples_section}

**Case to classify:**
{input}

**Instructions:**
- Identify ALL applicable charges from the label list above
- If multiple charges apply, separate them with ";" exactly as shown in the label list
- Your answer MUST exactly match one of the labels listed above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[exact label from the list]"}}"""

PROMPT_NO_LABELS = """Solve the problem below based on the examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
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


class LabelInformedRetriever(MemorySystem):
    """Combines full label vocabulary with similarity-based example retrieval."""

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self._token_cache: dict[int, set[str]] = {}

    def _get_tokens(self, idx: int, text: str) -> set[str]:
        if idx not in self._token_cache:
            self._token_cache[idx] = _tokenize(text)
        return self._token_cache[idx]

    def _build_label_list(self) -> str:
        labels = sorted(set(ex["target"] for ex in self.examples))
        if not labels:
            return ""
        return "\n".join(f"- {label}" for label in labels)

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
        seen_labels = set()
        for _, i in scored:
            ex = self.examples[i]
            raw_q = ex.get("raw_question", ex["input"])
            part = f"Q: {raw_q}\nA: {ex['target']}"
            if total_chars + len(part) + 2 > char_budget:
                continue
            parts.append(part)
            total_chars += len(part) + 2
            seen_labels.add(ex["target"])

        if not parts:
            return ""
        return "**Examples (most relevant first):**\n\n" + "\n\n".join(parts)

    def predict(self, input_text: str) -> tuple[str, dict[str, Any]]:
        label_list = self._build_label_list()

        if label_list:
            example_budget = MAX_CHARS - len(label_list) - 500
            examples_section = self._retrieve_examples(input_text, max(example_budget, 5000))
            prompt = PROMPT_TEMPLATE.format(
                label_list=label_list,
                examples_section=examples_section,
                input=input_text,
            )
        else:
            examples_section = self._retrieve_examples(input_text, MAX_CHARS)
            prompt = PROMPT_NO_LABELS.format(
                examples_section=examples_section,
                input=input_text,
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

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, indent=2)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._token_cache.clear()
