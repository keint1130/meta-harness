"""Two-Stage Classifier — hierarchical label narrowing then focused classification.

For tasks with many labels, uses two LLM calls:
  Stage 1: Present all known labels + query, ask LLM to narrow to top candidates.
  Stage 2: Show examples only for those candidate labels, ask for final answer.

Falls back to single-stage flat classification when label count is small.
"""

import hashlib
import json
import re
from collections import defaultdict
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

STAGE1_TEMPLATE = """You are classifying an input into one of the following categories:
{label_list}

Given this input, which {top_k} categories are most likely?

Input: {input}

Return ONLY a JSON object:
{{"top_labels": ["label1", "label2", ...]}}"""

STAGE2_TEMPLATE = """Classify the input below into one of these categories: {candidate_labels}

Here are examples for each category:

{examples_section}

**Input to classify:**
{input}

**Instructions:**
- Choose from ONLY the categories listed above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

FLAT_TEMPLATE = """Solve the problem below based on the examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

MAX_CHARS = 30000
LABEL_THRESHOLD = 10
TOP_K = 5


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


class TwoStageClassifier(MemorySystem):
    """Hierarchical classifier: narrow labels first, then classify with examples."""

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples_by_label: dict[str, list[dict[str, str]]] = defaultdict(list)
        self._all_examples: list[dict[str, str]] = []
        self._token_cache: dict[int, set[str]] = {}

    def _get_tokens(self, idx: int, text: str) -> set[str]:
        if idx not in self._token_cache:
            self._token_cache[idx] = _tokenize(text)
        return self._token_cache[idx]

    def _predict_flat(self, input_text: str) -> tuple[str, dict[str, Any]]:
        query_tokens = _tokenize(input_text)

        scored = []
        for i, ex in enumerate(self._all_examples):
            raw_q = ex.get("raw_question", ex["input"])
            sim = _jaccard(query_tokens, self._get_tokens(i, raw_q))
            scored.append((sim, i))
        scored.sort(reverse=True)

        parts = []
        total_chars = 0
        for sim, i in scored:
            ex = self._all_examples[i]
            raw_q = ex.get("raw_question", ex["input"])
            part = f"Q: {raw_q}\nA: {ex['target']}"
            if total_chars + len(part) + 2 > MAX_CHARS:
                continue
            parts.append(part)
            total_chars += len(part) + 2

        prompt = FLAT_TEMPLATE.format(
            examples_section="\n\n".join(parts),
            input=input_text,
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {
            "full_response": response,
            "mode": "flat",
            "num_selected": len(parts),
        }

    def _predict_two_stage(self, input_text: str) -> tuple[str, dict[str, Any]]:
        all_labels = sorted(self.examples_by_label.keys())

        top_k = min(TOP_K, len(all_labels))
        stage1_prompt = STAGE1_TEMPLATE.format(
            label_list="\n".join(f"- {l}" for l in all_labels),
            top_k=top_k,
            input=input_text,
        )
        stage1_response = self.call_llm(stage1_prompt)

        candidates = self._parse_top_labels(stage1_response, all_labels, top_k)

        parts = []
        total_chars = 0
        query_tokens = _tokenize(input_text)

        scored_examples = []
        for label in candidates:
            for ex in self.examples_by_label[label]:
                raw_q = ex.get("raw_question", ex["input"])
                sim = _jaccard(query_tokens, _tokenize(raw_q))
                scored_examples.append((sim, ex, label))
        # Sort only by similarity.  Comparing the full tuples would fall
        # through to the example dict when scores tie, and dicts are not
        # orderable in Python 3.
        scored_examples.sort(key=lambda item: item[0], reverse=True)

        for sim, ex, label in scored_examples:
            raw_q = ex.get("raw_question", ex["input"])
            part = f"Q: {raw_q}\nA: {label}"
            if total_chars + len(part) + 2 > MAX_CHARS:
                continue
            parts.append(part)
            total_chars += len(part) + 2

        stage2_prompt = STAGE2_TEMPLATE.format(
            candidate_labels=", ".join(candidates),
            examples_section="\n\n".join(parts) if parts else "(no examples available)",
            input=input_text,
        )
        stage2_response = self.call_llm(stage2_prompt)
        answer = extract_json_field(stage2_response, "final_answer")

        return answer, {
            "full_response": stage2_response,
            "mode": "two_stage",
            "stage1_candidates": candidates,
            "num_stage2_examples": len(parts),
        }

    def _parse_top_labels(
        self, response: str, all_labels: list[str], top_k: int
    ) -> list[str]:
        top_labels_str = extract_json_field(response, "top_labels")
        candidates = []
        if top_labels_str:
            try:
                parsed = json.loads(top_labels_str)
                if isinstance(parsed, list):
                    candidates = [str(l) for l in parsed]
            except (json.JSONDecodeError, TypeError):
                pass

        if not candidates:
            try:
                data = json.loads(response)
                if isinstance(data, dict) and "top_labels" in data:
                    candidates = [str(l) for l in data["top_labels"]]
            except (json.JSONDecodeError, TypeError):
                pass

        valid = [l for l in candidates if l in self.examples_by_label]
        if not valid:
            valid = all_labels[:top_k]
        return valid[:top_k]

    def predict(self, input_text: str) -> tuple[str, dict[str, Any]]:
        n_labels = len(self.examples_by_label)
        if n_labels <= LABEL_THRESHOLD:
            return self._predict_flat(input_text)
        return self._predict_two_stage(input_text)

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
        self._token_cache.clear()
