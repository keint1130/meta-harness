"""Summary rules memory: LLM-generated classification rules from training examples.

After accumulating examples, uses the LLM to distill abstract classification rules.
At prediction time, uses rules + similarity-retrieved examples together.
Inspired by Reflexion/OPRO — learn compressed knowledge from raw data.
"""

import json
import re
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

RULE_GEN_TEMPLATE = """You are analyzing criminal case classification examples to extract useful rules.

Here are training examples grouped by charge label:

{grouped_examples}

Based on these examples, generate concise classification RULES that would help correctly classify future cases. Focus on:
1. Key distinguishing features of each charge type
2. How to tell apart similar-sounding charges
3. Common patterns that indicate specific charges

Write rules as a numbered list. Each rule should be 1-2 sentences. Generate at most {max_rules} rules.

{{"rules": ["rule 1 text", "rule 2 text", ...]}}"""

PREDICT_TEMPLATE = """You are classifying criminal charges based on case facts.

**Known charge labels (choose from this list):**
{label_list}

**Classification rules learned from training:**
{rules_section}

{examples_section}

**Case to classify:**
{input}

**Instructions:**
- Apply the classification rules above to analyze the case
- Your answer MUST exactly match one of the labels listed
- If multiple charges apply, separate with ";" exactly as in the label list
- Respond in JSON format

{{"reasoning": "[apply rules and examples to reason]", "final_answer": "[exact label]"}}"""

PREDICT_COLD = """Answer the following question.

{input}

**Answer in this exact JSON format:**
{{"reasoning": "[Your chain of thought / reasoning process]", "final_answer": "[Your concise final answer here]"}}"""

MAX_CHARS = 30000
RULE_GEN_THRESHOLD = 50
RULE_GEN_INTERVAL = 100
MAX_RULES_PER_GEN = 30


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


class SummaryRulesMemory(MemorySystem):
    """Distills training examples into abstract rules via LLM, then uses rules + examples."""

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self.rules: list[str] = []
        self._last_rule_gen_count = 0
        self._token_cache: dict[int, set[str]] = {}

    def _get_tokens(self, idx: int, text: str) -> set[str]:
        if idx not in self._token_cache:
            self._token_cache[idx] = _tokenize(text)
        return self._token_cache[idx]

    def _should_generate_rules(self) -> bool:
        n = len(self.examples)
        if n < RULE_GEN_THRESHOLD:
            return False
        if n - self._last_rule_gen_count >= RULE_GEN_INTERVAL:
            return True
        if self._last_rule_gen_count == 0 and n >= RULE_GEN_THRESHOLD:
            return True
        return False

    def _generate_rules(self) -> None:
        from collections import defaultdict

        by_label = defaultdict(list)
        for ex in self.examples:
            by_label[ex["target"]].append(ex)

        groups = []
        total_chars = 0
        for label in sorted(by_label.keys()):
            exs = by_label[label]
            sample = exs[:3]
            group_parts = [f"**{label}** ({len(exs)} examples):"]
            for ex in sample:
                raw_q = ex.get("raw_question", ex["input"])
                snippet = raw_q[:200] + ("..." if len(raw_q) > 200 else "")
                group_parts.append(f"  - {snippet}")
            group_text = "\n".join(group_parts)
            if total_chars + len(group_text) > 15000:
                break
            groups.append(group_text)
            total_chars += len(group_text) + 2

        prompt = RULE_GEN_TEMPLATE.format(
            grouped_examples="\n\n".join(groups),
            max_rules=MAX_RULES_PER_GEN,
        )
        response = self.call_llm(prompt)

        rules_str = extract_json_field(response, "rules")
        if rules_str:
            try:
                parsed = json.loads(rules_str)
                if isinstance(parsed, list):
                    self.rules = [str(r) for r in parsed[:MAX_RULES_PER_GEN]]
                    self._last_rule_gen_count = len(self.examples)
                    return
            except (json.JSONDecodeError, TypeError):
                pass

        try:
            data = json.loads(response)
            if isinstance(data, dict) and "rules" in data:
                self.rules = [str(r) for r in data["rules"][:MAX_RULES_PER_GEN]]
                self._last_rule_gen_count = len(self.examples)
        except (json.JSONDecodeError, TypeError):
            pass

    def _build_label_list(self) -> str:
        labels = sorted(set(ex["target"] for ex in self.examples))
        return "\n".join(f"- {label}" for label in labels)

    def _build_rules_section(self) -> str:
        if not self.rules:
            return "(no rules generated yet)"
        return "\n".join(f"{i+1}. {rule}" for i, rule in enumerate(self.rules))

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
            part = f"Q: {raw_q}\nA: {ex['target']}"
            if total_chars + len(part) + 2 > char_budget:
                continue
            parts.append(part)
            total_chars += len(part) + 2

        if not parts:
            return ""
        return "**Examples (most relevant first):**\n\n" + "\n\n".join(parts)

    def predict(self, input_text: str) -> tuple[str, dict[str, Any]]:
        if not self.examples:
            response = self.call_llm(PREDICT_COLD.format(input=input_text))
            answer = extract_json_field(response, "final_answer")
            return answer, {"full_response": response, "mode": "cold"}

        label_list = self._build_label_list()
        rules_section = self._build_rules_section()

        overhead = len(label_list) + len(rules_section) + 800
        example_budget = max(MAX_CHARS - overhead, 3000)
        examples_section = self._retrieve_examples(input_text, example_budget)

        prompt = PREDICT_TEMPLATE.format(
            label_list=label_list,
            rules_section=rules_section,
            examples_section=examples_section,
            input=input_text,
        )

        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")

        return answer, {
            "full_response": response,
            "mode": "rules",
            "num_examples": len(self.examples),
            "num_rules": len(self.rules),
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)

        if self._should_generate_rules():
            self._generate_rules()

    def get_state(self) -> str:
        return json.dumps(
            {
                "examples": self.examples,
                "rules": self.rules,
                "last_rule_gen_count": self._last_rule_gen_count,
            },
            indent=2,
        )

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self.rules = data.get("rules", [])
        self._last_rule_gen_count = data.get("last_rule_gen_count", 0)
        self._token_cache.clear()
