"""MMR (Maximal Marginal Relevance) retrieval for diverse example selection."""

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
MMR_LAMBDA = 0.5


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


class MmrDiversityRetriever(MemorySystem):
    """Uses MMR to select examples that balance relevance and label diversity."""

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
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

    def _mmr_retrieve(self, input_text: str, char_budget: int) -> str:
        if not self.examples:
            return ""

        query_tokens = _tokenize(input_text)
        n = len(self.examples)

        sim_to_query = []
        for i in range(n):
            raw_q = self.examples[i].get("raw_question", self.examples[i]["input"])
            sim_to_query.append(_jaccard(query_tokens, self._get_tokens(i, raw_q)))

        selected: list[int] = []
        remaining = set(range(n))
        parts: list[str] = []
        total_chars = 0

        while remaining:
            best_score = -2.0
            best_idx = -1

            for i in remaining:
                rel = sim_to_query[i]
                max_red = 0.0
                for j in selected:
                    raw_i = self.examples[i].get("raw_question", self.examples[i]["input"])
                    raw_j = self.examples[j].get("raw_question", self.examples[j]["input"])
                    red = _jaccard(self._get_tokens(i, raw_i), self._get_tokens(j, raw_j))
                    if red > max_red:
                        max_red = red

                score = MMR_LAMBDA * rel - (1 - MMR_LAMBDA) * max_red
                if score > best_score:
                    best_score = score
                    best_idx = i

            if best_idx < 0:
                break

            ex = self.examples[best_idx]
            raw_q = ex.get("raw_question", ex["input"])
            charges = _split_charges(ex["target"])
            charge_str = " + ".join(charges) if len(charges) > 1 else charges[0]
            part = f"Q: {raw_q}\nCharges: {charge_str}\nFull label: {ex['target']}"

            if total_chars + len(part) + 2 > char_budget:
                remaining.discard(best_idx)
                continue

            parts.append(part)
            total_chars += len(part) + 2
            selected.append(best_idx)
            remaining.discard(best_idx)

        if not parts:
            return ""
        return "**Examples (diverse selection, most relevant first):**\n\n" + "\n\n".join(parts)

    def predict(self, input_text: str) -> tuple[str, dict[str, Any]]:
        if not self.examples:
            response = self.call_llm(PROMPT_COLD.format(input=input_text))
            answer = extract_json_field(response, "final_answer")
            return answer, {"full_response": response, "mode": "cold"}

        charge_list = self._build_charge_list()
        compound_list = self._build_compound_list()

        overhead = len(charge_list) + len(compound_list) + 800
        example_budget = max(MAX_CHARS - overhead, 5000)
        examples_section = self._mmr_retrieve(input_text, example_budget)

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
            "mode": "mmr",
            "num_examples": len(self.examples),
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
        self._token_cache.clear()
