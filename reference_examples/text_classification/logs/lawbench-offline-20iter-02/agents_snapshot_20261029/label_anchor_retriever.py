"""Label-anchored retrieval: match input to label names, then retrieve label-specific examples."""

import json
import re
from collections import defaultdict
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

PROMPT_TEMPLATE = """You are classifying criminal charges based on case facts.

**Top candidate charges (ranked by relevance to this case):**
{candidate_section}

**Known compound labels (exact combinations seen in training):**
{compound_list}

**Case to classify:**
{input}

**Instructions:**
- The candidate charges above are ranked by keyword relevance — the correct answer is likely among them
- But you may also choose a charge NOT listed if the facts clearly warrant it
- Identify ALL individual charges that apply
- If multiple charges apply, separate with ";" in the order shown in compound labels
- Respond in JSON format

{{"reasoning": "[analyze which charges apply, considering the candidates and examples]", "final_answer": "[charge1;charge2 or single charge]"}}"""

PROMPT_COLD = """Answer the following question.

{input}

**Answer in this exact JSON format:**
{{"reasoning": "[Your chain of thought / reasoning process]", "final_answer": "[Your concise final answer here]"}}"""

MAX_CHARS = 30000
TOP_K_LABELS = 15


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


class LabelAnchorRetriever(MemorySystem):
    """Retrieves by matching input against label names, then fetching label-specific examples."""

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self._all_labels: set[str] = set()
        self._individual_charges: set[str] = set()
        self._label_to_indices: dict[str, list[int]] = defaultdict(list)
        self._label_tokens: dict[str, set[str]] = {}
        self._charge_tokens: dict[str, set[str]] = {}

    def _build_compound_list(self) -> str:
        compounds = sorted(l for l in self._all_labels if ";" in l or "；" in l)
        if not compounds:
            return "(none seen yet)"
        return "\n".join(f"- {c}" for c in compounds)

    def _score_labels(self, input_text: str) -> list[tuple[float, str]]:
        query_tokens = _tokenize(input_text)
        scores = []
        for label in self._all_labels:
            label_toks = self._label_tokens.get(label)
            if label_toks is None:
                label_toks = _tokenize(label)
                self._label_tokens[label] = label_toks
            sim = _jaccard(query_tokens, label_toks)
            scores.append((sim, label))

        for charge in self._individual_charges:
            charge_toks = self._charge_tokens.get(charge)
            if charge_toks is None:
                charge_toks = _tokenize(charge)
                self._charge_tokens[charge] = charge_toks

        compound_boost: dict[str, float] = {}
        for label in self._all_labels:
            if ";" not in label and "；" not in label:
                continue
            charges = _split_charges(label)
            charge_scores = []
            for ch in charges:
                ch_toks = self._charge_tokens.get(ch, _tokenize(ch))
                charge_scores.append(_jaccard(query_tokens, ch_toks))
            avg_charge_sim = sum(charge_scores) / len(charge_scores) if charge_scores else 0
            compound_boost[label] = avg_charge_sim

        boosted = []
        for sim, label in scores:
            boost = compound_boost.get(label, 0)
            final_score = max(sim, boost)
            boosted.append((final_score, label))

        boosted.sort(reverse=True)
        return boosted

    def _build_candidate_section(
        self, input_text: str, char_budget: int
    ) -> str:
        if not self.examples:
            return ""

        query_tokens = _tokenize(input_text)
        scored_labels = self._score_labels(input_text)
        top_labels = [label for _, label in scored_labels[:TOP_K_LABELS]]

        parts = []
        total_chars = 0

        for label in top_labels:
            indices = self._label_to_indices.get(label, [])
            if not indices:
                header = f"### {label}\n(no training examples available)"
                if total_chars + len(header) + 2 > char_budget:
                    continue
                parts.append(header)
                total_chars += len(header) + 2
                continue

            scored_examples = []
            for idx in indices:
                raw_q = self.examples[idx].get("raw_question", self.examples[idx]["input"])
                sim = _jaccard(query_tokens, _tokenize(raw_q))
                scored_examples.append((sim, idx))
            scored_examples.sort(reverse=True)

            label_parts = [f"### {label}"]
            for _, idx in scored_examples:
                ex = self.examples[idx]
                raw_q = ex.get("raw_question", ex["input"])
                charges = _split_charges(ex["target"])
                charge_str = " + ".join(charges) if len(charges) > 1 else charges[0]
                ex_text = f"Q: {raw_q}\nCharges: {charge_str}\nFull label: {ex['target']}"
                label_parts.append(ex_text)

            block = "\n\n".join(label_parts)
            if total_chars + len(block) + 4 > char_budget:
                trimmed = label_parts[0]
                for lp in label_parts[1:]:
                    candidate = trimmed + "\n\n" + lp
                    if total_chars + len(candidate) + 4 > char_budget:
                        break
                    trimmed = candidate
                block = trimmed

            if total_chars + len(block) + 4 > char_budget:
                continue

            parts.append(block)
            total_chars += len(block) + 4

        remaining_budget = char_budget - total_chars
        if remaining_budget > 2000:
            covered_indices = set()
            for label in top_labels:
                for idx in self._label_to_indices.get(label, []):
                    covered_indices.add(idx)

            uncovered = []
            for i, ex in enumerate(self.examples):
                if i not in covered_indices:
                    raw_q = ex.get("raw_question", ex["input"])
                    sim = _jaccard(query_tokens, _tokenize(raw_q))
                    uncovered.append((sim, i))
            uncovered.sort(reverse=True)

            extra_parts = []
            extra_chars = 0
            for _, idx in uncovered[:5]:
                ex = self.examples[idx]
                raw_q = ex.get("raw_question", ex["input"])
                charges = _split_charges(ex["target"])
                charge_str = " + ".join(charges) if len(charges) > 1 else charges[0]
                part = f"Q: {raw_q}\nCharges: {charge_str}\nFull label: {ex['target']}"
                if extra_chars + len(part) + 2 > remaining_budget:
                    break
                extra_parts.append(part)
                extra_chars += len(part) + 2

            if extra_parts:
                parts.append(
                    "### Other relevant examples\n\n" + "\n\n".join(extra_parts)
                )

        if not parts:
            return ""
        return "\n\n---\n\n".join(parts)

    def predict(self, input_text: str) -> tuple[str, dict[str, Any]]:
        if not self.examples:
            response = self.call_llm(PROMPT_COLD.format(input=input_text))
            answer = extract_json_field(response, "final_answer")
            return answer, {"full_response": response, "mode": "cold"}

        compound_list = self._build_compound_list()

        overhead = len(compound_list) + 800
        candidate_budget = max(MAX_CHARS - overhead, 5000)
        candidate_section = self._build_candidate_section(input_text, candidate_budget)

        prompt = PROMPT_TEMPLATE.format(
            candidate_section=candidate_section,
            compound_list=compound_list,
            input=input_text,
        )

        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")

        return answer, {
            "full_response": response,
            "mode": "label_anchor",
            "num_examples": len(self.examples),
            "num_labels": len(self._all_labels),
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
            self._label_to_indices[label].append(idx)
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
        self._label_to_indices.clear()
        self._label_tokens.clear()
        self._charge_tokens.clear()
        for i, ex in enumerate(self.examples):
            self._label_to_indices[ex["target"]].append(i)
