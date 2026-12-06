"""Label summary memory: LLM-generated per-label descriptions enrich the label catalog."""

import hashlib
import json
import random
from collections import Counter, defaultdict
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{label_catalog}

{examples_section}

**Problem:**
{input}

**Instructions:**
- Use the label descriptions above to understand what each charge means
- Use the examples as reference for how to answer
- Your answer must use the exact label names shown
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

SUMMARY_PROMPT = """For each label below, write a one-sentence description (under 50 characters)
of what key facts characterize cases with this charge. Focus on the distinguishing
legal elements, not generic descriptions.

{label_cases}

Respond in JSON: {{"descriptions": {{"label_name": "brief description", ...}}}}"""

MAX_CHARS = 30000
COVERAGE_BUDGET_RATIO = 0.6
SUMMARY_MIN_EXAMPLES = 3
SUMMARY_BATCH_SIZE = 15
SUMMARY_TRIGGER = 150


def _seed_for_input(input_text: str) -> int:
    return int.from_bytes(hashlib.sha256(input_text.encode()).digest()[:8], "big")


def _parse_labels(target: str) -> set[str]:
    target = target.replace("；", ";")
    return {c.strip() for c in target.split(";") if c.strip()}


def _char_bigrams(text: str) -> set[tuple[str, str]]:
    return set(zip(text, text[1:]))


def _bigram_similarity(a_bigrams: set, b_bigrams: set) -> float:
    if not a_bigrams or not b_bigrams:
        return 0.0
    return len(a_bigrams & b_bigrams) / len(a_bigrams | b_bigrams)


class LabelSummaryMemory(MemorySystem):
    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self._label_to_indices: dict[str, list[int]] = defaultdict(list)
        self._all_labels: set[str] = set()
        self._bigram_cache: list[set] = []
        self._label_counts: dict[str, int] = Counter()
        self._label_descriptions: dict[str, str] = {}
        self._total_seen: int = 0
        self._summaries_generated: bool = False

    def _rebuild_index(self):
        self._label_to_indices = defaultdict(list)
        self._all_labels = set()
        self._bigram_cache = []
        self._label_counts = Counter()
        for i, ex in enumerate(self.examples):
            labels = _parse_labels(ex["target"])
            self._all_labels.update(labels)
            for label in labels:
                self._label_to_indices[label].append(i)
                self._label_counts[label] += 1
            text = ex.get("raw_question", ex["input"])
            self._bigram_cache.append(_char_bigrams(text))

    def _build_label_catalog(self) -> str:
        if not self._all_labels:
            return ""
        lines = []
        for label in sorted(self._all_labels):
            desc = self._label_descriptions.get(label)
            if desc:
                lines.append(f"{label}: {desc}")
            else:
                lines.append(label)
        return "Known labels:\n" + "\n".join(lines)

    @staticmethod
    def _ex_text_len(ex: dict) -> int:
        q = ex.get("raw_question", ex["input"])
        return len(f"Q: {q}\nA: {ex['target']}") + 2

    def _hybrid_select(self, query_text: str, seed: int, budget: int) -> list[dict[str, str]]:
        if not self.examples:
            return []

        rng = random.Random(seed)
        coverage_budget = int(budget * COVERAGE_BUDGET_RATIO)

        uncovered = set(self._all_labels)
        selected_idx = set()
        selected_order = []
        total_chars = 0
        indices = list(range(len(self.examples)))

        while uncovered:
            best_idx = None
            best_coverage = 0
            best_len = float("inf")

            rng.shuffle(indices)
            for idx in indices:
                if idx in selected_idx:
                    continue
                ex = self.examples[idx]
                labels = _parse_labels(ex["target"])
                new_cov = len(labels & uncovered)
                elen = self._ex_text_len(ex)

                if total_chars + elen > coverage_budget:
                    continue

                if new_cov > best_coverage or (
                    new_cov == best_coverage and elen < best_len
                ):
                    best_idx = idx
                    best_coverage = new_cov
                    best_len = elen

            if best_idx is None or best_coverage == 0:
                break

            selected_idx.add(best_idx)
            selected_order.append(best_idx)
            total_chars += self._ex_text_len(self.examples[best_idx])
            uncovered -= _parse_labels(self.examples[best_idx]["target"])

        query_bigrams = _char_bigrams(query_text)
        remaining = []
        for i in range(len(self.examples)):
            if i in selected_idx:
                continue
            sim = _bigram_similarity(query_bigrams, self._bigram_cache[i])
            remaining.append((i, sim))

        remaining.sort(key=lambda x: -x[1])

        for idx, _sim in remaining:
            elen = self._ex_text_len(self.examples[idx])
            if total_chars + elen > budget:
                continue
            selected_idx.add(idx)
            selected_order.append(idx)
            total_chars += elen

        return [self.examples[i] for i in selected_order]

    def _format_examples_section(self, input_text: str, seed: int):
        catalog = self._build_label_catalog()
        example_budget = MAX_CHARS - len(catalog) - 100

        selected = self._hybrid_select(input_text, seed, example_budget)

        parts = []
        for ex in selected:
            q = ex.get("raw_question", ex["input"])
            parts.append(f"Q: {q}\nA: {ex['target']}")

        return catalog, "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        seed = _seed_for_input(input)
        label_catalog, examples_section = self._format_examples_section(input, seed)
        prompt = PROMPT_TEMPLATE.format(
            label_catalog=label_catalog,
            examples_section=examples_section,
            input=input,
        )

        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")

        return answer, {
            "full_response": response,
            "num_examples": len(self.examples),
            "num_descriptions": len(self._label_descriptions),
        }

    def _generate_label_summaries(self):
        labels_to_summarize = [
            l for l in sorted(self._all_labels)
            if self._label_counts[l] >= SUMMARY_MIN_EXAMPLES
            and l not in self._label_descriptions
        ]
        if not labels_to_summarize:
            return

        for batch_start in range(0, len(labels_to_summarize), SUMMARY_BATCH_SIZE):
            batch_labels = labels_to_summarize[batch_start:batch_start + SUMMARY_BATCH_SIZE]
            label_case_parts = []

            for label in batch_labels:
                indices = self._label_to_indices.get(label, [])
                case_texts = []
                for idx in indices[:3]:
                    ex = self.examples[idx]
                    q = ex.get("raw_question", ex["input"])[:200]
                    case_texts.append(f"  - {q}")
                label_case_parts.append(
                    f"Label: {label}\nExamples:\n" + "\n".join(case_texts)
                )

            prompt = SUMMARY_PROMPT.format(
                label_cases="\n\n".join(label_case_parts)
            )
            response = self.call_llm(prompt)

            try:
                data = json.loads(response)
                if isinstance(data, dict) and "descriptions" in data:
                    descs = data["descriptions"]
                    if isinstance(descs, dict):
                        for label, desc in descs.items():
                            desc_str = str(desc).strip()
                            if desc_str and label in self._all_labels:
                                self._label_descriptions[label] = desc_str[:80]
            except (json.JSONDecodeError, TypeError):
                pass

        self._summaries_generated = True

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
            self._total_seen += 1

        self._rebuild_index()

        if (
            not self._summaries_generated
            and self._total_seen >= SUMMARY_TRIGGER
        ):
            self._generate_label_summaries()

    def get_context_length(self) -> int:
        catalog = self._build_label_catalog()
        dummy_query = self.examples[0].get("raw_question", self.examples[0]["input"]) if self.examples else ""
        selected = self._hybrid_select(dummy_query, 42, MAX_CHARS - len(catalog) - 100)
        total = len(catalog)
        for ex in selected:
            q = ex.get("raw_question", ex["input"])
            total += len(f"Q: {q}\nA: {ex['target']}") + 2
        return total

    def get_state(self) -> str:
        return json.dumps({
            "examples": self.examples,
            "label_descriptions": self._label_descriptions,
            "total_seen": self._total_seen,
            "summaries_generated": self._summaries_generated,
        }, indent=2)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._label_descriptions = data.get("label_descriptions", {})
        self._total_seen = data.get("total_seen", 0)
        self._summaries_generated = data.get("summaries_generated", False)
        self._rebuild_index()
