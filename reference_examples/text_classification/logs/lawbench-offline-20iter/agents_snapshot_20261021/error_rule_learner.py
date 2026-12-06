"""Error rule learner: uses LLM during training to extract disambiguation rules from errors."""

import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

PROMPT_TEMPLATE = """Solve the problem below based on the examples and disambiguation rules provided.

{label_catalog}

{rules_section}

{examples_section}

**Problem:**
{input}

**Instructions:**
- Pay special attention to the disambiguation rules above
- Use the examples as reference for how to answer
- Your answer must use the exact label names shown
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

RULE_EXTRACTION_PROMPT = """You are a legal classification expert. The model made the following prediction errors:

{error_cases}

For each error, write a concise disambiguation rule (one sentence) that explains the key legal distinction between the predicted label and the correct label. Focus on the factual elements that differentiate them.

Respond in JSON format:
{{"rules": ["rule1", "rule2", ...]}}"""

MAX_CHARS = 30000
CATALOG_PREFIX = "Known labels:\n"
COVERAGE_BUDGET_RATIO = 0.5
RULES_BUDGET = 3000
RULE_EXTRACTION_INTERVAL = 25


def _seed_for_input(input_text: str) -> int:
    return int.from_bytes(hashlib.sha256(input_text.encode()).digest()[:8], "big")


def _parse_labels(target: str) -> set[str]:
    target = target.replace("；", ";")
    return {c.strip() for c in target.split(";") if c.strip()}


def _extract_ngrams(text: str) -> list[str]:
    return [text[i : i + 2] for i in range(len(text) - 1)]


class ErrorRuleLearner(MemorySystem):
    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self._label_to_indices: dict[str, list[int]] = defaultdict(list)
        self._all_labels: set[str] = set()
        self._doc_ngram_sets: list[set[str]] = []
        self._idf: dict[str, float] = {}
        self._rules: list[str] = []
        self._pending_errors: list[dict[str, str]] = []
        self._total_seen: int = 0

    def _rebuild_index(self):
        self._label_to_indices = defaultdict(list)
        self._all_labels = set()
        self._doc_ngram_sets = []
        df: Counter = Counter()

        for i, ex in enumerate(self.examples):
            labels = _parse_labels(ex["target"])
            self._all_labels.update(labels)
            for label in labels:
                self._label_to_indices[label].append(i)
            text = ex.get("raw_question", ex["input"])
            ngram_set = set(_extract_ngrams(text))
            self._doc_ngram_sets.append(ngram_set)
            df.update(ngram_set)

        n = len(self.examples)
        if n > 0:
            self._idf = {
                term: math.log(n / (1 + count)) for term, count in df.items()
            }
        else:
            self._idf = {}

    def _tfidf_similarity(self, query_ngrams: Counter, doc_idx: int) -> float:
        doc_set = self._doc_ngram_sets[doc_idx]
        score = 0.0
        for term, tf in query_ngrams.items():
            if term in doc_set:
                score += tf * self._idf.get(term, 0)
        return score

    def _build_label_catalog(self) -> str:
        if not self._all_labels:
            return ""
        labels_str = ", ".join(sorted(self._all_labels))
        return CATALOG_PREFIX + labels_str

    def _build_rules_section(self) -> str:
        if not self._rules:
            return ""
        rules_text = "\n".join(f"- {r}" for r in self._rules)
        total = 0
        trimmed = []
        for r in self._rules:
            line = f"- {r}"
            if total + len(line) + 1 > RULES_BUDGET:
                break
            trimmed.append(line)
            total += len(line) + 1
        return "## Disambiguation Rules\n" + "\n".join(trimmed)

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
        selected_idx: set[int] = set()
        selected_order: list[int] = []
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

        query_ngrams = Counter(_extract_ngrams(query_text))
        remaining = []
        for i in range(len(self.examples)):
            if i in selected_idx:
                continue
            sim = self._tfidf_similarity(query_ngrams, i)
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

    def _extract_rules_from_errors(self):
        if not self._pending_errors:
            return
        cases = []
        for err in self._pending_errors[-8:]:
            cases.append(
                f"Case: {err['input'][:200]}\n"
                f"Predicted: {err['prediction']}\n"
                f"Correct: {err['ground_truth']}"
            )
        prompt = RULE_EXTRACTION_PROMPT.format(error_cases="\n\n".join(cases))
        response = self.call_llm(prompt)
        try:
            data = json.loads(response)
            if isinstance(data, dict) and "rules" in data:
                new_rules = [str(r) for r in data["rules"] if r]
                self._rules.extend(new_rules)
        except json.JSONDecodeError:
            field = extract_json_field(response, "rules")
            if field and field != "[]":
                self._rules.append(field)
        self._pending_errors.clear()

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        seed = _seed_for_input(input)
        label_catalog = self._build_label_catalog()
        rules_section = self._build_rules_section()
        rules_len = len(rules_section)

        example_budget = MAX_CHARS - len(label_catalog) - rules_len - 200
        selected = self._hybrid_select(input, seed, example_budget)

        parts = []
        for ex in selected:
            q = ex.get("raw_question", ex["input"])
            parts.append(f"Q: {q}\nA: {ex['target']}")
        examples_section = "\n\n".join(parts)

        prompt = PROMPT_TEMPLATE.format(
            label_catalog=label_catalog,
            rules_section=rules_section,
            examples_section=examples_section,
            input=input,
        )

        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")

        return answer, {
            "full_response": response,
            "num_examples": len(self.examples),
            "num_rules": len(self._rules),
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
            self._total_seen += 1

            if not r.get("was_correct", True) and r.get("prediction"):
                pred_labels = _parse_labels(r["prediction"])
                actual_labels = _parse_labels(r["ground_truth"])
                if pred_labels != actual_labels:
                    self._pending_errors.append({
                        "input": r.get("raw_question", r["input"])[:300],
                        "prediction": r["prediction"],
                        "ground_truth": r["ground_truth"],
                    })

        self._rebuild_index()

        if (
            self._pending_errors
            and self._total_seen >= 50
            and self._total_seen % RULE_EXTRACTION_INTERVAL == 0
        ):
            self._extract_rules_from_errors()

    def get_context_length(self) -> int:
        catalog = self._build_label_catalog()
        rules = self._build_rules_section()
        dummy_query = (
            self.examples[0].get("raw_question", self.examples[0]["input"])
            if self.examples
            else ""
        )
        budget = MAX_CHARS - len(catalog) - len(rules) - 200
        selected = self._hybrid_select(dummy_query, 42, budget)
        total = len(catalog) + len(rules)
        for ex in selected:
            q = ex.get("raw_question", ex["input"])
            total += len(f"Q: {q}\nA: {ex['target']}") + 2
        return total

    def get_state(self) -> str:
        return json.dumps(
            {
                "examples": self.examples,
                "rules": self._rules,
                "pending_errors": self._pending_errors,
                "total_seen": self._total_seen,
            },
            indent=2,
        )

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._rules = data.get("rules", [])
        self._pending_errors = data.get("pending_errors", [])
        self._total_seen = data.get("total_seen", 0)
        self._rebuild_index()
