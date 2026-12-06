"""Self-verify predict: predict with hybrid_retrieval, then verify with targeted comparison."""

import hashlib
import json
import random
from collections import defaultdict
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

PREDICT_TEMPLATE = """Solve the problem below based on the examples provided.

{label_catalog}

{examples_section}

**Problem:**
{input}

**Instructions:**
- Use the examples above as reference for how to answer
- Your answer must use the exact label names shown in the examples
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

VERIFY_TEMPLATE = """You previously classified a case as: "{prediction}"

Review whether this classification is correct by comparing against these reference cases.

**Cases classified as "{prediction}":**
{prediction_examples}

**Cases classified as alternative labels:**
{alternative_examples}

**Case to classify:**
{input}

**Instructions:**
- Confirm "{prediction}" if it matches the case facts
- Only change the label if the evidence clearly indicates a different charge
- Your answer must use exact label names from the references
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

MAX_CHARS = 30000
CATALOG_PREFIX = "Known labels:\n"
COVERAGE_BUDGET_RATIO = 0.6
NUM_ALTERNATIVES = 3
EXAMPLES_PER_LABEL = 2
VERIFY_BUDGET = 8000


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


class SelfVerifyPredict(MemorySystem):
    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self._label_to_indices: dict[str, list[int]] = defaultdict(list)
        self._all_labels: set[str] = set()
        self._bigram_cache: list[set] = []

    def _rebuild_index(self):
        self._label_to_indices = defaultdict(list)
        self._all_labels = set()
        self._bigram_cache = []
        for i, ex in enumerate(self.examples):
            labels = _parse_labels(ex["target"])
            self._all_labels.update(labels)
            for label in labels:
                self._label_to_indices[label].append(i)
            text = ex.get("raw_question", ex["input"])
            self._bigram_cache.append(_char_bigrams(text))

    def _build_label_catalog(self) -> str:
        if not self._all_labels:
            return ""
        labels_str = ", ".join(sorted(self._all_labels))
        return CATALOG_PREFIX + labels_str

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

    def _find_alternative_labels(self, predicted_label: str) -> list[str]:
        """Find labels most similar to the predicted label by name."""
        pred_bigrams = _char_bigrams(predicted_label)
        scored = []
        for label in self._all_labels:
            if label == predicted_label:
                continue
            label_bigrams = _char_bigrams(label)
            sim = _bigram_similarity(pred_bigrams, label_bigrams)
            scored.append((label, sim))
        scored.sort(key=lambda x: -x[1])
        return [label for label, _ in scored[:NUM_ALTERNATIVES]]

    def _build_verification_prompt(self, input_text: str, prediction: str) -> str:
        pred_labels = _parse_labels(prediction)
        primary_label = sorted(pred_labels)[0] if pred_labels else prediction

        # Collect examples for predicted label
        pred_examples = []
        total_chars = 0
        for label in pred_labels:
            for idx in self._label_to_indices.get(label, []):
                ex = self.examples[idx]
                q = ex.get("raw_question", ex["input"])
                entry = f"Q: {q}\nA: {ex['target']}"
                if total_chars + len(entry) > VERIFY_BUDGET // 2:
                    break
                pred_examples.append(entry)
                total_chars += len(entry) + 2
                if len(pred_examples) >= EXAMPLES_PER_LABEL:
                    break

        # Collect examples for alternative labels
        alt_labels = self._find_alternative_labels(primary_label)
        alt_examples = []
        alt_chars = 0
        for alt_label in alt_labels:
            count = 0
            for idx in self._label_to_indices.get(alt_label, []):
                ex = self.examples[idx]
                q = ex.get("raw_question", ex["input"])
                entry = f"[{alt_label}]\nQ: {q}\nA: {ex['target']}"
                if alt_chars + len(entry) > VERIFY_BUDGET // 2:
                    break
                alt_examples.append(entry)
                alt_chars += len(entry) + 2
                count += 1
                if count >= EXAMPLES_PER_LABEL:
                    break

        return VERIFY_TEMPLATE.format(
            prediction=prediction,
            prediction_examples="\n\n".join(pred_examples) if pred_examples else "(no examples available)",
            alternative_examples="\n\n".join(alt_examples) if alt_examples else "(no alternatives found)",
            input=input_text,
        )

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        seed = _seed_for_input(input)

        # Phase 1: Standard hybrid prediction
        catalog = self._build_label_catalog()
        example_budget = MAX_CHARS - len(catalog) - 100
        selected = self._hybrid_select(input, seed, example_budget)

        parts = []
        for ex in selected:
            q = ex.get("raw_question", ex["input"])
            parts.append(f"Q: {q}\nA: {ex['target']}")

        prompt = PREDICT_TEMPLATE.format(
            label_catalog=catalog,
            examples_section="\n\n".join(parts),
            input=input,
        )

        response1 = self.call_llm(prompt)
        initial_answer = extract_json_field(response1, "final_answer")

        # Phase 2: Verification with targeted comparison
        if not initial_answer or not self.examples:
            return initial_answer, {
                "full_response": response1,
                "num_examples": len(self.examples),
                "verified": False,
            }

        verify_prompt = self._build_verification_prompt(input, initial_answer)
        response2 = self.call_llm(verify_prompt)
        final_answer = extract_json_field(response2, "final_answer")

        if not final_answer:
            final_answer = initial_answer

        return final_answer, {
            "full_response": response2,
            "initial_prediction": initial_answer,
            "verified": True,
            "changed": final_answer != initial_answer,
            "num_examples": len(self.examples),
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
        self._rebuild_index()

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
        return json.dumps({"examples": self.examples}, indent=2)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._rebuild_index()
