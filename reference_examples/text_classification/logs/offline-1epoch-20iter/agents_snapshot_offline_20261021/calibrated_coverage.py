"""Calibrated Coverage — self-calibration from training prediction errors.

Builds on coverage_bm25 with an active learning mechanism: during training,
tracks the model's own prediction errors to build calibration data:
- Over-predicted labels: labels the model predicts far more often than they
  actually appear (false-positive attractors)
- Specific correction pairs: (predicted_label -> ground_truth) error patterns

During sparse-regime prediction, injects a compact calibration warning into
the prompt listing the most over-predicted labels and suggesting the model
double-check if it's about to choose one of those. This targets the model's
systematic biases rather than individual example quality.

Dense regime is unchanged (Jaccard+diversity, full text).
"""

import json
import math
import re
from collections import Counter
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

PROMPT_SIMPLE = """Solve the problem below based on the examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

PROMPT_CALIBRATED = """Solve the problem below based on the examples provided.

{label_hint}{calibration_note}{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- The label distribution hint above shows likely categories for similar inputs
- Choose from the labels shown in the examples when possible
{calibration_instruction}- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

MAX_CHARS = 30000
TRUNC_CHARS = 300
LABEL_HINT_K = 20
DENSITY_THRESHOLD = 3.0
BM25_K1 = 1.5
BM25_B = 0.75
MIN_PREDICTIONS_FOR_CALIBRATION = 30
OVER_PREDICT_THRESHOLD = 3


def _tokenize_set(text: str) -> set[str]:
    tokens = set(re.findall(r"[a-zA-Z0-9]+", text.lower()))
    chinese = re.findall(r"[一-鿿]", text)
    tokens.update(chinese)
    for i in range(len(chinese) - 1):
        tokens.add(chinese[i] + chinese[i + 1])
    return tokens


def _tokenize_counter(text: str) -> Counter:
    words = re.findall(r"[a-zA-Z0-9]+", text.lower())
    chinese = re.findall(r"[一-鿿]", text)
    bigrams = [chinese[i] + chinese[i + 1] for i in range(len(chinese) - 1)]
    tf: Counter = Counter(words)
    tf.update(chinese)
    tf.update(bigrams)
    return tf


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _truncate(text: str, max_len: int) -> str:
    if len(text) <= max_len:
        return text
    cut = text[:max_len]
    for sep in ("\n", "。", ".", "；", "，", ",", " "):
        last = cut.rfind(sep)
        if last > max_len * 0.5:
            return cut[: last + 1].rstrip()
    return cut


class BM25Index:

    def __init__(self, k1: float = BM25_K1, b: float = BM25_B) -> None:
        self.k1 = k1
        self.b = b
        self.doc_freqs: Counter = Counter()
        self.num_docs: int = 0
        self.total_doc_len: int = 0
        self.doc_lengths: list[int] = []
        self.doc_tfs: list[Counter] = []

    @property
    def avgdl(self) -> float:
        return self.total_doc_len / self.num_docs if self.num_docs > 0 else 1.0

    def add_document(self, tf: Counter) -> None:
        self.num_docs += 1
        doc_len = sum(tf.values())
        self.total_doc_len += doc_len
        self.doc_lengths.append(doc_len)
        self.doc_tfs.append(tf)
        for term in tf:
            self.doc_freqs[term] += 1

    def idf(self, term: str) -> float:
        df = self.doc_freqs.get(term, 0)
        if df == 0:
            return 0.0
        return math.log(1.0 + (self.num_docs - df + 0.5) / (df + 0.5))

    def score(self, query_terms: set[str], doc_idx: int) -> float:
        doc_tf = self.doc_tfs[doc_idx]
        doc_len = self.doc_lengths[doc_idx]
        avg = self.avgdl

        score = 0.0
        for term in query_terms:
            if term not in doc_tf:
                continue
            tf = doc_tf[term]
            term_idf = self.idf(term)
            numerator = tf * (self.k1 + 1)
            denominator = tf + self.k1 * (1 - self.b + self.b * doc_len / avg)
            score += term_idf * numerator / denominator
        return score


class CalibratedCoverage(MemorySystem):
    """Coverage-first BM25 with self-calibration from training errors."""

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self._set_cache: list[set[str]] = []
        self._bm25_index = BM25Index()
        self._label_set: set[str] = set()
        self._prediction_counts: Counter = Counter()
        self._ground_truth_counts: Counter = Counter()
        self._error_pairs: Counter = Counter()
        self._total_predictions: int = 0

    def _is_dense(self) -> bool:
        if not self._label_set:
            return False
        return len(self.examples) / len(self._label_set) >= DENSITY_THRESHOLD

    def _predict_dense(self, input_text: str, query_tokens: set[str]) -> tuple[str, dict[str, Any]]:
        scored = []
        for i in range(len(self.examples)):
            sim = _jaccard(query_tokens, self._set_cache[i])
            scored.append((sim, i))
        scored.sort(reverse=True)

        all_labels = set(self._label_set)
        uncovered = set(all_labels)
        selected_indices: set[int] = set()
        total_chars = 0

        for sim, i in scored:
            label = self.examples[i]["target"]
            if label not in uncovered:
                continue
            raw_q = self.examples[i].get("raw_question", self.examples[i]["input"])
            part_len = len(f"Q: {raw_q}\nA: {label}") + 2
            if total_chars + part_len > MAX_CHARS:
                continue
            selected_indices.add(i)
            total_chars += part_len
            uncovered.discard(label)

        for sim, i in scored:
            if i in selected_indices:
                continue
            ex = self.examples[i]
            raw_q = ex.get("raw_question", ex["input"])
            part_len = len(f"Q: {raw_q}\nA: {ex['target']}") + 2
            if total_chars + part_len > MAX_CHARS:
                continue
            selected_indices.add(i)
            total_chars += part_len

        result = []
        for sim, i in scored:
            if i in selected_indices:
                result.append(self.examples[i])

        parts = []
        for ex in result:
            raw_q = ex.get("raw_question", ex["input"])
            parts.append(f"Q: {raw_q}\nA: {ex['target']}")
        examples_section = "\n\n".join(parts)

        prompt = PROMPT_SIMPLE.format(
            examples_section=examples_section,
            input=input_text,
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {
            "full_response": response,
            "num_selected": len(result),
            "strategy": "dense_jaccard_diversity",
        }

    def _build_label_hint(self, scored: list[tuple[float, int]]) -> str:
        k = min(LABEL_HINT_K, len(scored))
        if k == 0:
            return ""
        label_votes = Counter()
        for _, i in scored[:k]:
            label_votes[self.examples[i]["target"]] += 1
        if not label_votes:
            return ""
        lines = ["**Labels most frequently seen for similar inputs:**"]
        for label, count in label_votes.most_common(10):
            lines.append(f"- {label} ({count}x)")
        return "\n".join(lines) + "\n\n"

    def _build_calibration_note(self) -> tuple[str, str]:
        if self._total_predictions < MIN_PREDICTIONS_FOR_CALIBRATION:
            return "", ""

        over_predicted = []
        for label in self._prediction_counts:
            pred_c = self._prediction_counts[label]
            actual_c = self._ground_truth_counts.get(label, 0)
            excess = pred_c - actual_c
            if excess >= OVER_PREDICT_THRESHOLD:
                over_predicted.append((label, pred_c, actual_c, excess))

        if not over_predicted:
            return "", ""

        over_predicted.sort(key=lambda x: -x[3])
        top_over = over_predicted[:5]

        lines = ["**Calibration warning — these labels are often over-predicted:**"]
        for label, pred_c, actual_c, excess in top_over:
            actual_labels = []
            for (p, g), count in self._error_pairs.most_common():
                if p == label and count >= 2:
                    actual_labels.append(g)
            if actual_labels:
                alts = ", ".join(actual_labels[:3])
                lines.append(f"- {label} (consider instead: {alts})")
            else:
                lines.append(f"- {label}")

        note = "\n".join(lines) + "\n\n"
        instruction = (
            "- If your initial answer is one of the over-predicted labels above, "
            "double-check by comparing with alternative labels\n"
        )
        return note, instruction

    def _predict_sparse(self, input_text: str, query_terms: set[str]) -> tuple[str, dict[str, Any]]:
        scored = []
        for i in range(len(self.examples)):
            sim = self._bm25_index.score(query_terms, i)
            scored.append((sim, i))
        scored.sort(reverse=True)

        label_hint = self._build_label_hint(scored)
        calibration_note, calibration_instruction = self._build_calibration_note()

        seen_labels: set[str] = set()
        selected: list[tuple[float, int]] = []
        total_chars = 0

        for sim, i in scored:
            ex = self.examples[i]
            label = ex["target"]
            if label in seen_labels:
                continue
            raw_q = ex.get("raw_question", ex["input"])
            display_q = _truncate(raw_q, TRUNC_CHARS)
            part_len = len(f"Q: {display_q}\nA: {label}") + 2
            if total_chars + part_len > MAX_CHARS:
                continue
            selected.append((sim, i))
            total_chars += part_len
            seen_labels.add(label)

        selected.reverse()

        parts = []
        for _, i in selected:
            ex = self.examples[i]
            raw_q = ex.get("raw_question", ex["input"])
            display_q = _truncate(raw_q, TRUNC_CHARS)
            parts.append(f"Q: {display_q}\nA: {ex['target']}")
        examples_section = "\n\n".join(parts)

        prompt = PROMPT_CALIBRATED.format(
            label_hint=label_hint,
            calibration_note=calibration_note,
            calibration_instruction=calibration_instruction,
            examples_section=examples_section,
            input=input_text,
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {
            "full_response": response,
            "num_selected": len(selected),
            "num_labels_covered": len(seen_labels),
            "has_calibration": bool(calibration_note),
            "strategy": "sparse_calibrated_coverage",
        }

    def predict(self, input_text: str) -> tuple[str, dict[str, Any]]:
        if not self.examples:
            prompt = PROMPT_SIMPLE.format(
                examples_section="", input=input_text
            )
            response = self.call_llm(prompt)
            answer = extract_json_field(response, "final_answer")
            return answer, {"full_response": response, "num_selected": 0}

        query_tokens = _tokenize_set(input_text)

        if self._is_dense():
            return self._predict_dense(input_text, query_tokens)
        else:
            return self._predict_sparse(input_text, query_tokens)

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
            self._label_set.add(ex["target"])
            raw_q = ex.get("raw_question", ex["input"])
            self._set_cache.append(_tokenize_set(raw_q))
            self._bm25_index.add_document(_tokenize_counter(raw_q))

            prediction = r.get("prediction", "")
            ground_truth = r["ground_truth"]
            if prediction:
                self._total_predictions += 1
                self._prediction_counts[prediction] += 1
                self._ground_truth_counts[ground_truth] += 1
                if not r.get("was_correct", False) and prediction != ground_truth:
                    self._error_pairs[(prediction, ground_truth)] += 1

    def get_state(self) -> str:
        return json.dumps({
            "examples": self.examples,
            "prediction_counts": dict(self._prediction_counts),
            "ground_truth_counts": dict(self._ground_truth_counts),
            "error_pairs": {
                f"{p}||{g}": c for (p, g), c in self._error_pairs.items()
            },
            "total_predictions": self._total_predictions,
        }, indent=2)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._set_cache = [
            _tokenize_set(ex.get("raw_question", ex["input"])) for ex in self.examples
        ]
        self._label_set = set(ex["target"] for ex in self.examples)
        self._bm25_index = BM25Index()
        for ex in self.examples:
            raw_q = ex.get("raw_question", ex["input"])
            self._bm25_index.add_document(_tokenize_counter(raw_q))
        self._prediction_counts = Counter(data.get("prediction_counts", {}))
        self._ground_truth_counts = Counter(data.get("ground_truth_counts", {}))
        self._total_predictions = data.get("total_predictions", 0)
        self._error_pairs = Counter()
        for key, count in data.get("error_pairs", {}).items():
            parts = key.split("||", 1)
            if len(parts) == 2:
                self._error_pairs[(parts[0], parts[1])] = count
