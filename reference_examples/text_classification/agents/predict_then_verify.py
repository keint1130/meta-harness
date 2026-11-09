"""Predict-then-verify two-stage classification.

Makes an initial prediction using BM25-retrieved examples, then verifies
(and potentially corrects) by making a second LLM call with targeted
contrastive evidence for the predicted label and its most similar alternatives.

Key mechanism: two-stage prediction where the second stage provides focused
disambiguation evidence. Unlike two_pass_narrower (which narrowed labels in
pass 1), both passes here produce full predictions, and pass 2 only fires
to verify/correct pass 1 with targeted contrastive examples.
"""

import json
import math
from collections import defaultdict
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
TRUNC_CHARS = 300
SENTENCE_ENDS = set("。！？；.!?;\n")
VERIFY_BUDGET = 25000
MAX_VERIFY_LABELS = 6

PREDICT_TEMPLATE = """You are classifying criminal cases.

**All possible charges (罪名):**
{label_list}

{examples_section}

**New case to classify:**
{input}

**Rules:**
- Your answer MUST use EXACT charge names from the list above
- If multiple charges apply, separate them with semicolons
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[charge(s) exactly as listed above]"}}"""

VERIFY_TEMPLATE = """You are verifying a criminal case classification.

A previous analysis suggested the charge(s): **{initial_prediction}**

Below are examples of this charge and similar charges that are often confused.
Carefully compare the case facts against each charge's examples.

{contrastive_examples}

**Case to classify:**
{input}

**All possible charges (罪名):**
{label_list}

**Rules:**
- Confirm or correct the initial prediction
- Your answer MUST use EXACT charge names from the list above
- If multiple charges apply, separate them with semicolons
- Respond in JSON format

{{"reasoning": "[why you agree or disagree with the initial prediction]", "final_answer": "[charge(s) exactly as listed above]"}}"""


def _tokenize(text: str) -> list[str]:
    tokens = []
    for ch in text:
        if "一" <= ch <= "鿿":
            tokens.append(ch)
        elif ch.isalnum():
            tokens.append(ch.lower())
    return tokens


def _truncate_sentence(text: str, limit: int = TRUNC_CHARS) -> str:
    if len(text) <= limit:
        return text
    for i in range(limit, max(limit - 80, 0), -1):
        if text[i] in SENTENCE_ENDS:
            return text[: i + 1]
    return text[:limit]


def _normalize_answer(answer: str, known_labels: set[str]) -> str:
    parts = []
    for segment in answer.split(";"):
        segment = segment.strip()
        if not segment:
            continue
        for prefix in ["[罪名]", "[答案]"]:
            if segment.startswith(prefix):
                segment = segment[len(prefix):]
        for suffix in ["<eoa>", "</eoa>"]:
            if segment.endswith(suffix):
                segment = segment[: -len(suffix)]
        segment = segment.strip()
        if not segment:
            continue
        if segment in known_labels:
            parts.append(segment)
            continue
        if segment.endswith("罪") and segment[:-1] in known_labels:
            parts.append(segment[:-1])
            continue
        parts.append(segment)
    return ";".join(parts)


class PredictThenVerify(MemorySystem):

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self._known_labels: set[str] = set()
        self._label_to_indices: dict[str, list[int]] = defaultdict(list)
        self._index_dirty = True
        self._tf_docs: list[dict[str, int]] = []
        self._doc_lens: list[int] = []
        self._idf: dict[str, float] = {}
        self._avgdl: float = 1.0

    def _rebuild_index(self) -> None:
        if not self._index_dirty:
            return
        n = len(self.examples)
        self._tf_docs = []
        self._doc_lens = []
        self._label_to_indices = defaultdict(list)
        df: dict[str, int] = defaultdict(int)

        for i, ex in enumerate(self.examples):
            text = ex.get("raw_question", ex["input"])
            tokens = _tokenize(text)
            self._doc_lens.append(len(tokens))
            tf: dict[str, int] = {}
            for t in tokens:
                tf[t] = tf.get(t, 0) + 1
            self._tf_docs.append(tf)
            for t in set(tokens):
                df[t] += 1
            for label in ex["target"].split(";"):
                self._label_to_indices[label.strip()].append(i)

        self._avgdl = sum(self._doc_lens) / n if n else 1.0
        self._idf = {}
        for t, freq in df.items():
            self._idf[t] = math.log((n - freq + 0.5) / (freq + 0.5) + 1)
        self._index_dirty = False

    def _bm25_score(self, query_tokens: list[str], doc_idx: int) -> float:
        tf = self._tf_docs[doc_idx]
        dl = self._doc_lens[doc_idx]
        k1, b = 1.2, 0.75
        score = 0.0
        for t in query_tokens:
            if t not in tf:
                continue
            idf = self._idf.get(t, 0)
            term_tf = tf[t]
            score += idf * (term_tf * (k1 + 1)) / (
                term_tf + k1 * (1 - b + b * dl / self._avgdl)
            )
        return score

    def _find_similar_labels(self, target_labels: set[str], query_tokens: list[str]) -> list[str]:
        """Find labels most similar to the predicted labels based on BM25 of their examples."""
        label_scores: dict[str, float] = defaultdict(float)
        for label, indices in self._label_to_indices.items():
            if label in target_labels:
                continue
            best = max(self._bm25_score(query_tokens, i) for i in indices)
            label_scores[label] = best

        sorted_labels = sorted(label_scores.keys(), key=lambda l: -label_scores[l])
        return sorted_labels[:MAX_VERIFY_LABELS]

    def _build_contrastive_section(
        self, predicted_labels: set[str], similar_labels: list[str], query_tokens: list[str]
    ) -> str:
        """Build contrastive examples showing predicted label vs similar alternatives."""
        sections = []
        budget = VERIFY_BUDGET
        total = 0

        for label in list(predicted_labels) + similar_labels:
            indices = self._label_to_indices.get(label, [])
            if not indices:
                continue

            sorted_indices = sorted(indices, key=lambda i: -self._bm25_score(query_tokens, i))
            examples_for_label = []
            for idx in sorted_indices[:2]:
                ex = self.examples[idx]
                text = _truncate_sentence(ex.get("raw_question", ex["input"]), 200)
                examples_for_label.append(f"  - {text}")

            tag = "【predicted】" if label in predicted_labels else "【alternative】"
            section = f"{tag} {label}:\n" + "\n".join(examples_for_label)
            if total + len(section) > budget:
                break
            sections.append(section)
            total += len(section) + 2

        return "\n\n".join(sections)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        self._rebuild_index()

        label_list = "、".join(sorted(self._known_labels)) if self._known_labels else "（no labels learned yet）"

        if not self.examples:
            prompt = PREDICT_TEMPLATE.format(
                label_list=label_list,
                examples_section="",
                input=input,
            )
            response = self.call_llm(prompt)
            answer = extract_json_field(response, "final_answer")
            answer = _normalize_answer(answer, self._known_labels)
            return answer, {"full_response": response, "num_examples": 0, "verified": False}

        query_tokens = _tokenize(input)
        scores = [(i, self._bm25_score(query_tokens, i)) for i in range(len(self.examples))]
        scores.sort(key=lambda x: -x[1])

        overhead = len(label_list) + 500
        example_budget = MAX_CHARS - overhead

        parts = []
        total = 0
        for idx, _ in scores:
            ex = self.examples[idx]
            question = _truncate_sentence(ex.get("raw_question", ex["input"]))
            part = f"Case: {question}\nCharge: {ex['target']}"
            if total + len(part) > example_budget:
                break
            parts.append(part)
            total += len(part) + 2

        examples_section = "**Reference cases:**\n\n" + "\n\n".join(parts) if parts else ""

        predict_prompt = PREDICT_TEMPLATE.format(
            label_list=label_list,
            examples_section=examples_section,
            input=input,
        )
        response1 = self.call_llm(predict_prompt)
        initial_answer = extract_json_field(response1, "final_answer")
        initial_answer = _normalize_answer(initial_answer, self._known_labels)

        predicted_labels = {s.strip() for s in initial_answer.split(";") if s.strip()}
        if not predicted_labels:
            return initial_answer, {
                "full_response": response1,
                "num_examples": len(parts),
                "verified": False,
            }

        similar_labels = self._find_similar_labels(predicted_labels, query_tokens)
        contrastive_section = self._build_contrastive_section(
            predicted_labels, similar_labels, query_tokens
        )

        verify_prompt = VERIFY_TEMPLATE.format(
            initial_prediction=initial_answer,
            contrastive_examples=contrastive_section,
            input=input,
            label_list=label_list,
        )
        response2 = self.call_llm(verify_prompt)
        final_answer = extract_json_field(response2, "final_answer")
        final_answer = _normalize_answer(final_answer, self._known_labels)

        return final_answer, {
            "full_response": response2,
            "initial_prediction": initial_answer,
            "num_examples": len(parts),
            "similar_labels_checked": len(similar_labels),
            "verified": True,
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
            for label in r["ground_truth"].split(";"):
                self._known_labels.add(label.strip())
        self._index_dirty = True

    def get_state(self) -> str:
        return json.dumps({
            "examples": self.examples,
            "known_labels": sorted(self._known_labels),
        })

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._known_labels = set(data.get("known_labels", []))
        self._index_dirty = True
