"""Self-verification contrastive retrieval.

In offline mode, confusion_contrastive's confusion matrix is never populated
(was_correct is always True). This system fixes that by using the LLM to
self-verify a subset of training examples after all training data is stored,
building a real confusion matrix from actual LLM errors.

Key mechanism: LLM self-verification during learning activates the contrastive
disambiguation mechanism that is dead in offline mode.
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
TOP_K_FOR_CONFUSION = 10
MAX_CONTRAST_PAIRS = 5
VERIFY_COUNT = 15
VERIFY_BUDGET = 20000

PROMPT_TEMPLATE = """You are classifying criminal cases.

**All possible charges (罪名):**
{label_list}

{contrast_section}

{examples_section}

**New case to classify:**
{input}

**Rules:**
- Your answer MUST use EXACT charge names from the list above
- If multiple charges apply, separate them with semicolons
- Pay careful attention to the disambiguation notes above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[charge(s) exactly as listed above]"}}"""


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


class SelfVerifyContrastive(MemorySystem):

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self._known_labels: set[str] = set()
        self._confusion: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self._label_to_indices: dict[str, list[int]] = defaultdict(list)
        self._index_dirty = True
        self._verified = False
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

    def _select_verify_indices(self) -> list[int]:
        """Select training examples for self-verification.

        Strategy: pick one example from each of the most common labels.
        Common labels have the most confusion potential and are most likely
        to appear in the val set.
        """
        label_counts: dict[str, int] = defaultdict(int)
        for ex in self.examples:
            for l in ex["target"].split(";"):
                label_counts[l.strip()] += 1

        common_labels = sorted(label_counts.keys(), key=lambda l: -label_counts[l])

        selected: list[int] = []
        used: set[int] = set()
        for label in common_labels:
            if len(selected) >= VERIFY_COUNT:
                break
            indices = self._label_to_indices.get(label, [])
            for idx in indices:
                if idx not in used:
                    selected.append(idx)
                    used.add(idx)
                    break
        return selected

    def _build_verify_prompt(self, target_idx: int) -> str:
        """Build a prediction prompt for self-verification of a training example."""
        target = self.examples[target_idx]
        query_text = target.get("raw_question", target["input"])
        query_tokens = _tokenize(query_text)

        label_list = "、".join(sorted(self._known_labels))

        scores = [
            (i, self._bm25_score(query_tokens, i))
            for i in range(len(self.examples))
            if i != target_idx
        ]
        scores.sort(key=lambda x: -x[1])

        parts = []
        total = 0
        for idx, _ in scores:
            ex = self.examples[idx]
            question = _truncate_sentence(ex.get("raw_question", ex["input"]))
            part = f"Case: {question}\nCharge: {ex['target']}"
            if total + len(part) > VERIFY_BUDGET:
                break
            parts.append(part)
            total += len(part) + 2

        examples_section = "**Reference cases:**\n\n" + "\n\n".join(parts) if parts else ""

        return PROMPT_TEMPLATE.format(
            label_list=label_list,
            contrast_section="",
            examples_section=examples_section,
            input=query_text,
        )

    def _run_self_verification(self) -> None:
        """Use LLM to predict selected training examples, build confusion matrix."""
        if self._verified or len(self.examples) < 10:
            return

        self._rebuild_index()
        verify_indices = self._select_verify_indices()

        for idx in verify_indices:
            prompt = self._build_verify_prompt(idx)
            response = self.call_llm(prompt)
            prediction = extract_json_field(response, "final_answer")
            prediction = _normalize_answer(prediction, self._known_labels)

            truth = self.examples[idx]["target"]
            pred_labels = {s.strip() for s in prediction.split(";") if s.strip()}
            true_labels = {s.strip() for s in truth.split(";") if s.strip()}

            if pred_labels != true_labels:
                for true_l in true_labels:
                    for pred_l in pred_labels - true_labels:
                        self._confusion[true_l][pred_l] += 1

        self._verified = True

    def _get_confusable_labels(self, candidate_labels: set[str]) -> list[tuple[str, str, int]]:
        pairs = []
        for label in candidate_labels:
            if label in self._confusion:
                for wrong, count in self._confusion[label].items():
                    pairs.append((label, wrong, count))
            for truth, preds in self._confusion.items():
                if label in preds:
                    pairs.append((truth, label, preds[label]))
        pairs.sort(key=lambda x: -x[2])
        seen = set()
        unique = []
        for truth, wrong, count in pairs:
            key = tuple(sorted([truth, wrong]))
            if key not in seen:
                seen.add(key)
                unique.append((truth, wrong, count))
        return unique[:MAX_CONTRAST_PAIRS]

    def _build_contrast_section(self, confusable_pairs: list[tuple[str, str, int]], query_tokens: list[str]) -> tuple[str, set[int]]:
        if not confusable_pairs:
            return "", set()

        used_indices: set[int] = set()
        sections = []

        for label_a, label_b, count in confusable_pairs:
            examples_a = self._label_to_indices.get(label_a, [])
            examples_b = self._label_to_indices.get(label_b, [])
            if not examples_a or not examples_b:
                continue

            best_a = max(examples_a, key=lambda i: self._bm25_score(query_tokens, i))
            best_b = max(examples_b, key=lambda i: self._bm25_score(query_tokens, i))

            ex_a = self.examples[best_a]
            ex_b = self.examples[best_b]
            text_a = _truncate_sentence(ex_a.get("raw_question", ex_a["input"]), 200)
            text_b = _truncate_sentence(ex_b.get("raw_question", ex_b["input"]), 200)

            sections.append(
                f"⚠ '{label_a}' vs '{label_b}' (commonly confused):\n"
                f"  → {label_a}: {text_a}\n"
                f"  → {label_b}: {text_b}"
            )
            used_indices.add(best_a)
            used_indices.add(best_b)

        if sections:
            return "**Disambiguation notes:**\n" + "\n\n".join(sections), used_indices
        return "", set()

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        self._run_self_verification()
        self._rebuild_index()

        label_list = "、".join(sorted(self._known_labels)) if self._known_labels else "（no labels learned yet）"

        if not self.examples:
            prompt = PROMPT_TEMPLATE.format(
                label_list=label_list,
                contrast_section="",
                examples_section="",
                input=input,
            )
            response = self.call_llm(prompt)
            answer = extract_json_field(response, "final_answer")
            answer = _normalize_answer(answer, self._known_labels)
            return answer, {"full_response": response, "num_examples": 0}

        query_tokens = _tokenize(input)
        scores = [(i, self._bm25_score(query_tokens, i)) for i in range(len(self.examples))]
        scores.sort(key=lambda x: -x[1])

        top_labels: set[str] = set()
        for idx, _ in scores[:TOP_K_FOR_CONFUSION]:
            for label in self.examples[idx]["target"].split(";"):
                top_labels.add(label.strip())

        confusable = self._get_confusable_labels(top_labels)
        contrast_section, contrast_indices = self._build_contrast_section(confusable, query_tokens)

        overhead = len(label_list) + len(contrast_section) + 500
        example_budget = MAX_CHARS - overhead

        parts = []
        total = 0
        for idx, _ in scores:
            if idx in contrast_indices:
                continue
            ex = self.examples[idx]
            question = _truncate_sentence(ex.get("raw_question", ex["input"]))
            part = f"Case: {question}\nCharge: {ex['target']}"
            if total + len(part) > example_budget:
                break
            parts.append(part)
            total += len(part) + 2

        if parts:
            examples_section = "**Reference cases:**\n\n" + "\n\n".join(parts)
        else:
            examples_section = ""

        prompt = PROMPT_TEMPLATE.format(
            label_list=label_list,
            contrast_section=contrast_section,
            examples_section=examples_section,
            input=input,
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        answer = _normalize_answer(answer, self._known_labels)
        return answer, {
            "full_response": response,
            "num_examples": len(parts),
            "num_contrast_pairs": len(confusable),
            "confusion_pairs_total": sum(len(v) for v in self._confusion.values()),
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
            for label in r["ground_truth"].split(";"):
                self._known_labels.add(label.strip())

            if not r["was_correct"] and r.get("prediction"):
                pred_labels = {s.strip() for s in r["prediction"].split(";") if s.strip()}
                true_labels = {s.strip() for s in r["ground_truth"].split(";") if s.strip()}
                for true_l in true_labels:
                    for pred_l in pred_labels - true_labels:
                        self._confusion[true_l][pred_l] += 1

        self._index_dirty = True

    def get_state(self) -> str:
        confusion_serializable = {k: dict(v) for k, v in self._confusion.items()}
        return json.dumps({
            "examples": self.examples,
            "known_labels": sorted(self._known_labels),
            "confusion": confusion_serializable,
            "verified": self._verified,
        })

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._known_labels = set(data.get("known_labels", []))
        raw_confusion = data.get("confusion", {})
        self._confusion = defaultdict(lambda: defaultdict(int))
        for k, v in raw_confusion.items():
            for k2, count in v.items():
                self._confusion[k][k2] = count
        self._verified = data.get("verified", False)
        self._index_dirty = True
