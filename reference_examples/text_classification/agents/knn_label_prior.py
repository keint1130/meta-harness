"""K-NN label voting prior for classification.

Uses BM25 nearest-neighbor voting to compute a statistical prior over labels,
then injects this as a "likely candidates" section in the prompt. The full
label vocabulary is preserved (no filtering), but the model receives an
additional signal: which labels are most common among similar training examples.

The label list is also reordered by BM25-relevance (most voted labels first)
to leverage primacy effects in LLM attention.

Key mechanism: BM25 k-NN label voting provides a soft statistical prior
without restricting the label space (unlike query_label_filter which removed
labels and catastrophically failed).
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
KNN_WINDOW = 30
NUM_CANDIDATES = 8

PROMPT_TEMPLATE = """You are classifying criminal cases.

**All possible charges (罪名), ordered by relevance to this case:**
{label_list}

**Most likely charges based on similar cases:**
{candidates_section}

{examples_section}

**New case to classify:**
{input}

**Rules:**
- Your answer MUST use EXACT charge names from the list above
- If multiple charges apply, separate them with semicolons
- The "most likely" suggestions are a statistical hint — verify against the case facts
- Any charge from the full list is valid, not just the suggested ones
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


class KnnLabelPrior(MemorySystem):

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

    def _compute_label_votes(
        self, query_tokens: list[str]
    ) -> list[tuple[str, float]]:
        scores = [
            (i, self._bm25_score(query_tokens, i))
            for i in range(len(self.examples))
        ]
        scores.sort(key=lambda x: -x[1])

        label_scores: dict[str, float] = defaultdict(float)
        label_counts: dict[str, int] = defaultdict(int)
        for idx, sc in scores[:KNN_WINDOW]:
            for label in self.examples[idx]["target"].split(";"):
                label = label.strip()
                label_scores[label] += sc
                label_counts[label] += 1

        label_freq = {
            label: len(indices)
            for label, indices in self._label_to_indices.items()
        }
        normalized: list[tuple[str, float]] = []
        for label, total_sc in label_scores.items():
            freq = max(label_freq.get(label, 1), 1)
            normalized.append((label, total_sc / math.sqrt(freq)))
        normalized.sort(key=lambda x: -x[1])
        return normalized

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        self._rebuild_index()

        if not self.examples:
            label_list = (
                "、".join(sorted(self._known_labels))
                if self._known_labels
                else "（no labels learned yet）"
            )
            prompt = PROMPT_TEMPLATE.format(
                label_list=label_list,
                candidates_section="（no data yet）",
                examples_section="",
                input=input,
            )
            response = self.call_llm(prompt)
            answer = extract_json_field(response, "final_answer")
            answer = _normalize_answer(answer, self._known_labels)
            return answer, {"full_response": response, "num_examples": 0}

        query_tokens = _tokenize(input)
        voted = self._compute_label_votes(query_tokens)
        top_voted = set(l for l, _ in voted[:NUM_CANDIDATES])

        top_labels_ordered = [l for l, _ in voted if l in self._known_labels]
        remaining = [
            l for l in sorted(self._known_labels) if l not in top_labels_ordered
        ]
        ordered_labels = top_labels_ordered + remaining
        label_list = "、".join(ordered_labels)

        candidate_lines = []
        for label, score in voted[:NUM_CANDIDATES]:
            candidate_lines.append(f"  - {label}")
        candidates_section = "\n".join(candidate_lines)

        scores = [
            (i, self._bm25_score(query_tokens, i))
            for i in range(len(self.examples))
        ]
        scores.sort(key=lambda x: -x[1])

        overhead = len(label_list) + len(candidates_section) + 700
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

        if parts:
            examples_section = "**Reference cases:**\n\n" + "\n\n".join(parts)
        else:
            examples_section = ""

        prompt = PROMPT_TEMPLATE.format(
            label_list=label_list,
            candidates_section=candidates_section,
            examples_section=examples_section,
            input=input,
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        answer = _normalize_answer(answer, self._known_labels)
        return answer, {
            "full_response": response,
            "num_examples": len(parts),
            "num_candidates_suggested": NUM_CANDIDATES,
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
