"""BM25 coverage retrieval with classification-framed prompt and label normalization.

Uses the same BM25 + coverage-first retrieval as bm25_coverage, but changes the
prompt to explicitly instruct exact label matching, and normalizes the extracted
answer by stripping common suffixes before returning.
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

PROMPT_TEMPLATE = """You are classifying cases. Study the labeled examples below, then classify the new case.

{examples_section}

**New case to classify:**
{input}

**Rules:**
- Your answer MUST use the EXACT same label text as shown in the examples above
- Do NOT add any suffix or modify the label wording
- If multiple labels apply, separate them with semicolons
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[label(s) exactly as shown in examples]"}}"""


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
    """Normalize extracted answer by matching against known labels."""
    parts = []
    for segment in answer.split(";"):
        segment = segment.strip()
        if not segment:
            continue
        # Strip common format artifacts
        for prefix in ["[罪名]", "[答案]"]:
            if segment.startswith(prefix):
                segment = segment[len(prefix):]
        for suffix in ["<eoa>", "</eoa>"]:
            if segment.endswith(suffix):
                segment = segment[: -len(suffix)]
        segment = segment.strip()
        if not segment:
            continue
        # Try exact match first
        if segment in known_labels:
            parts.append(segment)
            continue
        # Try stripping trailing 罪
        if segment.endswith("罪") and segment[:-1] in known_labels:
            parts.append(segment[:-1])
            continue
        # Keep as-is if no match
        parts.append(segment)
    return ";".join(parts)


class ExactLabelCoverage(MemorySystem):

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self._known_labels: set[str] = set()
        self._index_dirty = True
        self._tf_docs: list[dict[str, int]] = []
        self._doc_lens: list[int] = []
        self._df: dict[str, int] = {}
        self._idf: dict[str, float] = {}
        self._avgdl: float = 1.0

    def _rebuild_index(self) -> None:
        if not self._index_dirty:
            return
        n = len(self.examples)
        self._tf_docs = []
        self._doc_lens = []
        self._df = defaultdict(int)

        for ex in self.examples:
            text = ex.get("raw_question", ex["input"])
            tokens = _tokenize(text)
            self._doc_lens.append(len(tokens))
            tf: dict[str, int] = {}
            for t in tokens:
                tf[t] = tf.get(t, 0) + 1
            self._tf_docs.append(tf)
            for t in set(tokens):
                self._df[t] += 1

        self._avgdl = sum(self._doc_lens) / n if n else 1.0
        self._idf = {}
        for t, freq in self._df.items():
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

    def _select_examples(self, query: str) -> list[str]:
        self._rebuild_index()
        if not self.examples:
            return []

        query_tokens = _tokenize(query)
        scores = [self._bm25_score(query_tokens, i) for i in range(len(self.examples))]

        # Coverage-first: best example per label
        label_best: dict[str, tuple[int, float]] = {}
        for i, ex in enumerate(self.examples):
            for label in ex["target"].split(";"):
                label = label.strip()
                if label not in label_best or scores[i] > label_best[label][1]:
                    label_best[label] = (i, scores[i])

        selected_indices: list[int] = []
        selected_set: set[int] = set()
        for label in sorted(label_best, key=lambda l: -label_best[l][1]):
            idx = label_best[label][0]
            if idx not in selected_set:
                selected_indices.append(idx)
                selected_set.add(idx)

        # Fill remaining budget
        for i in sorted(range(len(self.examples)), key=lambda i: -scores[i]):
            if i not in selected_set:
                selected_indices.append(i)
                selected_set.add(i)

        parts = []
        total = 0
        for idx in selected_indices:
            ex = self.examples[idx]
            question = _truncate_sentence(ex.get("raw_question", ex["input"]))
            part = f"Case: {question}\nLabel: {ex['target']}"
            if total + len(part) > MAX_CHARS:
                break
            parts.append(part)
            total += len(part) + 2
        return parts

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        parts = self._select_examples(input)
        examples_section = "\n\n".join(parts)
        prompt = PROMPT_TEMPLATE.format(examples_section=examples_section, input=input)
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        answer = _normalize_answer(answer, self._known_labels)
        return answer, {"full_response": response, "num_examples": len(parts)}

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
        return json.dumps(
            {"examples": self.examples, "known_labels": sorted(self._known_labels)}
        )

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._known_labels = set(data.get("known_labels", []))
        self._index_dirty = True
