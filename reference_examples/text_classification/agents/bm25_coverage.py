"""BM25 retrieval with coverage-first selection and sentence-boundary truncation."""

import json
import math
from collections import defaultdict
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
TRUNC_CHARS = 300
SENTENCE_ENDS = set("。！？；.!?;\n")

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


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


class Bm25Coverage(MemorySystem):

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self._index_dirty = True
        self._tf_docs: list[dict[str, int]] = []
        self._doc_lens: list[int] = []
        self._df: dict[str, int] = {}
        self._idf: dict[str, float] = {}
        self._avgdl: float = 1.0
        self._label_to_indices: dict[str, list[int]] = defaultdict(list)

    def _rebuild_index(self) -> None:
        if not self._index_dirty:
            return
        n = len(self.examples)
        self._tf_docs = []
        self._doc_lens = []
        self._df = defaultdict(int)
        self._label_to_indices = defaultdict(list)

        for i, ex in enumerate(self.examples):
            text = ex.get("raw_question", ex["input"])
            tokens = _tokenize(text)
            self._doc_lens.append(len(tokens))
            tf: dict[str, int] = {}
            for t in tokens:
                tf[t] = tf.get(t, 0) + 1
            self._tf_docs.append(tf)
            for t in set(tokens):
                self._df[t] += 1
            for label in ex["target"].split(";"):
                self._label_to_indices[label.strip()].append(i)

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

    def _select_examples(self, query: str) -> list[dict[str, str]]:
        self._rebuild_index()
        if not self.examples:
            return []

        query_tokens = _tokenize(query)
        scores = [self._bm25_score(query_tokens, i) for i in range(len(self.examples))]

        # Coverage-first: best example per label
        selected_indices: list[int] = []
        selected_set: set[int] = set()
        label_best: dict[str, tuple[int, float]] = {}

        for i, ex in enumerate(self.examples):
            for label in ex["target"].split(";"):
                label = label.strip()
                if label not in label_best or scores[i] > label_best[label][1]:
                    label_best[label] = (i, scores[i])

        for label in sorted(label_best, key=lambda l: -label_best[l][1]):
            idx = label_best[label][0]
            if idx not in selected_set:
                selected_indices.append(idx)
                selected_set.add(idx)
        remaining = sorted(range(len(self.examples)), key=lambda i: -scores[i])
        for i in remaining:
            if i not in selected_set:
                selected_indices.append(i)
                selected_set.add(i)

        # Build prompt respecting char budget
        parts = []
        total = 0
        for idx in selected_indices:
            ex = self.examples[idx]
            question = _truncate_sentence(ex.get("raw_question", ex["input"]))
            part = f"Q: {question}\nA: {ex['target']}"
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
        return answer, {"full_response": response, "num_examples": len(parts)}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
        self._index_dirty = True

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples})

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._index_dirty = True
