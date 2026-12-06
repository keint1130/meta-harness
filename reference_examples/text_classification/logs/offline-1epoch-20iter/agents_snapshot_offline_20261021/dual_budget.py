"""Dual-Budget Retrieval — non-uniform context allocation by relevance rank.

Splits the context budget into two tiers:
1. Anchor examples (most similar to query): shown in full text for detailed signal
2. Coverage examples (remaining labels): truncated to key sentences for broad
   label coverage

This addresses the coverage problem on high-cardinality tasks (e.g., 143 labels
but only 59 full examples fit) by fitting ALL labels via truncation while
preserving full detail for the most relevant examples.
"""

import json
import math
import re
from collections import Counter
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

**Most relevant examples (detailed):**
{anchor_section}

**Additional reference examples:**
{coverage_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

PROMPT_TEMPLATE_ANCHORS_ONLY = """Solve the problem below based on the examples provided.

{anchor_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

MAX_CHARS = 30000
MAX_ANCHORS = 10
ANCHOR_BUDGET_FRAC = 0.4
TRUNCATE_LEN = 120


def _tokenize(text: str) -> set[str]:
    tokens = set(re.findall(r"[a-zA-Z0-9]+", text.lower()))
    chinese = re.findall(r"[一-鿿]", text)
    tokens.update(chinese)
    for i in range(len(chinese) - 1):
        tokens.add(chinese[i] + chinese[i + 1])
    return tokens


def _truncate(text: str, max_chars: int = TRUNCATE_LEN) -> str:
    if len(text) <= max_chars:
        return text
    for sep in [". ", "。", "，", ", ", "; ", "\n"]:
        idx = text.rfind(sep, 0, max_chars)
        if idx > max_chars // 3:
            return text[: idx + len(sep)] + "..."
    return text[:max_chars] + "..."


class TFIDFIndex:
    __slots__ = ("doc_freqs", "num_docs")

    def __init__(self) -> None:
        self.doc_freqs: Counter = Counter()
        self.num_docs: int = 0

    def add_document(self, tokens: set[str]) -> None:
        self.num_docs += 1
        for t in tokens:
            self.doc_freqs[t] += 1

    def idf(self, term: str) -> float:
        df = self.doc_freqs.get(term, 0)
        if df == 0:
            return 0.0
        return math.log(1.0 + self.num_docs / df)

    def tfidf_vector(self, tokens: set[str]) -> dict[str, float]:
        return {t: self.idf(t) for t in tokens if self.doc_freqs.get(t, 0) > 0}

    def cosine_similarity(self, vec_a: dict[str, float], vec_b: dict[str, float]) -> float:
        common = vec_a.keys() & vec_b.keys()
        if not common:
            return 0.0
        dot = sum(vec_a[k] * vec_b[k] for k in common)
        norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
        norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        return dot / (norm_a * norm_b)


class DualBudget(MemorySystem):
    """Few-shot memory with dual-tier context allocation."""

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self._token_cache: list[set[str]] = []
        self._tfidf_index = TFIDFIndex()
        self._vec_cache: list[dict[str, float]] = []

    def _rebuild_vectors(self) -> None:
        self._vec_cache = [
            self._tfidf_index.tfidf_vector(tokens) for tokens in self._token_cache
        ]

    def _select_examples(
        self, query_tokens: set[str]
    ) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
        if not self.examples:
            return [], []

        query_vec = self._tfidf_index.tfidf_vector(query_tokens)

        scored = []
        for i in range(len(self.examples)):
            sim = self._tfidf_index.cosine_similarity(query_vec, self._vec_cache[i])
            scored.append((sim, i))
        scored.sort(reverse=True)

        all_labels = set(ex["target"] for ex in self.examples)
        anchor_budget = int(MAX_CHARS * ANCHOR_BUDGET_FRAC)

        # Tier 1: Anchor examples — full text, most similar, label-diverse first
        anchor_indices: set[int] = set()
        anchor_chars = 0
        anchor_labels: set[str] = set()

        for sim, i in scored:
            if len(anchor_indices) >= MAX_ANCHORS:
                break
            ex = self.examples[i]
            label = ex["target"]
            if label in anchor_labels:
                continue
            raw_q = ex.get("raw_question", ex["input"])
            part_len = len(f"Q: {raw_q}\nA: {label}") + 2
            if anchor_chars + part_len > anchor_budget:
                continue
            anchor_indices.add(i)
            anchor_chars += part_len
            anchor_labels.add(label)

        for sim, i in scored:
            if len(anchor_indices) >= MAX_ANCHORS:
                break
            if i in anchor_indices:
                continue
            ex = self.examples[i]
            raw_q = ex.get("raw_question", ex["input"])
            part_len = len(f"Q: {raw_q}\nA: {ex['target']}") + 2
            if anchor_chars + part_len > anchor_budget:
                continue
            anchor_indices.add(i)
            anchor_chars += part_len
            anchor_labels.add(ex["target"])

        # Tier 2: Coverage examples — truncated, label-diverse first
        coverage_budget = MAX_CHARS - anchor_chars
        coverage_indices: set[int] = set()
        coverage_chars = 0
        covered_labels = set(anchor_labels)

        for sim, i in scored:
            if i in anchor_indices:
                continue
            ex = self.examples[i]
            label = ex["target"]
            if label in covered_labels:
                continue
            raw_q = ex.get("raw_question", ex["input"])
            trunc_q = _truncate(raw_q)
            part_len = len(f"Q: {trunc_q}\nA: {label}") + 2
            if coverage_chars + part_len > coverage_budget:
                continue
            coverage_indices.add(i)
            coverage_chars += part_len
            covered_labels.add(label)

        for sim, i in scored:
            if i in anchor_indices or i in coverage_indices:
                continue
            ex = self.examples[i]
            raw_q = ex.get("raw_question", ex["input"])
            trunc_q = _truncate(raw_q)
            part_len = len(f"Q: {trunc_q}\nA: {ex['target']}") + 2
            if coverage_chars + part_len > coverage_budget:
                continue
            coverage_indices.add(i)
            coverage_chars += part_len

        anchors = []
        for sim, i in scored:
            if i in anchor_indices:
                anchors.append(self.examples[i])

        coverages = []
        for sim, i in scored:
            if i in coverage_indices:
                coverages.append(self.examples[i])

        return anchors, coverages

    def predict(self, input_text: str) -> tuple[str, dict[str, Any]]:
        query_tokens = _tokenize(input_text)
        anchors, coverages = self._select_examples(query_tokens)

        anchor_parts = []
        for ex in anchors:
            raw_q = ex.get("raw_question", ex["input"])
            anchor_parts.append(f"Q: {raw_q}\nA: {ex['target']}")
        anchor_section = "\n\n".join(anchor_parts)

        if coverages:
            coverage_parts = []
            for ex in coverages:
                raw_q = ex.get("raw_question", ex["input"])
                trunc_q = _truncate(raw_q)
                coverage_parts.append(f"Q: {trunc_q}\nA: {ex['target']}")
            coverage_section = "\n\n".join(coverage_parts)

            prompt = PROMPT_TEMPLATE.format(
                anchor_section=anchor_section,
                coverage_section=coverage_section,
                input=input_text,
            )
        else:
            prompt = PROMPT_TEMPLATE_ANCHORS_ONLY.format(
                anchor_section=anchor_section,
                input=input_text,
            )

        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {
            "full_response": response,
            "num_examples": len(self.examples),
            "num_anchors": len(anchors),
            "num_coverage": len(coverages),
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
            raw_q = ex.get("raw_question", ex["input"])
            tokens = _tokenize(raw_q)
            self._token_cache.append(tokens)
            self._tfidf_index.add_document(tokens)
        self._rebuild_vectors()

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, indent=2)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._token_cache = [
            _tokenize(ex.get("raw_question", ex["input"])) for ex in self.examples
        ]
        self._tfidf_index = TFIDFIndex()
        for tokens in self._token_cache:
            self._tfidf_index.add_document(tokens)
        self._rebuild_vectors()
