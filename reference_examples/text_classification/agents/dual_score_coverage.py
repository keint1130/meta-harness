"""Dual-score retrieval: fuses BM25 and character Jaccard for coverage-first selection.

Uses two complementary similarity metrics — BM25 (term-weighted, IDF-aware) and
character-level Jaccard (pure surface overlap) — then fuses their rankings via
reciprocal rank fusion to select the best example per label.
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
RRF_K = 60  # reciprocal rank fusion constant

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


def _char_set(text: str) -> set[str]:
    return {ch for ch in text if "一" <= ch <= "鿿" or ch.isalnum()}


def _truncate_sentence(text: str, limit: int = TRUNC_CHARS) -> str:
    if len(text) <= limit:
        return text
    for i in range(limit, max(limit - 80, 0), -1):
        if text[i] in SENTENCE_ENDS:
            return text[: i + 1]
    return text[:limit]


class DualScoreCoverage(MemorySystem):

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self._index_dirty = True
        # BM25 state
        self._tf_docs: list[dict[str, int]] = []
        self._doc_lens: list[int] = []
        self._idf: dict[str, float] = {}
        self._avgdl: float = 1.0
        # Jaccard state
        self._doc_charsets: list[set[str]] = []

    def _rebuild_index(self) -> None:
        if not self._index_dirty:
            return
        n = len(self.examples)
        self._tf_docs = []
        self._doc_lens = []
        self._doc_charsets = []
        df: dict[str, int] = defaultdict(int)

        for ex in self.examples:
            text = ex.get("raw_question", ex["input"])
            tokens = _tokenize(text)
            self._doc_lens.append(len(tokens))
            tf: dict[str, int] = {}
            for t in tokens:
                tf[t] = tf.get(t, 0) + 1
            self._tf_docs.append(tf)
            for t in set(tokens):
                df[t] += 1
            self._doc_charsets.append(_char_set(text))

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

    def _jaccard_score(self, query_chars: set[str], doc_idx: int) -> float:
        doc_chars = self._doc_charsets[doc_idx]
        intersection = len(query_chars & doc_chars)
        union = len(query_chars | doc_chars)
        return intersection / union if union else 0.0

    def _fused_ranking(self, query: str) -> list[int]:
        """Return example indices sorted by reciprocal rank fusion of BM25 + Jaccard."""
        n = len(self.examples)
        query_tokens = _tokenize(query)
        query_chars = _char_set(query)

        bm25_scores = [self._bm25_score(query_tokens, i) for i in range(n)]
        jaccard_scores = [self._jaccard_score(query_chars, i) for i in range(n)]

        bm25_rank = sorted(range(n), key=lambda i: -bm25_scores[i])
        jaccard_rank = sorted(range(n), key=lambda i: -jaccard_scores[i])

        bm25_rank_map = {idx: rank for rank, idx in enumerate(bm25_rank)}
        jaccard_rank_map = {idx: rank for rank, idx in enumerate(jaccard_rank)}

        rrf_scores = []
        for i in range(n):
            rrf = 1.0 / (RRF_K + bm25_rank_map[i]) + 1.0 / (
                RRF_K + jaccard_rank_map[i]
            )
            rrf_scores.append((i, rrf))

        rrf_scores.sort(key=lambda x: -x[1])
        return [idx for idx, _ in rrf_scores]

    def _select_examples(self, query: str) -> list[str]:
        self._rebuild_index()
        if not self.examples:
            return []

        ranked = self._fused_ranking(query)

        # Build per-label best (by fused rank position)
        label_best: dict[str, int] = {}
        for rank_pos, idx in enumerate(ranked):
            for label in self.examples[idx]["target"].split(";"):
                label = label.strip()
                if label not in label_best:
                    label_best[label] = idx

        # Coverage-first ordering: labels sorted by their best example's rank
        selected_indices: list[int] = []
        selected_set: set[int] = set()
        rank_of_idx = {idx: pos for pos, idx in enumerate(ranked)}
        for label in sorted(label_best, key=lambda l: rank_of_idx[label_best[l]]):
            idx = label_best[label]
            if idx not in selected_set:
                selected_indices.append(idx)
                selected_set.add(idx)

        # Fill with remaining by fused rank
        for idx in ranked:
            if idx not in selected_set:
                selected_indices.append(idx)
                selected_set.add(idx)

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
