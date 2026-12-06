"""Min-rank fusion coverage — fuse label-name and example-level BM25 rankings.

For each label, take the BETTER rank from two independent rankings:
1. Example-level BM25: rank labels by best example's BM25 score to query
2. Label-name BM25: rank labels by BM25 match of label name to query

Then use the fused label ordering for coverage-first selection.

Prototype shows 71% top-10 label recall vs 65.5% (label-first) and 31.5%
(standard BM25) on LawBench — best coverage by combining both signals.
When label-name matching fails (obscure names), example-level provides fallback.
When example matching fails (boilerplate text), label-name provides rescue.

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

PROMPT_COVERAGE = """Solve the problem below based on the examples provided.

{label_hint}{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- The label distribution hint above shows likely categories for similar inputs
- Choose from the labels shown in the examples when possible
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

MAX_CHARS = 30000
TRUNC_CHARS = 300
LABEL_HINT_K = 10
DENSITY_THRESHOLD = 3.0
BM25_K1 = 1.5
BM25_B = 0.75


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


class MinRankFuse(MemorySystem):
    """Min-rank fusion of label-name and example-level BM25 for coverage selection."""

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self._set_cache: list[set[str]] = []
        self._bm25_example_index = BM25Index()
        self._label_set: set[str] = set()
        self._label_list: list[str] = []
        self._bm25_label_index = BM25Index()
        self._label_to_idx: dict[str, int] = {}
        self._label_to_example_indices: dict[str, list[int]] = {}

    def _rebuild_label_index(self) -> None:
        self._label_list = sorted(self._label_set)
        self._label_to_idx = {lbl: i for i, lbl in enumerate(self._label_list)}
        self._bm25_label_index = BM25Index()
        for lbl in self._label_list:
            self._bm25_label_index.add_document(_tokenize_counter(lbl))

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

    def _build_label_hint(self, query_terms: set[str]) -> str:
        if not self._label_list:
            return ""
        scored = []
        for li, lbl in enumerate(self._label_list):
            s = self._bm25_label_index.score(query_terms, li)
            if s > 0:
                scored.append((s, lbl))
        scored.sort(reverse=True)
        if not scored:
            return ""
        lines = ["**Most likely categories based on input terms:**"]
        for _, label in scored[:LABEL_HINT_K]:
            lines.append(f"- {label}")
        return "\n".join(lines) + "\n\n"

    def _predict_sparse(self, input_text: str, query_terms: set[str]) -> tuple[str, dict[str, Any]]:
        label_hint = self._build_label_hint(query_terms)

        # Score examples by example-level BM25
        ex_scores: dict[int, float] = {}
        for i in range(len(self.examples)):
            ex_scores[i] = self._bm25_example_index.score(query_terms, i)

        # Ranking 1: labels by best example's BM25 score
        ex_label_scores: dict[str, float] = {}
        for label, indices in self._label_to_example_indices.items():
            ex_label_scores[label] = max(ex_scores[i] for i in indices)
        ex_label_ranked = sorted(ex_label_scores, key=lambda l: ex_label_scores[l], reverse=True)
        ex_label_rank = {lbl: r for r, lbl in enumerate(ex_label_ranked)}

        # Ranking 2: labels by label-name BM25 score
        lbl_name_scores: list[tuple[float, str]] = []
        for li, lbl in enumerate(self._label_list):
            s = self._bm25_label_index.score(query_terms, li)
            lbl_name_scores.append((s, lbl))
        lbl_name_scores.sort(reverse=True)
        lbl_name_rank = {lbl: r for r, (_, lbl) in enumerate(lbl_name_scores)}

        # Min-rank fusion: each label gets the better (lower) rank from either method
        fused: dict[str, int] = {}
        for label in self._label_set:
            r_ex = ex_label_rank.get(label, len(self._label_set))
            r_lbl = lbl_name_rank.get(label, len(self._label_list))
            fused[label] = min(r_ex, r_lbl)
        fused_order = sorted(fused, key=lambda l: fused[l])

        # Coverage-first: iterate fused label order, pick best example per label
        selected: list[tuple[int, int]] = []
        total_chars = 0

        for rank, label in enumerate(fused_order):
            indices = self._label_to_example_indices.get(label, [])
            if not indices:
                continue
            best_idx = max(indices, key=lambda i: ex_scores[i])
            ex = self.examples[best_idx]
            raw_q = ex.get("raw_question", ex["input"])
            display_q = _truncate(raw_q, TRUNC_CHARS)
            part_len = len(f"Q: {display_q}\nA: {label}") + 2
            if total_chars + part_len > MAX_CHARS:
                continue
            selected.append((rank, best_idx))
            total_chars += part_len

        selected.reverse()

        parts = []
        for _, i in selected:
            ex = self.examples[i]
            raw_q = ex.get("raw_question", ex["input"])
            display_q = _truncate(raw_q, TRUNC_CHARS)
            parts.append(f"Q: {display_q}\nA: {ex['target']}")
        examples_section = "\n\n".join(parts)

        prompt = PROMPT_COVERAGE.format(
            label_hint=label_hint,
            examples_section=examples_section,
            input=input_text,
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {
            "full_response": response,
            "num_selected": len(selected),
            "num_labels_covered": len(selected),
            "strategy": "sparse_min_rank_fuse",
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
        labels_changed = False
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            idx = len(self.examples)
            self.examples.append(ex)
            raw_q = ex.get("raw_question", ex["input"])
            self._set_cache.append(_tokenize_set(raw_q))
            self._bm25_example_index.add_document(_tokenize_counter(raw_q))
            self._label_to_example_indices.setdefault(ex["target"], []).append(idx)
            if ex["target"] not in self._label_set:
                self._label_set.add(ex["target"])
                labels_changed = True
        if labels_changed:
            self._rebuild_label_index()

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, indent=2)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._set_cache = [
            _tokenize_set(ex.get("raw_question", ex["input"])) for ex in self.examples
        ]
        self._label_set = set(ex["target"] for ex in self.examples)
        self._bm25_example_index = BM25Index()
        self._label_to_example_indices = {}
        for i, ex in enumerate(self.examples):
            raw_q = ex.get("raw_question", ex["input"])
            self._bm25_example_index.add_document(_tokenize_counter(raw_q))
            self._label_to_example_indices.setdefault(ex["target"], []).append(i)
        self._rebuild_label_index()
