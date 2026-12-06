"""Dual Strategy Coverage — ensemble of complementary retrieval strategies.

Makes two independent LLM predictions using fundamentally different retrieval
strategies in sparse regime, then resolves disagreements via BM25 neighbor
voting:

Strategy A (breadth): Coverage-first, 1 truncated example per label (~82%
label coverage). Good when the correct label is unusual or rare.

Strategy B (depth): BM25-ranked full-text examples with per-label cap of 3
(~40% label coverage but rich examples). Good when discrimination requires
detailed evidence from similar examples.

Different from self_consistency (iter 17) which used the SAME strategy with
different orderings. Here, each call sees qualitatively different context.

Different from ensemble_predict (iter 10) which used Jaccard+diversity vs
TF-IDF+cap — neither was coverage-based.

Dense regime uses single-call Jaccard+diversity (unchanged).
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

PROMPT_FOCUSED = """Solve the problem below based on the examples provided.

{label_hint}{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- The label distribution hint above shows likely categories for similar inputs
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

MAX_CHARS = 30000
TRUNC_CHARS = 300
MAX_PER_LABEL = 3
LABEL_HINT_K = 20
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


class DualStrategyCoverage(MemorySystem):
    """Ensemble of coverage (breadth) and BM25-ranked (depth) strategies."""

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self._set_cache: list[set[str]] = []
        self._bm25_index = BM25Index()
        self._label_set: set[str] = set()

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

    def _call_coverage_strategy(self, input_text: str, label_hint: str,
                                scored: list[tuple[float, int]]) -> str:
        """Strategy A: coverage-first with truncation (breadth)."""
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

        prompt = PROMPT_COVERAGE.format(
            label_hint=label_hint,
            examples_section=examples_section,
            input=input_text,
        )
        response = self.call_llm(prompt)
        return extract_json_field(response, "final_answer")

    def _call_depth_strategy(self, input_text: str, label_hint: str,
                             scored: list[tuple[float, int]]) -> str:
        """Strategy B: BM25-ranked full-text with per-label cap (depth)."""
        selected: list[tuple[float, int]] = []
        total_chars = 0
        per_label_count: Counter = Counter()

        for sim, i in scored:
            ex = self.examples[i]
            label = ex["target"]
            if per_label_count[label] >= MAX_PER_LABEL:
                continue
            raw_q = ex.get("raw_question", ex["input"])
            part_len = len(f"Q: {raw_q}\nA: {label}") + 2
            if total_chars + part_len > MAX_CHARS:
                continue
            selected.append((sim, i))
            total_chars += part_len
            per_label_count[label] += 1

        selected.reverse()

        parts = []
        for _, i in selected:
            ex = self.examples[i]
            raw_q = ex.get("raw_question", ex["input"])
            parts.append(f"Q: {raw_q}\nA: {ex['target']}")
        examples_section = "\n\n".join(parts)

        prompt = PROMPT_FOCUSED.format(
            label_hint=label_hint,
            examples_section=examples_section,
            input=input_text,
        )
        response = self.call_llm(prompt)
        return extract_json_field(response, "final_answer")

    def _predict_sparse(self, input_text: str, query_terms: set[str]) -> tuple[str, dict[str, Any]]:
        scored = []
        for i in range(len(self.examples)):
            sim = self._bm25_index.score(query_terms, i)
            scored.append((sim, i))
        scored.sort(reverse=True)

        label_hint = self._build_label_hint(scored)

        # Strategy A: coverage (breadth)
        answer_coverage = self._call_coverage_strategy(input_text, label_hint, scored)

        # Strategy B: BM25-ranked full-text (depth)
        answer_depth = self._call_depth_strategy(input_text, label_hint, scored)

        if answer_coverage == answer_depth:
            return answer_coverage, {
                "full_response": "",
                "strategy": "sparse_dual_agree",
                "answer_coverage": answer_coverage,
                "answer_depth": answer_depth,
            }

        # Disagreement resolution: BM25 neighbor voting
        label_votes = Counter()
        for _, i in scored[:LABEL_HINT_K]:
            label_votes[self.examples[i]["target"]] += 1

        vote_coverage = label_votes.get(answer_coverage, 0)
        vote_depth = label_votes.get(answer_depth, 0)

        if vote_coverage >= vote_depth:
            final = answer_coverage
            chosen = "coverage"
        else:
            final = answer_depth
            chosen = "depth"

        return final, {
            "full_response": "",
            "strategy": "sparse_dual_disagree",
            "answer_coverage": answer_coverage,
            "answer_depth": answer_depth,
            "vote_coverage": vote_coverage,
            "vote_depth": vote_depth,
            "chosen": chosen,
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

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, indent=2)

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
