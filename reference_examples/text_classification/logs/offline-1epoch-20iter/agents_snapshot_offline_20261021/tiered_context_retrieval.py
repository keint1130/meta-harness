"""Tiered Context Retrieval — 3-tier prompt architecture for sparse regime.

Instead of uniform truncated coverage (1 example per label at 300 chars),
uses a graduated evidence hierarchy:

Tier 1 (Anchors): Top 5 BM25-matched examples in FULL text, placed last
  in the prompt near the query to exploit recency bias. High-quality
  detailed signal for the most likely candidates.

Tier 2 (Support): One truncated (200-char) example per label for labels
  not covered by anchors. Provides broad label coverage for medium-
  probability labels.

Tier 3 (Roster): Compact list of ALL remaining label names with no
  examples. Ensures 100% label awareness for the long tail.

This architecture provides graduated evidence depth: detailed for likely
candidates, brief for medium-probability, name-only for the rest.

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

PROMPT_TIERED = """Solve the problem below using the reference information and examples.

{roster_section}{support_section}
**Most relevant examples (full text):**

{anchor_section}

**Problem:**
{input}

**Instructions:**
- The full-text examples above are the most similar to the problem
- The brief examples provide additional label coverage
- The label roster lists all other known categories
- Choose from any of the labels shown above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

MAX_CHARS = 30000
ANCHOR_COUNT = 5
SUPPORT_TRUNC = 200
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


class TieredContextRetrieval(MemorySystem):
    """Three-tier prompt architecture with graduated evidence depth."""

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

    def _predict_sparse(self, input_text: str, query_terms: set[str]) -> tuple[str, dict[str, Any]]:
        scored = []
        for i in range(len(self.examples)):
            sim = self._bm25_index.score(query_terms, i)
            scored.append((sim, i))
        scored.sort(reverse=True)

        # Tier 1: Top ANCHOR_COUNT examples in full text
        anchor_indices: list[int] = []
        anchor_labels: set[str] = set()
        anchor_chars = 0
        for _, i in scored:
            if len(anchor_indices) >= ANCHOR_COUNT:
                break
            ex = self.examples[i]
            raw_q = ex.get("raw_question", ex["input"])
            part_len = len(f"Q: {raw_q}\nA: {ex['target']}") + 2
            anchor_indices.append(i)
            anchor_labels.add(ex["target"])
            anchor_chars += part_len

        # Estimate roster size to reserve budget
        all_labels = set(self._label_set)
        max_roster_labels = len(all_labels) - len(anchor_labels)
        roster_budget = min(max_roster_labels * 30 + 100, 5000)

        support_budget = MAX_CHARS - anchor_chars - roster_budget

        # Tier 2: One truncated example per uncovered label
        support_labels: set[str] = set()
        support_items: list[tuple[int, str]] = []
        support_chars = 0

        for _, i in scored:
            if i in anchor_indices:
                continue
            ex = self.examples[i]
            label = ex["target"]
            if label in anchor_labels or label in support_labels:
                continue
            raw_q = ex.get("raw_question", ex["input"])
            display_q = _truncate(raw_q, SUPPORT_TRUNC)
            part_len = len(f"Q: {display_q}\nA: {label}") + 2
            if support_chars + part_len > support_budget:
                continue
            support_items.append((i, display_q))
            support_labels.add(label)
            support_chars += part_len

        # Tier 3: Remaining label names
        covered_labels = anchor_labels | support_labels
        uncovered_labels = sorted(all_labels - covered_labels)

        # Build prompt sections
        anchor_parts = []
        for i in anchor_indices:
            ex = self.examples[i]
            raw_q = ex.get("raw_question", ex["input"])
            anchor_parts.append(f"Q: {raw_q}\nA: {ex['target']}")
        anchor_section = "\n\n".join(anchor_parts)

        if support_items:
            support_items.reverse()
            support_parts = []
            for i, display_q in support_items:
                ex = self.examples[i]
                support_parts.append(f"Q: {display_q}\nA: {ex['target']}")
            support_section = "**Brief examples by category:**\n\n" + "\n\n".join(support_parts) + "\n\n"
        else:
            support_section = ""

        if uncovered_labels:
            roster_section = "**Other known labels:** " + ", ".join(uncovered_labels) + "\n\n"
        else:
            roster_section = ""

        prompt = PROMPT_TIERED.format(
            roster_section=roster_section,
            support_section=support_section,
            anchor_section=anchor_section,
            input=input_text,
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {
            "full_response": response,
            "num_anchors": len(anchor_indices),
            "num_support": len(support_items),
            "num_roster": len(uncovered_labels),
            "total_labels": len(all_labels),
            "strategy": "sparse_tiered_context",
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
