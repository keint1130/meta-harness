"""Coverage-truncation BM25: fit 1 truncated example per label for full label coverage.

Architecture: single-pass coverage-first selection where each label gets exactly
one representative example, truncated to 200 chars. BM25 ranks which example is
chosen per label (most query-relevant). Remaining budget goes to full-text
similarity examples. Label hint from top-20 BM25 neighbors guides the model.

Prototype shows 100% label coverage (143/143) vs 45% with full text in 28K budget.
"""

import hashlib
import json
import math
import re
from collections import Counter
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{label_hint}{examples_section}

**Problem:**
{input}

**Instructions:**
- The label distribution hint above shows likely categories for similar inputs
- Use the examples above as reference for how to answer
- Choose from the labels shown in the examples when possible
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

MAX_CHARS = 30000
TRUNC_CHARS = 200
LABEL_HINT_K = 20
BM25_K1 = 1.5
BM25_B = 0.75


def _seed_for_input(input_text: str) -> int:
    return int.from_bytes(hashlib.sha256(input_text.encode()).digest()[:8], "big")


def _parse_labels(target: str) -> set[str]:
    target = target.replace("；", ";")
    return {c.strip() for c in target.split(";") if c.strip()}


def _tokenize(text: str) -> Counter:
    words = re.findall(r"[a-zA-Z0-9]+", text.lower())
    chinese = re.findall(r"[一-鿿]", text)
    bigrams = [chinese[i] + chinese[i + 1] for i in range(len(chinese) - 1)]
    tf: Counter = Counter(words)
    tf.update(chinese)
    tf.update(bigrams)
    return tf


def _tokenize_set(text: str) -> set[str]:
    return set(_tokenize(text).keys())


def _truncate(text: str, max_len: int) -> str:
    if len(text) <= max_len:
        return text
    cut = text[:max_len]
    for sep in ("\n", "。", ".", "；", "，", ",", " "):
        last = cut.rfind(sep)
        if last > max_len * 0.5:
            return cut[: last + 1].rstrip()
    return cut


class _BM25Index:
    def __init__(self, k1: float = BM25_K1, b: float = BM25_B):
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

    def score(self, query_terms: set[str], doc_idx: int) -> float:
        doc_tf = self.doc_tfs[doc_idx]
        doc_len = self.doc_lengths[doc_idx]
        avg = self.avgdl
        s = 0.0
        for term in query_terms:
            if term not in doc_tf:
                continue
            tf = doc_tf[term]
            df = self.doc_freqs.get(term, 0)
            if df == 0:
                continue
            idf = math.log(1.0 + (self.num_docs - df + 0.5) / (df + 0.5))
            numerator = tf * (self.k1 + 1)
            denominator = tf + self.k1 * (1 - self.b + self.b * doc_len / avg)
            s += idf * numerator / denominator
        return s


class CoverageTruncBm25(MemorySystem):
    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self._bm25 = _BM25Index()
        self._label_set: set[str] = set()

    def _rebuild_index(self):
        self._bm25 = _BM25Index()
        self._label_set = set()
        for ex in self.examples:
            self._label_set.add(ex["target"])
            raw_q = ex.get("raw_question", ex["input"])
            self._bm25.add_document(_tokenize(raw_q))

    def _build_label_hint(self, scored: list[tuple[float, int]]) -> str:
        k = min(LABEL_HINT_K, len(scored))
        if k == 0:
            return ""
        label_votes: Counter = Counter()
        for _, i in scored[:k]:
            label_votes[self.examples[i]["target"]] += 1
        if not label_votes:
            return ""
        lines = ["**Labels most frequently seen for similar inputs:**"]
        for label, count in label_votes.most_common(10):
            lines.append(f"- {label} ({count}x)")
        return "\n".join(lines) + "\n\n"

    def _select_examples(self, query_text: str) -> tuple[str, str]:
        if not self.examples:
            return "", ""

        query_terms = _tokenize_set(query_text)

        scored = []
        for i in range(len(self.examples)):
            sim = self._bm25.score(query_terms, i)
            scored.append((sim, i))
        scored.sort(reverse=True)

        label_hint = self._build_label_hint(scored)

        # Phase 1: Coverage — pick best BM25-ranked example per label, truncated
        seen_labels: set[str] = set()
        coverage_selected: list[tuple[float, int]] = []
        total_chars = 0
        budget = MAX_CHARS - len(label_hint) - 200

        for sim, i in scored:
            ex = self.examples[i]
            label = ex["target"]
            if label in seen_labels:
                continue
            raw_q = ex.get("raw_question", ex["input"])
            display_q = _truncate(raw_q, TRUNC_CHARS)
            part_len = len(f"Q: {display_q}\nA: {label}") + 2
            if total_chars + part_len > budget:
                continue
            coverage_selected.append((sim, i))
            total_chars += part_len
            seen_labels.add(label)

        # Phase 2: Fill remaining budget with full-text similarity examples
        used_indices = {i for _, i in coverage_selected}
        similarity_selected: list[tuple[float, int]] = []
        for sim, i in scored:
            if i in used_indices:
                continue
            ex = self.examples[i]
            raw_q = ex.get("raw_question", ex["input"])
            part_len = len(f"Q: {raw_q}\nA: {ex['target']}") + 2
            if total_chars + part_len > budget:
                continue
            similarity_selected.append((sim, i))
            used_indices.add(i)
            total_chars += part_len

        # Build examples section: coverage (low-to-high sim) then similarity (low-to-high sim)
        # Placing most relevant examples last, near the query
        coverage_selected.reverse()
        similarity_selected.reverse()

        parts = []
        for _, i in coverage_selected:
            ex = self.examples[i]
            raw_q = ex.get("raw_question", ex["input"])
            display_q = _truncate(raw_q, TRUNC_CHARS)
            parts.append(f"Q: {display_q}\nA: {ex['target']}")

        for _, i in similarity_selected:
            ex = self.examples[i]
            raw_q = ex.get("raw_question", ex["input"])
            parts.append(f"Q: {raw_q}\nA: {ex['target']}")

        return label_hint, "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        label_hint, examples_section = self._select_examples(input)
        prompt = PROMPT_TEMPLATE.format(
            label_hint=label_hint,
            examples_section=examples_section,
            input=input,
        )

        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")

        return answer, {
            "full_response": response,
            "num_examples": len(self.examples),
            "num_labels": len(self._label_set),
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
        self._rebuild_index()

    def get_context_length(self) -> int:
        if not self.examples:
            return 0
        dummy = self.examples[0].get("raw_question", self.examples[0]["input"])
        label_hint, examples_section = self._select_examples(dummy)
        return len(label_hint) + len(examples_section)

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, indent=2)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._rebuild_index()
