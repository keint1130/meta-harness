"""Adaptive Coverage — strategy selection based on detected label density.

Detects whether the task has dense labels (many examples per label, like
medical symptoms → disease) or sparse labels (few examples per label,
like legal cases → crime types). Adapts the entire retrieval and display
strategy accordingly:

Dense regime (examples_per_label > 4): truncate examples to 200 chars to
maximize label coverage — more important to show all possible labels than
detailed examples when label recall is the bottleneck.

Sparse regime (examples_per_label <= 4): use full-text examples with ILF
weighting, reverse ordering, and label hint — when most labels have only
1-2 examples, full detail and discriminative retrieval matter more than
coverage.

This combines the best of compact_retrieval (S2D winner at 88%) and
focused_similarity+ILF (LawBench best at 40%) into one adaptive system.
"""

import json
import math
import re
from collections import Counter, defaultdict
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

PROMPT_FULL = """Solve the problem below based on the examples provided.

{label_hint}{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- The label distribution hint above shows likely categories for similar inputs
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

PROMPT_COMPACT = """Solve the problem below based on the examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

MAX_CHARS = 30000
MAX_PER_LABEL_FULL = 3
MAX_EXAMPLE_CHARS = 200
LABEL_HINT_K = 20
DENSITY_THRESHOLD = 4.0


def _tokenize(text: str) -> set[str]:
    tokens = set(re.findall(r"[a-zA-Z0-9]+", text.lower()))
    chinese = re.findall(r"[一-鿿]", text)
    tokens.update(chinese)
    for i in range(len(chinese) - 1):
        tokens.add(chinese[i] + chinese[i + 1])
    return tokens


def _truncate(text: str, max_len: int) -> str:
    if len(text) <= max_len:
        return text
    cut = text[:max_len]
    for sep in ("\n", "。", ".", "，", ",", " "):
        last = cut.rfind(sep)
        if last > max_len * 0.6:
            return cut[: last + 1].rstrip()
    return cut


class ILFIndex:
    __slots__ = ("doc_freqs", "num_docs", "_term_labels", "_all_labels")

    def __init__(self) -> None:
        self.doc_freqs: Counter = Counter()
        self.num_docs: int = 0
        self._term_labels: dict[str, set[str]] = defaultdict(set)
        self._all_labels: set[str] = set()

    def add_document(self, tokens: set[str], label: str) -> None:
        self.num_docs += 1
        self._all_labels.add(label)
        for t in tokens:
            self.doc_freqs[t] += 1
            self._term_labels[t].add(label)

    @property
    def num_labels(self) -> int:
        return len(self._all_labels)

    def weighted_vector(self, tokens: set[str]) -> dict[str, float]:
        vec: dict[str, float] = {}
        nl = self.num_labels
        if nl == 0:
            return vec
        for t in tokens:
            df = self.doc_freqs.get(t, 0)
            if df == 0:
                continue
            idf = math.log(1.0 + self.num_docs / df)
            lf = len(self._term_labels.get(t, ()))
            ilf = math.log(1.0 + nl / lf) if lf > 0 else 0.0
            vec[t] = idf * ilf
        return vec

    def jaccard_similarity(self, a: set[str], b: set[str]) -> float:
        if not a or not b:
            return 0.0
        return len(a & b) / len(a | b)

    @staticmethod
    def cosine_similarity(vec_a: dict[str, float], vec_b: dict[str, float]) -> float:
        common = vec_a.keys() & vec_b.keys()
        if not common:
            return 0.0
        dot = sum(vec_a[k] * vec_b[k] for k in common)
        norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
        norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        return dot / (norm_a * norm_b)


class AdaptiveCoverage(MemorySystem):
    """Adapts retrieval strategy based on detected label density."""

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self._token_cache: list[set[str]] = []
        self._index = ILFIndex()
        self._vec_cache: list[dict[str, float]] = []
        self._label_counts: Counter = Counter()

    def _rebuild_vectors(self) -> None:
        self._vec_cache = [
            self._index.weighted_vector(tokens) for tokens in self._token_cache
        ]

    def _is_dense(self) -> bool:
        if self._index.num_labels == 0:
            return False
        return len(self.examples) / self._index.num_labels > DENSITY_THRESHOLD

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

    def _predict_sparse(self, input_text: str, query_tokens: set[str]) -> tuple[str, dict[str, Any]]:
        query_vec = self._index.weighted_vector(query_tokens)
        scored = []
        for i in range(len(self.examples)):
            sim = ILFIndex.cosine_similarity(query_vec, self._vec_cache[i])
            scored.append((sim, i))
        scored.sort(reverse=True)

        label_hint = self._build_label_hint(scored)

        selected: list[dict[str, str]] = []
        total_chars = 0
        per_label_count: Counter = Counter()
        for sim, i in scored:
            ex = self.examples[i]
            label = ex["target"]
            if per_label_count[label] >= MAX_PER_LABEL_FULL:
                continue
            raw_q = ex.get("raw_question", ex["input"])
            part_len = len(f"Q: {raw_q}\nA: {label}") + 2
            if total_chars + part_len > MAX_CHARS:
                continue
            selected.append(ex)
            total_chars += part_len
            per_label_count[label] += 1

        selected.reverse()

        parts = []
        for ex in selected:
            raw_q = ex.get("raw_question", ex["input"])
            parts.append(f"Q: {raw_q}\nA: {ex['target']}")
        examples_section = "\n\n".join(parts)

        prompt = PROMPT_FULL.format(
            label_hint=label_hint,
            examples_section=examples_section,
            input=input_text,
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {
            "full_response": response,
            "num_selected": len(selected),
            "strategy": "sparse",
        }

    def _predict_dense(self, input_text: str, query_tokens: set[str]) -> tuple[str, dict[str, Any]]:
        scored = []
        for i, ts in enumerate(self._token_cache):
            sim = self._index.jaccard_similarity(query_tokens, ts)
            scored.append((sim, i))
        scored.sort(reverse=True)

        all_labels = set(ex["target"] for ex in self.examples)
        uncovered = set(all_labels)

        selected_indices: set[int] = set()
        total_chars = 0

        for sim, i in scored:
            label = self.examples[i]["target"]
            if label not in uncovered:
                continue
            raw_q = self.examples[i].get("raw_question", self.examples[i]["input"])
            display_q = _truncate(raw_q, MAX_EXAMPLE_CHARS)
            part_len = len(f"Q: {display_q}\nA: {label}") + 2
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
            display_q = _truncate(raw_q, MAX_EXAMPLE_CHARS)
            part_len = len(f"Q: {display_q}\nA: {ex['target']}") + 2
            if total_chars + part_len > MAX_CHARS:
                continue
            selected_indices.add(i)
            total_chars += part_len

        selected = [self.examples[i] for _, i in scored if i in selected_indices]

        parts = []
        for ex in selected:
            raw_q = ex.get("raw_question", ex["input"])
            display_q = _truncate(raw_q, MAX_EXAMPLE_CHARS)
            parts.append(f"Q: {display_q}\nA: {ex['target']}")
        examples_section = "\n\n".join(parts)

        prompt = PROMPT_COMPACT.format(
            examples_section=examples_section,
            input=input_text,
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {
            "full_response": response,
            "num_selected": len(selected),
            "strategy": "dense",
        }

    def predict(self, input_text: str) -> tuple[str, dict[str, Any]]:
        if not self.examples:
            prompt = PROMPT_FULL.format(
                label_hint="", examples_section="", input=input_text
            )
            response = self.call_llm(prompt)
            answer = extract_json_field(response, "final_answer")
            return answer, {"full_response": response, "num_selected": 0}

        query_tokens = _tokenize(input_text)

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
            raw_q = ex.get("raw_question", ex["input"])
            tokens = _tokenize(raw_q)
            self._token_cache.append(tokens)
            self._index.add_document(tokens, ex["target"])
            self._label_counts[ex["target"]] += 1
        self._rebuild_vectors()

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, indent=2)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._token_cache = [
            _tokenize(ex.get("raw_question", ex["input"])) for ex in self.examples
        ]
        self._index = ILFIndex()
        self._label_counts = Counter()
        for i, ex in enumerate(self.examples):
            self._index.add_document(self._token_cache[i], ex["target"])
            self._label_counts[ex["target"]] += 1
        self._rebuild_vectors()
