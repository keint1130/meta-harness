"""Discriminative Prompt — BM25 retrieval with per-label discriminative features.

Extends bm25_retrieval by adding a statistically-derived discriminative features
section to the sparse-regime prompt. For each candidate label (from neighbor
voting), extracts the most characteristic terms — terms that appear frequently
in examples of that label but rarely in other labels. These features give the
LLM explicit signal about what distinguishes each candidate category.

The mechanism is purely statistical (no LLM calls during learning):
1. Track per-label term frequencies during learning
2. Compute discriminative score: TF-in-label * log(total_labels / labels_with_term)
3. Present top discriminative terms for each candidate label in the prompt

Prototyping showed 91% overlap between query tokens and true label's
discriminative terms, at only ~300 chars overhead.
"""

import json
import math
import re
from collections import Counter, defaultdict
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

PROMPT_DISCRIMINATIVE = """Solve the problem below based on the examples provided.

{label_hint}{features_section}{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- The label distribution hint shows likely categories for similar inputs
- The distinguishing features highlight what makes each candidate category unique
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

MAX_CHARS = 30000
MAX_PER_LABEL = 3
LABEL_HINT_K = 20
DENSITY_THRESHOLD = 3.0
BM25_K1 = 1.5
BM25_B = 0.75
FEATURES_TOP_K = 8
FEATURES_TERMS_PER_LABEL = 5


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


class DiscriminativePrompt(MemorySystem):
    """BM25 retrieval with discriminative term features per candidate label."""

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self._set_cache: list[set[str]] = []
        self._bm25_index = BM25Index()
        self._label_set: set[str] = set()
        self._label_terms: dict[str, Counter] = defaultdict(Counter)
        self._label_doc_count: Counter = Counter()

    def _is_dense(self) -> bool:
        if not self._label_set:
            return False
        return len(self.examples) / len(self._label_set) >= DENSITY_THRESHOLD

    def _get_discriminative_terms(self, label: str, top_k: int = FEATURES_TERMS_PER_LABEL) -> list[str]:
        if label not in self._label_terms:
            return []
        my_terms = self._label_terms[label]
        n_my_docs = self._label_doc_count[label]
        total_labels = len(self._label_terms)
        if total_labels <= 1:
            return []

        scored = []
        for term, count in my_terms.items():
            tf_in_label = count / n_my_docs
            other_labels_with_term = sum(
                1 for l, tc in self._label_terms.items()
                if l != label and term in tc
            )
            if other_labels_with_term == 0:
                discriminative = tf_in_label * 3.0
            else:
                discriminative = tf_in_label * math.log(total_labels / (1 + other_labels_with_term))
            scored.append((discriminative, term))
        scored.sort(reverse=True)
        return [t for _, t in scored[:top_k]]

    def _build_features_section(self, candidate_labels: list[tuple[str, int]]) -> str:
        lines = ["**Distinguishing features of candidate categories:**"]
        added = 0
        for label, _count in candidate_labels:
            terms = self._get_discriminative_terms(label)
            if terms:
                lines.append(f"- {label}: {', '.join(terms)}")
                added += 1
                if added >= FEATURES_TOP_K:
                    break
        if added == 0:
            return ""
        return "\n".join(lines) + "\n\n"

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

    def _build_label_hint(self, scored: list[tuple[float, int]]) -> tuple[str, list[tuple[str, int]]]:
        k = min(LABEL_HINT_K, len(scored))
        if k == 0:
            return "", []
        label_votes = Counter()
        for _, i in scored[:k]:
            label_votes[self.examples[i]["target"]] += 1
        if not label_votes:
            return "", []
        lines = ["**Labels most frequently seen for similar inputs:**"]
        top_labels = label_votes.most_common(10)
        for label, count in top_labels:
            lines.append(f"- {label} ({count}x)")
        return "\n".join(lines) + "\n\n", top_labels

    def _predict_sparse(self, input_text: str, query_terms: set[str]) -> tuple[str, dict[str, Any]]:
        scored = []
        for i in range(len(self.examples)):
            sim = self._bm25_index.score(query_terms, i)
            scored.append((sim, i))
        scored.sort(reverse=True)

        label_hint, candidate_labels = self._build_label_hint(scored)
        features_section = self._build_features_section(candidate_labels)

        selected: list[tuple[float, dict[str, str]]] = []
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
            selected.append((sim, ex))
            total_chars += part_len
            per_label_count[label] += 1

        selected.reverse()

        parts = []
        for _, ex in selected:
            raw_q = ex.get("raw_question", ex["input"])
            parts.append(f"Q: {raw_q}\nA: {ex['target']}")
        examples_section = "\n\n".join(parts)

        prompt = PROMPT_DISCRIMINATIVE.format(
            label_hint=label_hint,
            features_section=features_section,
            examples_section=examples_section,
            input=input_text,
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {
            "full_response": response,
            "num_selected": len(selected),
            "strategy": "sparse_bm25_discriminative",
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
            tokens = _tokenize_set(raw_q)
            self._set_cache.append(tokens)
            self._bm25_index.add_document(_tokenize_counter(raw_q))
            for t in tokens:
                self._label_terms[ex["target"]][t] += 1
            self._label_doc_count[ex["target"]] += 1

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, indent=2)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._set_cache = []
        self._label_set = set()
        self._bm25_index = BM25Index()
        self._label_terms = defaultdict(Counter)
        self._label_doc_count = Counter()
        for ex in self.examples:
            self._label_set.add(ex["target"])
            raw_q = ex.get("raw_question", ex["input"])
            tokens = _tokenize_set(raw_q)
            self._set_cache.append(tokens)
            self._bm25_index.add_document(_tokenize_counter(raw_q))
            for t in tokens:
                self._label_terms[ex["target"]][t] += 1
            self._label_doc_count[ex["target"]] += 1
