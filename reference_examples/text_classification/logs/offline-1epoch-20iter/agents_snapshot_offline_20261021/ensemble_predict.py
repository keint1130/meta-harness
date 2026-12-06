"""Ensemble Predict — multi-strategy prediction with agreement resolution.

Makes two LLM predictions per query using different retrieval strategies:
1. Jaccard similarity with label diversity pass (proven best on S2D)
2. TF-IDF cosine with per-label cap, reverse ordering, label hints
   (proven best on LawBench)

When both calls agree, returns that answer with high confidence.
When they disagree, uses nearest-neighbor voting across both retrieval
sets to break the tie — picking the label with the most total support.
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
MAX_PER_LABEL = 3
LABEL_HINT_K = 20


def _tokenize(text: str) -> set[str]:
    tokens = set(re.findall(r"[a-zA-Z0-9]+", text.lower()))
    chinese = re.findall(r"[一-鿿]", text)
    tokens.update(chinese)
    for i in range(len(chinese) - 1):
        tokens.add(chinese[i] + chinese[i + 1])
    return tokens


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


class TFIDFIndex:
    __slots__ = ("doc_freqs", "num_docs")

    def __init__(self) -> None:
        self.doc_freqs: Counter = Counter()
        self.num_docs: int = 0

    def add_document(self, tokens: set[str]) -> None:
        self.num_docs += 1
        for t in tokens:
            self.doc_freqs[t] += 1

    def tfidf_vector(self, tokens: set[str]) -> dict[str, float]:
        return {
            t: math.log(1.0 + self.num_docs / self.doc_freqs[t])
            for t in tokens
            if self.doc_freqs.get(t, 0) > 0
        }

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


class EnsemblePredict(MemorySystem):
    """Two-strategy ensemble with agreement-based resolution."""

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

    def _select_jaccard_diversity(self, query_tokens: set[str]) -> list[dict[str, str]]:
        scored = []
        for i in range(len(self.examples)):
            sim = _jaccard(query_tokens, self._token_cache[i])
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

        return [self.examples[i] for _, i in scored if i in selected_indices]

    def _select_tfidf_cap(
        self, query_tokens: set[str]
    ) -> tuple[list[dict[str, str]], str, list[tuple[float, int]]]:
        query_vec = self._tfidf_index.tfidf_vector(query_tokens)
        scored = []
        for i in range(len(self.examples)):
            sim = self._tfidf_index.cosine_similarity(query_vec, self._vec_cache[i])
            scored.append((sim, i))
        scored.sort(reverse=True)

        k = min(LABEL_HINT_K, len(scored))
        label_votes = Counter()
        for _, i in scored[:k]:
            label_votes[self.examples[i]["target"]] += 1
        hint_lines = ["**Labels most frequently seen for similar inputs:**"]
        for label, count in label_votes.most_common(10):
            hint_lines.append(f"- {label} ({count}x)")
        label_hint = "\n".join(hint_lines) + "\n\n"

        selected: list[dict[str, str]] = []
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
            selected.append(ex)
            total_chars += part_len
            per_label_count[label] += 1

        selected.reverse()
        return selected, label_hint, scored

    def _neighbor_vote(
        self, answer_a: str, answer_b: str, query_tokens: set[str]
    ) -> str:
        query_vec = self._tfidf_index.tfidf_vector(query_tokens)
        votes: Counter = Counter()
        for i in range(len(self.examples)):
            jac = _jaccard(query_tokens, self._token_cache[i])
            tfidf_sim = self._tfidf_index.cosine_similarity(query_vec, self._vec_cache[i])
            combined = jac + tfidf_sim
            label = self.examples[i]["target"]
            if label == answer_a or label == answer_b:
                votes[label] += combined

        if votes[answer_a] >= votes[answer_b]:
            return answer_a
        return answer_b

    def predict(self, input_text: str) -> tuple[str, dict[str, Any]]:
        if not self.examples:
            prompt = PROMPT_SIMPLE.format(examples_section="", input=input_text)
            response = self.call_llm(prompt)
            answer = extract_json_field(response, "final_answer")
            return answer, {"full_response": response, "num_selected": 0}

        query_tokens = _tokenize(input_text)

        jaccard_selected = self._select_jaccard_diversity(query_tokens)
        parts_a = []
        for ex in jaccard_selected:
            raw_q = ex.get("raw_question", ex["input"])
            parts_a.append(f"Q: {raw_q}\nA: {ex['target']}")
        prompt_a = PROMPT_SIMPLE.format(
            examples_section="\n\n".join(parts_a), input=input_text
        )
        response_a = self.call_llm(prompt_a)
        answer_a = extract_json_field(response_a, "final_answer")

        tfidf_selected, label_hint, scored = self._select_tfidf_cap(query_tokens)
        parts_b = []
        for ex in tfidf_selected:
            raw_q = ex.get("raw_question", ex["input"])
            parts_b.append(f"Q: {raw_q}\nA: {ex['target']}")
        prompt_b = PROMPT_FOCUSED.format(
            label_hint=label_hint,
            examples_section="\n\n".join(parts_b),
            input=input_text,
        )
        response_b = self.call_llm(prompt_b)
        answer_b = extract_json_field(response_b, "final_answer")

        if answer_a == answer_b:
            final = answer_a
            resolution = "agreement"
        else:
            final = self._neighbor_vote(answer_a, answer_b, query_tokens)
            resolution = "vote"

        return final, {
            "full_response": response_b,
            "answer_jaccard": answer_a,
            "answer_tfidf": answer_b,
            "resolution": resolution,
            "num_selected_jaccard": len(jaccard_selected),
            "num_selected_tfidf": len(tfidf_selected),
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
