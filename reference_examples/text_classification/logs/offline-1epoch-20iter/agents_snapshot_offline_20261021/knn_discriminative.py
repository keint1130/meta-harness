"""KNN Discriminative — adaptive prompt architecture based on neighbor agreement.

When KNN neighbors agree on candidate labels (high agreement), switches to a
discriminative prompt: "Which of these N categories?" with focused examples.
When neighbors disagree (low agreement), falls back to standard open
classification. This changes the LLM's task from open-ended classification
to N-way verification for queries where similarity signals are strong.
"""

import json
import math
import re
from collections import Counter
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

OPEN_PROMPT = """Solve the problem below based on the examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

DISCRIMINATIVE_PROMPT = """Classify the input into one of the candidate categories below.

**Candidate categories (ranked by likelihood):**
{candidate_list}

**Examples for each candidate:**
{examples_section}

**Problem:**
{input}

**Instructions:**
- The correct answer is almost certainly one of the candidate categories listed above
- Compare the input against the examples for each candidate
- Respond in JSON format

{{"reasoning": "[compare against each candidate]", "final_answer": "[your answer]"}}"""

MAX_CHARS = 30000
AGREEMENT_THRESHOLD = 0.3
NEIGHBOR_K = 10
TOP_CANDIDATES = 5


def _tokenize(text: str) -> set[str]:
    tokens = set(re.findall(r"[a-zA-Z0-9]+", text.lower()))
    chinese = re.findall(r"[一-鿿]", text)
    tokens.update(chinese)
    for i in range(len(chinese) - 1):
        tokens.add(chinese[i] + chinese[i + 1])
    return tokens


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


class KnnDiscriminative(MemorySystem):
    """Adaptive prompt: discriminative when neighbors agree, open otherwise."""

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

    def _score_all(self, query_tokens: set[str]) -> list[tuple[float, int]]:
        query_vec = self._tfidf_index.tfidf_vector(query_tokens)
        scored = []
        for i in range(len(self.examples)):
            sim = self._tfidf_index.cosine_similarity(query_vec, self._vec_cache[i])
            scored.append((sim, i))
        scored.sort(reverse=True)
        return scored

    def _get_neighbor_agreement(self, scored: list[tuple[float, int]]) -> tuple[float, list[tuple[str, int]]]:
        k = min(NEIGHBOR_K, len(scored))
        if k == 0:
            return 0.0, []
        label_votes = Counter()
        for _, i in scored[:k]:
            label_votes[self.examples[i]["target"]] += 1
        top_vote = label_votes.most_common(1)[0][1]
        agreement = top_vote / k
        return agreement, label_votes.most_common(TOP_CANDIDATES)

    def _select_discriminative(self, scored: list[tuple[float, int]], candidate_labels: list[str]) -> list[dict[str, str]]:
        candidate_set = set(candidate_labels)
        selected: list[dict[str, str]] = []
        total_chars = 0
        per_label_count: Counter = Counter()
        max_per_label = max(2, 15 // len(candidate_labels))

        for _, i in scored:
            ex = self.examples[i]
            label = ex["target"]
            if label not in candidate_set:
                continue
            if per_label_count[label] >= max_per_label:
                continue
            raw_q = ex.get("raw_question", ex["input"])
            part_len = len(f"Q: {raw_q}\nA: {label}") + 2
            if total_chars + part_len > MAX_CHARS:
                continue
            selected.append(ex)
            total_chars += part_len
            per_label_count[label] += 1

        return selected

    def _select_open(self, scored: list[tuple[float, int]]) -> list[dict[str, str]]:
        selected_indices: set[int] = set()
        total_chars = 0
        all_labels = set(ex["target"] for ex in self.examples)
        uncovered = set(all_labels)

        for _, i in scored:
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

        for _, i in scored:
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
        for _, i in scored:
            if i in selected_indices:
                result.append(self.examples[i])
        return result

    def predict(self, input_text: str) -> tuple[str, dict[str, Any]]:
        query_tokens = _tokenize(input_text)

        if not self.examples:
            prompt = OPEN_PROMPT.format(examples_section="", input=input_text)
            response = self.call_llm(prompt)
            answer = extract_json_field(response, "final_answer")
            return answer, {"full_response": response, "mode": "empty"}

        scored = self._score_all(query_tokens)
        agreement, top_labels = self._get_neighbor_agreement(scored)

        if agreement >= AGREEMENT_THRESHOLD and len(top_labels) >= 2:
            candidate_labels = [label for label, _ in top_labels]
            selected = self._select_discriminative(scored, candidate_labels)

            grouped: dict[str, list[str]] = {}
            for ex in selected:
                label = ex["target"]
                raw_q = ex.get("raw_question", ex["input"])
                grouped.setdefault(label, []).append(f"Q: {raw_q}\nA: {label}")

            candidate_list = "\n".join(
                f"- {label} (similarity votes: {count})"
                for label, count in top_labels
            )
            sections = []
            for label, _ in top_labels:
                if label in grouped:
                    sections.append(f"--- {label} ---")
                    sections.extend(grouped[label])
            examples_section = "\n\n".join(sections)

            prompt = DISCRIMINATIVE_PROMPT.format(
                candidate_list=candidate_list,
                examples_section=examples_section,
                input=input_text,
            )
            mode = "discriminative"
        else:
            selected = self._select_open(scored)
            parts = []
            for ex in selected:
                raw_q = ex.get("raw_question", ex["input"])
                parts.append(f"Q: {raw_q}\nA: {ex['target']}")
            examples_section = "\n\n".join(parts)

            prompt = OPEN_PROMPT.format(
                examples_section=examples_section,
                input=input_text,
            )
            mode = "open"

        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {
            "full_response": response,
            "num_examples": len(self.examples),
            "num_selected": len(selected),
            "mode": mode,
            "agreement": round(agreement, 3),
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
