"""Confusion-Aware Retrieval — uses training error patterns to improve prediction.

Tracks prediction errors during training to build a confusion matrix: which labels
the model tends to confuse with each other. At prediction time, adds targeted
disambiguation warnings for commonly confused label pairs among the retrieved
examples, and boosts example selection for confused label pairs to give the model
more signal about how to distinguish them.

Key differences from tfidf_retrieval:
- learn_from_batch: records (prediction, ground_truth) confusion pairs
- predict: adds disambiguation section + boosts examples from confused pairs
"""

import itertools
import json
import math
import re
from collections import Counter, defaultdict
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{confusion_section}{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
{confusion_instruction}- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

MAX_CHARS = 30000
MAX_CONFUSION_CHARS = 2000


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


class ConfusionAware(MemorySystem):
    """Few-shot memory with confusion-aware retrieval and disambiguation."""

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self._token_cache: list[set[str]] = []
        self._tfidf_index = TFIDFIndex()
        self._vec_cache: list[dict[str, float]] = []
        self._confusion_pairs: Counter = Counter()

    def _rebuild_vectors(self) -> None:
        self._vec_cache = [
            self._tfidf_index.tfidf_vector(tokens) for tokens in self._token_cache
        ]

    def _get_confused_labels(self, candidate_labels: set[str], max_hints: int = 5) -> list[tuple[str, str, int]]:
        relevant = []
        for (a, b), count in self._confusion_pairs.most_common():
            if a in candidate_labels and b in candidate_labels:
                relevant.append((a, b, count))
            if len(relevant) >= max_hints:
                break
        return relevant

    def _format_confusion_section(self, confused: list[tuple[str, str, int]]) -> str:
        if not confused:
            return ""
        lines = ["**Warning - these labels are commonly confused, examine carefully:**"]
        total = 0
        for a, b, count in confused:
            line = f'- "{a}" vs "{b}"'
            if total + len(line) > MAX_CONFUSION_CHARS:
                break
            lines.append(line)
            total += len(line) + 1
        return "\n".join(lines) + "\n\n"

    def _select_examples(self, query_tokens: set[str]) -> list[dict[str, str]]:
        if not self.examples:
            return []

        query_vec = self._tfidf_index.tfidf_vector(query_tokens)

        scored = []
        for i in range(len(self.examples)):
            sim = self._tfidf_index.cosine_similarity(query_vec, self._vec_cache[i])
            scored.append((sim, i))
        scored.sort(reverse=True)

        all_labels = set(ex["target"] for ex in self.examples)
        confused_labels = set()
        for (a, b), count in self._confusion_pairs.most_common(20):
            confused_labels.add(a)
            confused_labels.add(b)

        selected_indices: set[int] = set()
        total_chars = 0
        uncovered = set(all_labels)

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

        boosted = []
        for sim, i in scored:
            if i in selected_indices:
                continue
            label = self.examples[i]["target"]
            boost = 2.0 if label in confused_labels else 1.0
            boosted.append((sim * boost, i))
        boosted.sort(reverse=True)

        for boosted_sim, i in boosted:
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
        return result

    def predict(self, input_text: str) -> tuple[str, dict[str, Any]]:
        query_tokens = _tokenize(input_text)
        selected = self._select_examples(query_tokens)

        candidate_labels = set(ex["target"] for ex in selected)
        confused = self._get_confused_labels(candidate_labels)

        parts = []
        for ex in selected:
            raw_q = ex.get("raw_question", ex["input"])
            parts.append(f"Q: {raw_q}\nA: {ex['target']}")
        examples_section = "\n\n".join(parts)

        confusion_section = self._format_confusion_section(confused)
        confusion_instruction = (
            "- Pay special attention to distinguishing between commonly confused labels listed above\n"
            if confused else ""
        )

        prompt = PROMPT_TEMPLATE.format(
            confusion_section=confusion_section,
            examples_section=examples_section,
            input=input_text,
            confusion_instruction=confusion_instruction,
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {
            "full_response": response,
            "num_examples": len(self.examples),
            "num_selected": len(selected),
            "num_confusions": len(confused),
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

            if not r["was_correct"] and r.get("prediction"):
                pred = r["prediction"].strip()
                gt = r["ground_truth"].strip()
                if pred and gt and pred != gt:
                    pair = tuple(sorted([pred, gt]))
                    self._confusion_pairs[pair] += 1

        self._rebuild_vectors()

    def get_state(self) -> str:
        return json.dumps({
            "examples": self.examples,
            "confusion_pairs": [[list(k), v] for k, v in self._confusion_pairs.items()],
        }, indent=2)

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
        self._confusion_pairs = Counter()
        for pair_data in data.get("confusion_pairs", []):
            key = tuple(pair_data[0])
            self._confusion_pairs[key] = pair_data[1]
