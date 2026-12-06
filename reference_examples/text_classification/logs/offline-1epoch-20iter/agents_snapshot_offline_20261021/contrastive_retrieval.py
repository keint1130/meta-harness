"""Contrastive Retrieval — organizes examples as contrastive pairs.

Instead of presenting examples in a flat similarity-ranked list, this system
identifies the most confusable label pairs among retrieved examples and presents
them side-by-side as contrastive pairs. This highlights the discriminative features
that distinguish similar labels, helping the model focus on what matters for
borderline cases.

Key mechanism: For each pair of labels in the retrieved set, find the most similar
cross-label example pair and present them together with "vs." framing. Remaining
budget is filled with standard examples.
"""

import itertools
import json
import math
import re
from collections import defaultdict
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{contrastive_section}{examples_section}

**Problem:**
{input}

**Instructions:**
- Pay close attention to the contrastive examples above — they show how similar inputs lead to different answers
- Follow the patterns shown in the examples
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

PROMPT_TEMPLATE_NO_CONTRAST = """Solve the problem below based on the examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

MAX_CHARS = 30000
MAX_CONTRASTIVE_CHARS = 10000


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
        self.doc_freqs: dict[str, int] = {}
        self.num_docs: int = 0

    def add_document(self, tokens: set[str]) -> None:
        self.num_docs += 1
        for t in tokens:
            self.doc_freqs[t] = self.doc_freqs.get(t, 0) + 1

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


class ContrastiveRetrieval(MemorySystem):
    """Few-shot memory with contrastive pair organization."""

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

    def _find_contrastive_pairs(
        self, retrieved_indices: list[int], max_pairs: int = 5
    ) -> list[tuple[int, int, float]]:
        by_label: dict[str, list[int]] = defaultdict(list)
        for i in retrieved_indices:
            by_label[self.examples[i]["target"]].append(i)

        labels = list(by_label.keys())
        if len(labels) < 2:
            return []

        pairs = []
        for la, lb in itertools.combinations(labels, 2):
            best_sim = -1.0
            best_pair = None
            for ia in by_label[la]:
                for ib in by_label[lb]:
                    sim = self._tfidf_index.cosine_similarity(
                        self._vec_cache[ia], self._vec_cache[ib]
                    )
                    if sim > best_sim:
                        best_sim = sim
                        best_pair = (ia, ib)
            if best_pair and best_sim > 0.05:
                pairs.append((best_pair[0], best_pair[1], best_sim))

        pairs.sort(key=lambda x: -x[2])
        return pairs[:max_pairs]

    def _select_candidates(self, query_tokens: set[str]) -> list[tuple[float, int]]:
        if not self.examples:
            return []

        query_vec = self._tfidf_index.tfidf_vector(query_tokens)
        scored = []
        for i in range(len(self.examples)):
            sim = self._tfidf_index.cosine_similarity(query_vec, self._vec_cache[i])
            scored.append((sim, i))
        scored.sort(reverse=True)
        return scored

    def predict(self, input_text: str) -> tuple[str, dict[str, Any]]:
        query_tokens = _tokenize(input_text)
        scored = self._select_candidates(query_tokens)

        if not scored:
            prompt = PROMPT_TEMPLATE_NO_CONTRAST.format(
                examples_section="", input=input_text,
            )
            response = self.call_llm(prompt)
            answer = extract_json_field(response, "final_answer")
            return answer, {"full_response": response, "num_examples": 0}

        all_labels = set(ex["target"] for ex in self.examples)
        uncovered = set(all_labels)
        selected_indices: list[int] = []
        total_chars = 0

        for sim, i in scored:
            label = self.examples[i]["target"]
            if label not in uncovered:
                continue
            raw_q = self.examples[i].get("raw_question", self.examples[i]["input"])
            part_len = len(f"Q: {raw_q}\nA: {label}") + 2
            if total_chars + part_len > MAX_CHARS:
                continue
            selected_indices.append(i)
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
            selected_indices.append(i)
            total_chars += part_len

        contrastive_pairs = self._find_contrastive_pairs(selected_indices)

        contrastive_used: set[int] = set()
        contrastive_parts = []
        contrastive_chars = 0

        for ia, ib, sim in contrastive_pairs:
            raw_a = self.examples[ia].get("raw_question", self.examples[ia]["input"])
            raw_b = self.examples[ib].get("raw_question", self.examples[ib]["input"])
            label_a = self.examples[ia]["target"]
            label_b = self.examples[ib]["target"]
            pair_text = (
                f"Case: {raw_a}\nAnswer: {label_a}\n"
                f"vs.\n"
                f"Case: {raw_b}\nAnswer: {label_b}"
            )
            if contrastive_chars + len(pair_text) > MAX_CONTRASTIVE_CHARS:
                break
            contrastive_parts.append(pair_text)
            contrastive_chars += len(pair_text) + 2
            contrastive_used.add(ia)
            contrastive_used.add(ib)

        if contrastive_parts:
            contrastive_section = (
                "**Contrastive examples (note how similar inputs get different answers):**\n\n"
                + "\n\n".join(contrastive_parts)
                + "\n\n**More examples:**\n"
            )
        else:
            contrastive_section = ""

        remaining_budget = MAX_CHARS - contrastive_chars
        regular_parts = []
        regular_chars = 0
        selected_order = []
        for sim, i in scored:
            if i in selected_indices:
                selected_order.append(i)

        for i in selected_order:
            if i in contrastive_used:
                continue
            ex = self.examples[i]
            raw_q = ex.get("raw_question", ex["input"])
            part = f"Q: {raw_q}\nA: {ex['target']}"
            if regular_chars + len(part) > remaining_budget:
                continue
            regular_parts.append(part)
            regular_chars += len(part) + 2

        examples_section = "\n\n".join(regular_parts)

        if contrastive_parts:
            prompt = PROMPT_TEMPLATE.format(
                contrastive_section=contrastive_section,
                examples_section=examples_section,
                input=input_text,
            )
        else:
            prompt = PROMPT_TEMPLATE_NO_CONTRAST.format(
                examples_section=examples_section,
                input=input_text,
            )

        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {
            "full_response": response,
            "num_examples": len(self.examples),
            "num_selected": len(selected_indices),
            "num_contrastive_pairs": len(contrastive_parts),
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
