"""Label Grouped — category-organized prompt architecture.

Uses the same TF-IDF similarity retrieval as focused_similarity, but
reorganizes the prompt to group selected examples by their label under
explicit category headers. This changes the cognitive task for the LLM
from generalizing across a flat list of Q/A pairs to comparing the input
against organized category exemplars — the LLM reasons "which category
does this belong to" rather than "which example is most similar."
"""

import json
import math
import re
from collections import Counter, defaultdict
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

PROMPT_TEMPLATE = """Classify the input below into one of the categories shown.

{categories_section}

**Input to classify:**
{input}

**Instructions:**
- Compare the input against the examples in each category above
- Choose the category that best matches the input
- Respond in JSON format

{{"reasoning": "[compare against relevant categories]", "final_answer": "[your answer]"}}"""

MAX_CHARS = 30000
MAX_PER_LABEL = 3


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


class LabelGrouped(MemorySystem):
    """Category-organized prompt with TF-IDF retrieval."""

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

    def _select_examples(self, scored: list[tuple[float, int]]) -> list[tuple[float, int]]:
        if not self.examples:
            return []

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

        return selected

    def _format_grouped(self, selected: list[tuple[float, int]]) -> str:
        groups: dict[str, list[tuple[float, int]]] = defaultdict(list)
        group_max_sim: dict[str, float] = {}
        for sim, i in selected:
            label = self.examples[i]["target"]
            groups[label].append((sim, i))
            group_max_sim[label] = max(group_max_sim.get(label, 0.0), sim)

        sorted_labels = sorted(groups.keys(), key=lambda l: group_max_sim[l])

        sections = []
        for label in sorted_labels:
            items = groups[label]
            items.sort(key=lambda x: x[0])
            header = f"--- {label} ---"
            example_lines = []
            for _, i in items:
                raw_q = self.examples[i].get("raw_question", self.examples[i]["input"])
                example_lines.append(f"Q: {raw_q}")
            sections.append(header + "\n" + "\n".join(example_lines))

        return "\n\n".join(sections)

    def predict(self, input_text: str) -> tuple[str, dict[str, Any]]:
        query_tokens = _tokenize(input_text)

        if not self.examples:
            prompt = PROMPT_TEMPLATE.format(
                categories_section="(No examples available yet)",
                input=input_text,
            )
            response = self.call_llm(prompt)
            answer = extract_json_field(response, "final_answer")
            return answer, {"full_response": response, "num_selected": 0}

        query_vec = self._tfidf_index.tfidf_vector(query_tokens)
        scored = []
        for i in range(len(self.examples)):
            sim = self._tfidf_index.cosine_similarity(query_vec, self._vec_cache[i])
            scored.append((sim, i))
        scored.sort(reverse=True)

        selected = self._select_examples(scored)
        n_groups = len(set(self.examples[i]["target"] for _, i in selected))
        categories_section = self._format_grouped(selected)

        prompt = PROMPT_TEMPLATE.format(
            categories_section=categories_section,
            input=input_text,
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {
            "full_response": response,
            "num_examples": len(self.examples),
            "num_selected": len(selected),
            "num_categories": n_groups,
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
