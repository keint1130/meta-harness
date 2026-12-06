"""Catalog BM25 Memory — BM25 retrieval + label catalog.

Combines the two best mechanisms from iterations 1-2:
- BM25-style similarity retrieval (from knn_retrieval_memory) for relevant example selection
- Label catalog with exact label names (from label_catalog_memory) for exact-match vocabulary
"""

import hashlib
import json
import math
import unicodedata
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

PROMPT_TEMPLATE = """{catalog_section}Solve the problem below based on the examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- If a list of known categories is provided above, your answer MUST be one of those exact categories
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

MAX_CHARS = 30000
MAX_CATALOG_CHARS = 5000
BM25_K = 1.5


def _tokenize(text: str) -> list[str]:
    tokens = []
    text = text.lower()
    buf: list[str] = []
    for ch in text:
        if unicodedata.category(ch).startswith("Lo"):
            if buf:
                word = "".join(buf)
                if word:
                    tokens.append(word)
                buf = []
            tokens.append(ch)
        elif ch.isalnum():
            buf.append(ch)
        else:
            if buf:
                word = "".join(buf)
                if word:
                    tokens.append(word)
                buf = []
    if buf:
        word = "".join(buf)
        if word:
            tokens.append(word)
    return tokens


def _seed_for_input(text: str) -> int:
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")


class CatalogBM25Memory(MemorySystem):
    """BM25 retrieval with label catalog for exact-match vocabulary."""

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self.labels: set[str] = set()
        self._doc_token_sets: list[set[str]] = []
        self._token_df: dict[str, int] = {}

    def _index_example(self, idx: int) -> None:
        ex = self.examples[idx]
        text = ex.get("raw_question", ex["input"])
        toks = set(_tokenize(text))
        self._doc_token_sets.append(toks)
        for t in toks:
            self._token_df[t] = self._token_df.get(t, 0) + 1

    def _rebuild_index(self) -> None:
        self._doc_token_sets = []
        self._token_df = {}
        for i in range(len(self.examples)):
            ex = self.examples[i]
            text = ex.get("raw_question", ex["input"])
            toks = set(_tokenize(text))
            self._doc_token_sets.append(toks)
            for t in toks:
                self._token_df[t] = self._token_df.get(t, 0) + 1

    def _bm25_score(self, query_tokens: set[str], doc_idx: int) -> float:
        n = len(self.examples)
        if n == 0:
            return 0.0
        doc_toks = self._doc_token_sets[doc_idx]
        score = 0.0
        for qt in query_tokens:
            if qt in doc_toks:
                df = self._token_df.get(qt, 0)
                idf = math.log((n - df + 0.5) / (df + 0.5) + 1.0)
                score += max(idf, 0.0)
        return score

    def _format_catalog(self) -> str:
        if len(self.labels) < 2:
            return ""
        sorted_labels = sorted(self.labels)
        lines = "\n".join(f"- {label}" for label in sorted_labels)
        catalog = f"**Known answer categories (use exact names from this list):**\n{lines}\n\n"
        if len(catalog) > MAX_CATALOG_CHARS:
            return ""
        return catalog

    def _retrieve_examples(self, query: str, seed: int, char_budget: int) -> str:
        if not self.examples:
            return ""

        query_tokens = set(_tokenize(query))
        n = len(self.examples)

        scored = []
        for i in range(n):
            s = self._bm25_score(query_tokens, i)
            scored.append((i, s))

        scored.sort(key=lambda x: (-x[1], x[0]))

        zero_start = None
        for pos, (idx, s) in enumerate(scored):
            if s <= 0.0 and zero_start is None:
                zero_start = pos
                break
        if zero_start is not None:
            import random
            rng = random.Random(seed)
            tail = scored[zero_start:]
            rng.shuffle(tail)
            scored[zero_start:] = tail

        parts = []
        total_chars = 0
        for idx, _ in scored:
            ex = self.examples[idx]
            question = ex.get("raw_question", ex["input"])
            part = f"Q: {question}\nA: {ex['target']}"
            if total_chars + len(part) > char_budget:
                break
            parts.append(part)
            total_chars += len(part) + 2

        return "\n\n".join(parts)

    def predict(self, input_text: str) -> tuple[str, dict[str, Any]]:
        seed = _seed_for_input(input_text)
        catalog = self._format_catalog()
        char_budget = MAX_CHARS - len(catalog)
        examples_section = self._retrieve_examples(input_text, seed, char_budget)

        prompt = PROMPT_TEMPLATE.format(
            catalog_section=catalog,
            examples_section=examples_section,
            input=input_text,
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {
            "full_response": response,
            "num_examples": len(self.examples),
            "num_labels": len(self.labels),
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
            self._index_example(len(self.examples) - 1)

            label = r["ground_truth"]
            for sep in [";", "；"]:
                if sep in label:
                    for part in label.split(sep):
                        part = part.strip()
                        if part:
                            self.labels.add(part)
                    break
            else:
                self.labels.add(label.strip())

    def get_state(self) -> str:
        return json.dumps({
            "examples": self.examples,
            "labels": sorted(self.labels),
        }, indent=2)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self.labels = set(data.get("labels", []))
        if not self.labels and self.examples:
            for ex in self.examples:
                label = ex["target"]
                for sep in [";", "；"]:
                    if sep in label:
                        for part in label.split(sep):
                            part = part.strip()
                            if part:
                                self.labels.add(part)
                        break
                else:
                    self.labels.add(label.strip())
        self._rebuild_index()
