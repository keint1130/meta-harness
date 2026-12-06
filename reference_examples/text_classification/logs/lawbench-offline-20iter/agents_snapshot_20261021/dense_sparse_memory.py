"""Dense+sparse two-layer memory: compact reference for ALL labels + detailed similar examples."""

import hashlib
import json
import random
from collections import defaultdict
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

PROMPT_TEMPLATE = """Solve the problem below. First consult the label reference guide, then study the detailed examples.

## Label Reference (one compact example per label)
{dense_layer}

## Detailed Examples
{sparse_layer}

**Problem:**
{input}

**Instructions:**
- The reference guide above shows ALL possible labels with a short example each
- The detailed examples show full cases for the most relevant labels
- Your answer must use the exact label names from the reference guide
- If multiple labels apply, separate with semicolons
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

MAX_CHARS = 30000
DENSE_EXCERPT_LEN = 50


def _seed_for_input(input_text: str) -> int:
    return int.from_bytes(hashlib.sha256(input_text.encode()).digest()[:8], "big")


def _parse_labels(target: str) -> set[str]:
    target = target.replace("；", ";")
    return {c.strip() for c in target.split(";") if c.strip()}


def _char_bigrams(text: str) -> set[tuple[str, str]]:
    return set(zip(text, text[1:]))


def _bigram_similarity(a_bigrams: set, b_bigrams: set) -> float:
    if not a_bigrams or not b_bigrams:
        return 0.0
    return len(a_bigrams & b_bigrams) / len(a_bigrams | b_bigrams)


class DenseSparseMemory(MemorySystem):
    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self._label_to_indices: dict[str, list[int]] = defaultdict(list)
        self._all_labels: set[str] = set()
        self._bigram_cache: list[set] = []
        self._label_representative: dict[str, int] = {}

    def _rebuild_index(self):
        self._label_to_indices = defaultdict(list)
        self._all_labels = set()
        self._bigram_cache = []
        for i, ex in enumerate(self.examples):
            labels = _parse_labels(ex["target"])
            self._all_labels.update(labels)
            for label in labels:
                self._label_to_indices[label].append(i)
            text = ex.get("raw_question", ex["input"])
            self._bigram_cache.append(_char_bigrams(text))

        self._pick_representatives()

    def _pick_representatives(self):
        """For each label, pick the shortest example as the compact representative."""
        self._label_representative = {}
        for label, indices in self._label_to_indices.items():
            best_idx = min(
                indices,
                key=lambda i: len(
                    self.examples[i].get("raw_question", self.examples[i]["input"])
                ),
            )
            self._label_representative[label] = best_idx

    def _build_dense_layer(self) -> str:
        """Build compact reference: one short excerpt per label."""
        if not self._all_labels:
            return ""

        entries = []
        for label in sorted(self._all_labels):
            idx = self._label_representative.get(label)
            if idx is None:
                entries.append(f"{label}: (no example)")
                continue
            ex = self.examples[idx]
            q = ex.get("raw_question", ex["input"])
            excerpt = q[:DENSE_EXCERPT_LEN].rstrip()
            entries.append(f"{label}: {excerpt}...")

        return "\n".join(entries)

    def _build_sparse_layer(self, query_text: str, seed: int, budget: int) -> tuple[str, int]:
        """Select full examples by similarity, respecting budget."""
        if not self.examples:
            return "", 0

        query_bigrams = _char_bigrams(query_text)
        rep_indices = set(self._label_representative.values())

        scored = []
        for i in range(len(self.examples)):
            sim = _bigram_similarity(query_bigrams, self._bigram_cache[i])
            is_rep = 1 if i in rep_indices else 0
            scored.append((i, sim, is_rep))

        scored.sort(key=lambda x: (-x[1], -x[2]))

        selected = []
        selected_idx = set()
        total_chars = 0
        labels_covered = set()

        for idx, _sim, _is_rep in scored:
            ex = self.examples[idx]
            q = ex.get("raw_question", ex["input"])
            entry = f"Q: {q}\nA: {ex['target']}"
            elen = len(entry) + 2

            if total_chars + elen > budget:
                continue

            selected.append(entry)
            selected_idx.add(idx)
            total_chars += elen
            labels_covered.update(_parse_labels(ex["target"]))

        rng = random.Random(seed)
        uncovered = self._all_labels - labels_covered
        remaining_indices = [
            i for i in range(len(self.examples)) if i not in selected_idx
        ]
        rng.shuffle(remaining_indices)
        for idx in remaining_indices:
            ex_labels = _parse_labels(self.examples[idx]["target"])
            if not (ex_labels & uncovered):
                continue
            ex = self.examples[idx]
            q = ex.get("raw_question", ex["input"])
            entry = f"Q: {q}\nA: {ex['target']}"
            elen = len(entry) + 2
            if total_chars + elen > budget:
                continue
            selected.append(entry)
            selected_idx.add(idx)
            total_chars += elen
            uncovered -= ex_labels

        return "\n\n".join(selected), len(selected)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        seed = _seed_for_input(input)
        dense_layer = self._build_dense_layer()

        sparse_budget = MAX_CHARS - len(dense_layer) - 300
        sparse_layer, n_sparse = self._build_sparse_layer(input, seed, sparse_budget)

        prompt = PROMPT_TEMPLATE.format(
            dense_layer=dense_layer,
            input=input,
            sparse_layer=sparse_layer,
        )

        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")

        return answer, {
            "full_response": response,
            "num_examples": len(self.examples),
            "dense_chars": len(dense_layer),
            "n_sparse": n_sparse,
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
        self._rebuild_index()

    def get_context_length(self) -> int:
        dense = self._build_dense_layer()
        dummy_query = self.examples[0].get("raw_question", self.examples[0]["input"]) if self.examples else ""
        _, n = self._build_sparse_layer(dummy_query, 42, MAX_CHARS - len(dense) - 300)
        return len(dense) + n

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, indent=2)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._rebuild_index()
