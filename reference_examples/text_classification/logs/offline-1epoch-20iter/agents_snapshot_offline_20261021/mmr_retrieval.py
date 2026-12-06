"""MMR Retrieval — Maximal Marginal Relevance example selection.

Replaces the ad-hoc two-pass selection (one-per-label diversity then similarity
fill) with a single-pass MMR algorithm that balances relevance to the query
against redundancy with already-selected examples.

MMR score = lambda * sim(query, candidate) - (1-lambda) * max_sim(candidate, selected)

This naturally produces diverse-yet-relevant example sets without hard-coding
per-label constraints, and handles high-cardinality label spaces gracefully.
"""

import json
import re
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

MAX_CHARS = 30000
MMR_LAMBDA = 0.7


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


class MmrRetrieval(MemorySystem):
    """Few-shot memory with MMR-based example selection."""

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self._token_cache: list[set[str]] = []
        self._pair_sim: dict[tuple[int, int], float] = {}

    def _get_pair_sim(self, i: int, j: int) -> float:
        if i == j:
            return 1.0
        key = (min(i, j), max(i, j))
        return self._pair_sim.get(key, 0.0)

    def _update_pairwise(self, new_idx: int) -> None:
        new_tokens = self._token_cache[new_idx]
        for j in range(new_idx):
            sim = _jaccard(new_tokens, self._token_cache[j])
            if sim > 0:
                self._pair_sim[(j, new_idx)] = sim

    def _select_examples_mmr(self, query_tokens: set[str]) -> list[dict[str, str]]:
        if not self.examples:
            return []

        n = len(self.examples)
        query_sims = [_jaccard(query_tokens, self._token_cache[i]) for i in range(n)]

        selected_indices: list[int] = []
        selected_set: set[int] = set()
        total_chars = 0
        max_redundancy = [0.0] * n

        while True:
            best_score = -float("inf")
            best_idx = -1

            for i in range(n):
                if i in selected_set:
                    continue
                ex = self.examples[i]
                raw_q = ex.get("raw_question", ex["input"])
                part_len = len(f"Q: {raw_q}\nA: {ex['target']}") + 2
                if total_chars + part_len > MAX_CHARS:
                    continue

                score = MMR_LAMBDA * query_sims[i] - (1 - MMR_LAMBDA) * max_redundancy[i]
                if score > best_score:
                    best_score = score
                    best_idx = i

            if best_idx < 0:
                break

            for i in range(n):
                if i in selected_set or i == best_idx:
                    continue
                sim_to_new = self._get_pair_sim(i, best_idx)
                if sim_to_new > max_redundancy[i]:
                    max_redundancy[i] = sim_to_new

            ex = self.examples[best_idx]
            raw_q = ex.get("raw_question", ex["input"])
            total_chars += len(f"Q: {raw_q}\nA: {ex['target']}") + 2
            selected_indices.append(best_idx)
            selected_set.add(best_idx)

        return [self.examples[i] for i in selected_indices]

    def predict(self, input_text: str) -> tuple[str, dict[str, Any]]:
        query_tokens = _tokenize(input_text)
        selected = self._select_examples_mmr(query_tokens)

        parts = []
        for ex in selected:
            raw_q = ex.get("raw_question", ex["input"])
            parts.append(f"Q: {raw_q}\nA: {ex['target']}")
        examples_section = "\n\n".join(parts)

        prompt = PROMPT_TEMPLATE.format(
            examples_section=examples_section,
            input=input_text,
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {
            "full_response": response,
            "num_examples": len(self.examples),
            "num_selected": len(selected),
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
            raw_q = ex.get("raw_question", ex["input"])
            self._token_cache.append(_tokenize(raw_q))
            self._update_pairwise(len(self.examples) - 1)

    def get_state(self) -> str:
        pair_sim_ser = {f"{k[0]},{k[1]}": v for k, v in self._pair_sim.items()}
        return json.dumps(
            {"examples": self.examples, "pair_sim": pair_sim_ser}, indent=2
        )

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._token_cache = [
            _tokenize(ex.get("raw_question", ex["input"])) for ex in self.examples
        ]
        pair_sim_ser = data.get("pair_sim", {})
        self._pair_sim = {}
        for k, v in pair_sim_ser.items():
            i, j = k.split(",")
            self._pair_sim[(int(i), int(j))] = v
