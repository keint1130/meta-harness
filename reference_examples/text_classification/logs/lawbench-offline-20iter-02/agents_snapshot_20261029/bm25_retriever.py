"""BM25-weighted retrieval with MMR diversity selection."""

import json
import math
import re
from collections import Counter, defaultdict
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

PROMPT_TEMPLATE = """You are classifying criminal charges based on case facts.

**Individual charges you may select from:**
{charge_list}

**Known compound labels (exact combinations seen in training):**
{compound_list}

{examples_section}

**Case to classify:**
{input}

**Instructions:**
- Identify ALL individual charges that apply to this case
- If your combination of charges matches a known compound label above, use that exact format
- Separate multiple charges with ";"
- Order charges the same way as shown in the compound labels
- Respond in JSON format

{{"reasoning": "[analyze which individual charges apply]", "final_answer": "[charge1;charge2 or single charge]"}}"""

PROMPT_COLD = """Answer the following question.

{input}

**Answer in this exact JSON format:**
{{"reasoning": "[Your chain of thought / reasoning process]", "final_answer": "[Your concise final answer here]"}}"""

MAX_CHARS = 30000
MMR_LAMBDA = 0.5
BM25_K1 = 1.5
BM25_B = 0.75


def _tokenize_list(text: str) -> list[str]:
    tokens = list(re.findall(r"[a-zA-Z0-9]+", text.lower()))
    chinese = re.findall(r"[一-鿿]", text)
    tokens.extend(chinese)
    for i in range(len(chinese) - 1):
        tokens.append(chinese[i] + chinese[i + 1])
    return tokens


def _tokenize_set(text: str) -> set[str]:
    return set(_tokenize_list(text))


def _split_charges(label: str) -> list[str]:
    return [c.strip() for c in re.split(r"[;；]", label) if c.strip()]


class Bm25Retriever(MemorySystem):
    """BM25-scored retrieval with MMR diversity, replacing Jaccard similarity."""

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self._all_labels: set[str] = set()
        self._individual_charges: set[str] = set()
        self._doc_tokens: list[list[str]] = []
        self._doc_sets: list[set[str]] = []
        self._df: Counter = Counter()
        self._avg_dl: float = 0.0

    def _rebuild_index(self) -> None:
        self._doc_tokens.clear()
        self._doc_sets.clear()
        self._df = Counter()
        total_len = 0
        for ex in self.examples:
            raw_q = ex.get("raw_question", ex["input"])
            tokens = _tokenize_list(raw_q)
            token_set = set(tokens)
            self._doc_tokens.append(tokens)
            self._doc_sets.append(token_set)
            for t in token_set:
                self._df[t] += 1
            total_len += len(tokens)
        self._avg_dl = total_len / len(self.examples) if self.examples else 1.0

    def _bm25_score(self, query_terms: set[str], doc_idx: int) -> float:
        doc_toks = self._doc_tokens[doc_idx]
        doc_len = len(doc_toks)
        tf = Counter(doc_toks)
        n = len(self.examples)
        score = 0.0
        for qt in query_terms:
            if qt not in tf:
                continue
            doc_freq = self._df.get(qt, 0)
            idf = math.log((n - doc_freq + 0.5) / (doc_freq + 0.5) + 1)
            tf_norm = (tf[qt] * (BM25_K1 + 1)) / (
                tf[qt] + BM25_K1 * (1 - BM25_B + BM25_B * doc_len / self._avg_dl)
            )
            score += idf * tf_norm
        return score

    def _bm25_similarity(self, idx_a: int, idx_b: int) -> float:
        return self._bm25_score(self._doc_sets[idx_a], idx_b)

    def _build_charge_list(self) -> str:
        if not self._individual_charges:
            return ""
        return "\n".join(f"- {c}" for c in sorted(self._individual_charges))

    def _build_compound_list(self) -> str:
        compounds = sorted(l for l in self._all_labels if ";" in l or "；" in l)
        if not compounds:
            return "(none seen yet)"
        return "\n".join(f"- {c}" for c in compounds)

    def _mmr_retrieve(self, input_text: str, char_budget: int) -> str:
        if not self.examples:
            return ""

        query_terms = _tokenize_set(input_text)
        n = len(self.examples)

        sim_to_query = [self._bm25_score(query_terms, i) for i in range(n)]

        max_sim = max(sim_to_query) if sim_to_query else 1.0
        if max_sim > 0:
            sim_to_query = [s / max_sim for s in sim_to_query]

        selected: list[int] = []
        remaining = set(range(n))
        parts: list[str] = []
        total_chars = 0

        while remaining:
            best_score = -2.0
            best_idx = -1

            for i in remaining:
                rel = sim_to_query[i]
                max_red = 0.0
                for j in selected:
                    red_raw = self._bm25_similarity(i, j)
                    red = red_raw / max_sim if max_sim > 0 else 0.0
                    if red > max_red:
                        max_red = red

                score = MMR_LAMBDA * rel - (1 - MMR_LAMBDA) * max_red
                if score > best_score:
                    best_score = score
                    best_idx = i

            if best_idx < 0:
                break

            ex = self.examples[best_idx]
            raw_q = ex.get("raw_question", ex["input"])
            charges = _split_charges(ex["target"])
            charge_str = " + ".join(charges) if len(charges) > 1 else charges[0]
            part = f"Q: {raw_q}\nCharges: {charge_str}\nFull label: {ex['target']}"

            if total_chars + len(part) + 2 > char_budget:
                remaining.discard(best_idx)
                continue

            parts.append(part)
            total_chars += len(part) + 2
            selected.append(best_idx)
            remaining.discard(best_idx)

        if not parts:
            return ""
        return "**Examples (BM25-ranked, diverse selection):**\n\n" + "\n\n".join(parts)

    def predict(self, input_text: str) -> tuple[str, dict[str, Any]]:
        if not self.examples:
            response = self.call_llm(PROMPT_COLD.format(input=input_text))
            answer = extract_json_field(response, "final_answer")
            return answer, {"full_response": response, "mode": "cold"}

        charge_list = self._build_charge_list()
        compound_list = self._build_compound_list()

        overhead = len(charge_list) + len(compound_list) + 800
        example_budget = max(MAX_CHARS - overhead, 5000)
        examples_section = self._mmr_retrieve(input_text, example_budget)

        prompt = PROMPT_TEMPLATE.format(
            charge_list=charge_list,
            compound_list=compound_list,
            examples_section=examples_section,
            input=input_text,
        )

        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")

        return answer, {
            "full_response": response,
            "mode": "bm25_mmr",
            "num_examples": len(self.examples),
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)

            label = r["ground_truth"]
            self._all_labels.add(label)
            for charge in _split_charges(label):
                self._individual_charges.add(charge)

        self._rebuild_index()

    def get_state(self) -> str:
        return json.dumps(
            {
                "examples": self.examples,
                "all_labels": sorted(self._all_labels),
                "individual_charges": sorted(self._individual_charges),
            },
            indent=2,
        )

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._all_labels = set(data.get("all_labels", []))
        self._individual_charges = set(data.get("individual_charges", []))
        self._rebuild_index()
