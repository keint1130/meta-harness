"""TF-IDF centroid classifier: scores input against per-label centroids for label-level retrieval."""

import json
import math
import re
from collections import Counter, defaultdict
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

PROMPT_TEMPLATE = """You are classifying criminal charges based on case facts.

**Top candidate labels ranked by TF-IDF similarity to this case:**

{candidate_section}

**Known compound labels (exact combinations seen in training):**
{compound_list}

**Case to classify:**
{input}

**Instructions:**
- The candidate labels above are ranked by statistical similarity to this case
- Choose the label that best matches the facts — it is very likely among the candidates
- If multiple charges apply, separate with ";" in the exact order shown
- You may choose a label not listed if the facts clearly warrant it
- Respond in JSON format

{{"reasoning": "[analyze which charges apply based on the case facts and candidate examples]", "final_answer": "[charge1;charge2 or single charge]"}}"""

PROMPT_COLD = """Answer the following question.

{input}

**Answer in this exact JSON format:**
{{"reasoning": "[Your chain of thought / reasoning process]", "final_answer": "[Your concise final answer here]"}}"""

MAX_CHARS = 30000
TOP_K_LABELS = 12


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


class TfidfCentroidClassifier(MemorySystem):
    """Builds TF-IDF centroids per label and retrieves by centroid similarity."""

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self._all_labels: set[str] = set()
        self._individual_charges: set[str] = set()
        self._label_to_indices: dict[str, list[int]] = defaultdict(list)
        self._doc_tokens: list[list[str]] = []
        self._df: Counter = Counter()
        self._centroids: dict[str, dict[str, float]] = {}
        self._needs_rebuild: bool = True

    def _rebuild_index(self) -> None:
        self._doc_tokens.clear()
        self._df = Counter()
        for ex in self.examples:
            raw_q = ex.get("raw_question", ex["input"])
            tokens = _tokenize_list(raw_q)
            self._doc_tokens.append(tokens)
            for t in set(tokens):
                self._df[t] += 1

        n = len(self.examples)
        self._centroids.clear()
        for label, indices in self._label_to_indices.items():
            centroid: dict[str, float] = defaultdict(float)
            for idx in indices:
                tf = Counter(self._doc_tokens[idx])
                for term, count in tf.items():
                    idf = math.log((n + 1) / (self._df.get(term, 0) + 1))
                    centroid[term] += (1 + math.log(count)) * idf
            num = len(indices)
            self._centroids[label] = {k: v / num for k, v in centroid.items()}

        self._needs_rebuild = False

    def _tfidf_vector(self, tokens: list[str]) -> dict[str, float]:
        n = len(self.examples)
        tf = Counter(tokens)
        vec = {}
        for term, count in tf.items():
            idf = math.log((n + 1) / (self._df.get(term, 0) + 1))
            vec[term] = (1 + math.log(count)) * idf
        return vec

    def _cosine_sim(self, v1: dict[str, float], v2: dict[str, float]) -> float:
        common = set(v1.keys()) & set(v2.keys())
        if not common:
            return 0.0
        dot = sum(v1[k] * v2[k] for k in common)
        norm1 = math.sqrt(sum(v ** 2 for v in v1.values()))
        norm2 = math.sqrt(sum(v ** 2 for v in v2.values()))
        if norm1 == 0 or norm2 == 0:
            return 0.0
        return dot / (norm1 * norm2)

    def _jaccard(self, a: set[str], b: set[str]) -> float:
        if not a or not b:
            return 0.0
        return len(a & b) / len(a | b)

    def _build_compound_list(self) -> str:
        compounds = sorted(l for l in self._all_labels if ";" in l or "；" in l)
        if not compounds:
            return "(none seen yet)"
        return "\n".join(f"- {c}" for c in compounds)

    def _score_labels(self, input_text: str) -> list[tuple[float, str]]:
        if self._needs_rebuild:
            self._rebuild_index()

        query_tokens = _tokenize_list(input_text)
        query_vec = self._tfidf_vector(query_tokens)
        query_set = _tokenize_set(input_text)

        scores = []
        for label in self._all_labels:
            centroid = self._centroids.get(label, {})
            centroid_sim = self._cosine_sim(query_vec, centroid)

            label_set = _tokenize_set(label)
            name_sim = self._jaccard(query_set, label_set)

            combined = 0.6 * centroid_sim + 0.4 * name_sim
            scores.append((combined, label))

        scores.sort(reverse=True)
        return scores

    def _build_candidate_section(
        self, input_text: str, char_budget: int
    ) -> str:
        if not self.examples:
            return ""

        scored_labels = self._score_labels(input_text)
        query_set = _tokenize_set(input_text)

        parts = []
        total_chars = 0

        for rank, (score, label) in enumerate(scored_labels[:TOP_K_LABELS], 1):
            indices = self._label_to_indices.get(label, [])
            charges = _split_charges(label)
            charge_str = " + ".join(charges) if len(charges) > 1 else charges[0]

            header = f"**#{rank} {label}** (score: {score:.3f})"

            if not indices:
                block = f"{header}\n(no training examples)"
                if total_chars + len(block) + 4 > char_budget:
                    continue
                parts.append(block)
                total_chars += len(block) + 4
                continue

            scored_exs = []
            for idx in indices:
                raw_q = self.examples[idx].get("raw_question", self.examples[idx]["input"])
                sim = self._jaccard(query_set, _tokenize_set(raw_q))
                scored_exs.append((sim, idx))
            scored_exs.sort(reverse=True)

            ex_parts = [header]
            for _, idx in scored_exs:
                ex = self.examples[idx]
                raw_q = ex.get("raw_question", ex["input"])
                ex_text = f"Case: {raw_q}\nLabel: {ex['target']}"
                ex_parts.append(ex_text)

            block = "\n\n".join(ex_parts)
            if total_chars + len(block) + 4 > char_budget:
                trimmed_parts = ex_parts[:2]
                block = "\n\n".join(trimmed_parts)
                if total_chars + len(block) + 4 > char_budget:
                    continue

            parts.append(block)
            total_chars += len(block) + 4

        if not parts:
            return ""
        return "\n\n---\n\n".join(parts)

    def predict(self, input_text: str) -> tuple[str, dict[str, Any]]:
        if not self.examples:
            response = self.call_llm(PROMPT_COLD.format(input=input_text))
            answer = extract_json_field(response, "final_answer")
            return answer, {"full_response": response, "mode": "cold"}

        if self._needs_rebuild:
            self._rebuild_index()

        compound_list = self._build_compound_list()
        overhead = len(compound_list) + 800
        candidate_budget = max(MAX_CHARS - overhead, 5000)
        candidate_section = self._build_candidate_section(input_text, candidate_budget)

        prompt = PROMPT_TEMPLATE.format(
            candidate_section=candidate_section,
            compound_list=compound_list,
            input=input_text,
        )

        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")

        return answer, {
            "full_response": response,
            "mode": "tfidf_centroid",
            "num_examples": len(self.examples),
            "num_labels": len(self._all_labels),
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            idx = len(self.examples)
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)

            label = r["ground_truth"]
            self._all_labels.add(label)
            self._label_to_indices[label].append(idx)
            for charge in _split_charges(label):
                self._individual_charges.add(charge)

        self._needs_rebuild = True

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
        self._label_to_indices.clear()
        for i, ex in enumerate(self.examples):
            self._label_to_indices[ex["target"]].append(i)
        self._needs_rebuild = True
