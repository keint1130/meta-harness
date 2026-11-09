"""Two-pass prediction: narrow candidates then classify with focused examples.

First LLM call: present the full label vocabulary and the case, ask the model to
shortlist the top-8 most likely labels. Second LLM call: retrieve all training
examples for those 8 labels and present them with full detail for final classification.

Key mechanism: the prediction architecture changes from single-pass to two-stage,
using the first pass to focus the context budget where it matters most. This lets
the second pass show many more examples per candidate label than a single-pass
system that must spread examples across all 134 labels.
"""

import json
import math
from collections import defaultdict
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
TRUNC_CHARS = 400
SENTENCE_ENDS = set("。！？；.!?;\n")
NUM_CANDIDATES = 8

STAGE1_TEMPLATE = """You are classifying criminal cases into charges (罪名).

**All possible charges:**
{label_list}

**Case to classify:**
{input}

Which {num_candidates} charges from the list above are most likely for this case? Consider the facts carefully.

Respond in JSON format:
{{"reasoning": "[brief analysis]", "top_labels": ["charge1", "charge2", ...]}}"""

STAGE2_TEMPLATE = """You are classifying a criminal case. Choose from ONLY these candidate charges:

{candidate_labels}

{examples_section}

**Case to classify:**
{input}

**Rules:**
- Choose ONLY from the candidate charges listed above
- Use EXACT charge names
- If multiple charges apply, separate them with semicolons
- Respond in JSON format

{{"reasoning": "[detailed reasoning comparing candidates]", "final_answer": "[charge(s)]"}}"""


def _tokenize(text: str) -> list[str]:
    tokens = []
    for ch in text:
        if "一" <= ch <= "鿿":
            tokens.append(ch)
        elif ch.isalnum():
            tokens.append(ch.lower())
    return tokens


def _truncate_sentence(text: str, limit: int = TRUNC_CHARS) -> str:
    if len(text) <= limit:
        return text
    for i in range(limit, max(limit - 80, 0), -1):
        if text[i] in SENTENCE_ENDS:
            return text[: i + 1]
    return text[:limit]


def _normalize_answer(answer: str, known_labels: set[str]) -> str:
    parts = []
    for segment in answer.split(";"):
        segment = segment.strip()
        if not segment:
            continue
        for prefix in ["[罪名]", "[答案]"]:
            if segment.startswith(prefix):
                segment = segment[len(prefix) :]
        for suffix in ["<eoa>", "</eoa>"]:
            if segment.endswith(suffix):
                segment = segment[: -len(suffix)]
        segment = segment.strip()
        if not segment:
            continue
        if segment in known_labels:
            parts.append(segment)
            continue
        if segment.endswith("罪") and segment[:-1] in known_labels:
            parts.append(segment[:-1])
            continue
        parts.append(segment)
    return ";".join(parts)


class TwoPassNarrower(MemorySystem):

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self._known_labels: set[str] = set()
        self._label_to_indices: dict[str, list[int]] = defaultdict(list)
        self._index_dirty = True
        self._tf_docs: list[dict[str, int]] = []
        self._doc_lens: list[int] = []
        self._idf: dict[str, float] = {}
        self._avgdl: float = 1.0

    def _rebuild_index(self) -> None:
        if not self._index_dirty:
            return
        n = len(self.examples)
        self._tf_docs = []
        self._doc_lens = []
        self._label_to_indices = defaultdict(list)
        df: dict[str, int] = defaultdict(int)

        for i, ex in enumerate(self.examples):
            text = ex.get("raw_question", ex["input"])
            tokens = _tokenize(text)
            self._doc_lens.append(len(tokens))
            tf: dict[str, int] = {}
            for t in tokens:
                tf[t] = tf.get(t, 0) + 1
            self._tf_docs.append(tf)
            for t in set(tokens):
                df[t] += 1
            for label in ex["target"].split(";"):
                self._label_to_indices[label.strip()].append(i)

        self._avgdl = sum(self._doc_lens) / n if n else 1.0
        self._idf = {}
        for t, freq in df.items():
            self._idf[t] = math.log((n - freq + 0.5) / (freq + 0.5) + 1)
        self._index_dirty = False

    def _bm25_score(self, query_tokens: list[str], doc_idx: int) -> float:
        tf = self._tf_docs[doc_idx]
        dl = self._doc_lens[doc_idx]
        k1, b = 1.2, 0.75
        score = 0.0
        for t in query_tokens:
            if t not in tf:
                continue
            idf = self._idf.get(t, 0)
            term_tf = tf[t]
            score += idf * (term_tf * (k1 + 1)) / (
                term_tf + k1 * (1 - b + b * dl / self._avgdl)
            )
        return score

    def _stage1_narrow(self, input_text: str) -> list[str]:
        label_list = "、".join(sorted(self._known_labels))
        prompt = STAGE1_TEMPLATE.format(
            label_list=label_list,
            input=input_text,
            num_candidates=NUM_CANDIDATES,
        )
        response = self.call_llm(prompt)

        try:
            raw = extract_json_field(response, "top_labels")
            if raw.startswith("["):
                candidates = json.loads(raw)
            else:
                candidates = [s.strip().strip('"\'') for s in raw.split(",")]
        except (json.JSONDecodeError, ValueError):
            candidates = []

        valid = []
        for c in candidates:
            c = c.strip()
            if c in self._known_labels:
                valid.append(c)
            elif c.endswith("罪") and c[:-1] in self._known_labels:
                valid.append(c[:-1])
        return valid[:NUM_CANDIDATES] if valid else sorted(self._known_labels)[:NUM_CANDIDATES]

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        self._rebuild_index()

        if not self._known_labels:
            prompt = STAGE2_TEMPLATE.format(
                candidate_labels="（no labels learned yet）",
                examples_section="",
                input=input,
            )
            response = self.call_llm(prompt)
            answer = extract_json_field(response, "final_answer")
            return answer, {"full_response": response, "num_examples": 0, "stage": "cold_start"}

        candidates = self._stage1_narrow(input)

        query_tokens = _tokenize(input)
        candidate_indices: set[int] = set()
        for label in candidates:
            candidate_indices.update(self._label_to_indices.get(label, []))

        scored = []
        for idx in candidate_indices:
            scored.append((idx, self._bm25_score(query_tokens, idx)))
        scored.sort(key=lambda x: -x[1])

        candidate_labels_str = "、".join(candidates)
        overhead = len(candidate_labels_str) + 500
        example_budget = MAX_CHARS - overhead

        parts = []
        total = 0
        for idx, _ in scored:
            ex = self.examples[idx]
            question = _truncate_sentence(ex.get("raw_question", ex["input"]))
            part = f"Case: {question}\nCharge: {ex['target']}"
            if total + len(part) > example_budget:
                break
            parts.append(part)
            total += len(part) + 2

        if parts:
            examples_section = "**Examples for these charges:**\n\n" + "\n\n".join(parts)
        else:
            examples_section = ""

        prompt = STAGE2_TEMPLATE.format(
            candidate_labels=candidate_labels_str,
            examples_section=examples_section,
            input=input,
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        answer = _normalize_answer(answer, self._known_labels)
        return answer, {
            "full_response": response,
            "num_examples": len(parts),
            "num_candidates": len(candidates),
            "candidates": candidates,
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
            for label in r["ground_truth"].split(";"):
                self._known_labels.add(label.strip())
        self._index_dirty = True

    def get_state(self) -> str:
        return json.dumps({
            "examples": self.examples,
            "known_labels": sorted(self._known_labels),
        })

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._known_labels = set(data.get("known_labels", []))
        self._index_dirty = True
