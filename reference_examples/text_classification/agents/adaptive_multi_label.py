"""Adaptive truncation with multi-label co-occurrence signals.

Two novel mechanisms combined:
1. Adaptive truncation: compress examples from well-represented labels (150
   chars) while preserving full length for underrepresented labels (300 chars).
   This fits ~5 more unique labels into the context budget.
2. Multi-label co-occurrence: during training, build a matrix of which labels
   frequently co-occur. Include a compact "common charge combinations" section
   in the prompt to help the model recognize multi-label cases.

Key mechanisms: variable-length context allocation per example (axis D) and
co-occurrence memory structure (axis B), both activating in offline mode.
"""

import json
import math
from collections import Counter, defaultdict
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
TRUNC_SHORT = 150
TRUNC_NORMAL = 300
LABEL_COVERAGE_THRESHOLD = 2
SENTENCE_ENDS = set("。！？；.!?;\n")
MAX_COOCCUR_LINES = 8

PROMPT_TEMPLATE = """You are classifying criminal cases.

**All possible charges (罪名):**
{label_list}

{cooccur_section}

{examples_section}

**New case to classify:**
{input}

**Rules:**
- Your answer MUST use EXACT charge names from the list above
- If multiple charges apply, separate them with semicolons
- Check if this case involves MULTIPLE charges — review the common combinations above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[charge(s) exactly as listed above]"}}"""


def _tokenize(text: str) -> list[str]:
    tokens = []
    for ch in text:
        if "一" <= ch <= "鿿":
            tokens.append(ch)
        elif ch.isalnum():
            tokens.append(ch.lower())
    return tokens


def _truncate_sentence(text: str, limit: int = TRUNC_NORMAL) -> str:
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
                segment = segment[len(prefix):]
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


class AdaptiveMultiLabel(MemorySystem):

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self._known_labels: set[str] = set()
        self._cooccurrence: Counter = Counter()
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
        df: dict[str, int] = defaultdict(int)

        for ex in self.examples:
            text = ex.get("raw_question", ex["input"])
            tokens = _tokenize(text)
            self._doc_lens.append(len(tokens))
            tf: dict[str, int] = {}
            for t in tokens:
                tf[t] = tf.get(t, 0) + 1
            self._tf_docs.append(tf)
            for t in set(tokens):
                df[t] += 1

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

    def _build_cooccur_section(self) -> str:
        if not self._cooccurrence:
            return ""
        lines = []
        for pair, count in self._cooccurrence.most_common(MAX_COOCCUR_LINES):
            label_a, label_b = pair
            lines.append(f"- {label_a} + {label_b} ({count}×)")
        if not lines:
            return ""
        return "**Common charge combinations:**\n" + "\n".join(lines)

    def _select_with_adaptive_trunc(
        self, query_tokens: list[str], budget: int
    ) -> list[str]:
        """Select examples using BM25, with adaptive truncation."""
        if not self.examples:
            return []

        scores = [
            (i, self._bm25_score(query_tokens, i)) for i in range(len(self.examples))
        ]
        scores.sort(key=lambda x: -x[1])

        label_count: Counter = Counter()
        parts = []
        total = 0

        for idx, _ in scores:
            ex = self.examples[idx]
            target_labels = [l.strip() for l in ex["target"].split(";") if l.strip()]

            all_covered = all(
                label_count[l] >= LABEL_COVERAGE_THRESHOLD for l in target_labels
            )
            limit = TRUNC_SHORT if all_covered else TRUNC_NORMAL

            question = _truncate_sentence(
                ex.get("raw_question", ex["input"]), limit
            )
            part = f"Case: {question}\nCharge: {ex['target']}"
            if total + len(part) > budget:
                break
            parts.append(part)
            total += len(part) + 2

            for l in target_labels:
                label_count[l] += 1

        return parts

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        self._rebuild_index()

        label_list = (
            "、".join(sorted(self._known_labels))
            if self._known_labels
            else "（no labels learned yet）"
        )
        cooccur_section = self._build_cooccur_section()

        if not self.examples:
            prompt = PROMPT_TEMPLATE.format(
                label_list=label_list,
                cooccur_section="",
                examples_section="",
                input=input,
            )
            response = self.call_llm(prompt)
            answer = extract_json_field(response, "final_answer")
            answer = _normalize_answer(answer, self._known_labels)
            return answer, {"full_response": response, "num_examples": 0}

        query_tokens = _tokenize(input)

        overhead = len(label_list) + len(cooccur_section) + 500
        example_budget = MAX_CHARS - overhead

        parts = self._select_with_adaptive_trunc(query_tokens, example_budget)

        if parts:
            examples_section = "**Reference cases:**\n\n" + "\n\n".join(parts)
        else:
            examples_section = ""

        prompt = PROMPT_TEMPLATE.format(
            label_list=label_list,
            cooccur_section=cooccur_section,
            examples_section=examples_section,
            input=input,
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        answer = _normalize_answer(answer, self._known_labels)
        return answer, {
            "full_response": response,
            "num_examples": len(parts),
            "num_cooccur_pairs": len(self._cooccurrence),
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)

            target_labels = sorted(
                set(l.strip() for l in r["ground_truth"].split(";") if l.strip())
            )
            for label in target_labels:
                self._known_labels.add(label)

            if len(target_labels) > 1:
                for i in range(len(target_labels)):
                    for j in range(i + 1, len(target_labels)):
                        pair = (target_labels[i], target_labels[j])
                        self._cooccurrence[pair] += 1

        self._index_dirty = True

    def get_state(self) -> str:
        cooccur_list = [
            {"pair": list(pair), "count": count}
            for pair, count in self._cooccurrence.items()
        ]
        return json.dumps({
            "examples": self.examples,
            "known_labels": sorted(self._known_labels),
            "cooccurrence": cooccur_list,
        })

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._known_labels = set(data.get("known_labels", []))
        self._cooccurrence = Counter()
        for entry in data.get("cooccurrence", []):
            pair = tuple(entry["pair"])
            self._cooccurrence[pair] = entry["count"]
        self._index_dirty = True
