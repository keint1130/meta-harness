"""Grouped-by-label prompt architecture.

Instead of presenting BM25-retrieved examples in a flat ranked list, groups
them by their charge label. Each label gets an inline section header, making
within-label patterns visible to the LLM. This also saves ~400 chars per
query (by eliminating redundant per-example "Charge:" lines), allowing more
examples to fit in the context.

Key mechanism: prompt restructuring from flat example list to label-grouped
sections, preserving BM25 relevance ordering within each group.
"""

import json
import math
from collections import defaultdict
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
TRUNC_CHARS = 300
SENTENCE_ENDS = set("。！？；.!?;\n")

PROMPT_TEMPLATE = """You are classifying criminal cases.

**All possible charges (罪名):**
{label_list}

{examples_section}

**New case to classify:**
{input}

**Rules:**
- Your answer MUST use EXACT charge names from the list above
- If multiple charges apply, separate them with semicolons
- Study the grouped reference cases above — cases under the same charge share common patterns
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


class GroupedByLabel(MemorySystem):

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self._known_labels: set[str] = set()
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

    def _build_grouped_section(self, query_tokens: list[str], budget: int) -> tuple[str, int]:
        """Select BM25 examples and group them by label."""
        if not self.examples:
            return "", 0

        scores = [
            (i, self._bm25_score(query_tokens, i)) for i in range(len(self.examples))
        ]
        scores.sort(key=lambda x: -x[1])

        selected: list[tuple[int, float]] = []
        total = 0
        labels_seen: set[str] = set()
        for idx, sc in scores:
            ex = self.examples[idx]
            label = ex["target"]
            question = _truncate_sentence(ex.get("raw_question", ex["input"]))
            header_cost = (len(label) + 6) if label not in labels_seen else 0
            part_len = len(question) + 4 + header_cost
            if total + part_len > budget:
                break
            selected.append((idx, sc))
            total += part_len
            labels_seen.add(label)

        groups: dict[str, list[tuple[str, float]]] = defaultdict(list)
        for idx, sc in selected:
            ex = self.examples[idx]
            label = ex["target"]
            text = _truncate_sentence(ex.get("raw_question", ex["input"]))
            groups[label].append((text, sc))

        group_max_score: dict[str, float] = {}
        for label, cases in groups.items():
            group_max_score[label] = max(sc for _, sc in cases)
        sorted_labels = sorted(groups.keys(), key=lambda l: -group_max_score[l])

        sections = []
        count = 0
        for label in sorted_labels:
            cases = groups[label]
            cases.sort(key=lambda x: -x[1])
            section = f"【{label}】"
            for text, _ in cases:
                section += f"\n  {text}"
                count += 1
            sections.append(section)

        return "\n\n".join(sections), count

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        self._rebuild_index()

        label_list = "、".join(sorted(self._known_labels)) if self._known_labels else "（no labels learned yet）"

        if not self.examples:
            prompt = PROMPT_TEMPLATE.format(
                label_list=label_list,
                examples_section="",
                input=input,
            )
            response = self.call_llm(prompt)
            answer = extract_json_field(response, "final_answer")
            answer = _normalize_answer(answer, self._known_labels)
            return answer, {"full_response": response, "num_examples": 0}

        query_tokens = _tokenize(input)

        overhead = len(label_list) + 500
        example_budget = MAX_CHARS - overhead

        grouped_section, num_examples = self._build_grouped_section(
            query_tokens, example_budget
        )

        if grouped_section:
            examples_section = "**Reference cases (grouped by charge):**\n\n" + grouped_section
        else:
            examples_section = ""

        prompt = PROMPT_TEMPLATE.format(
            label_list=label_list,
            examples_section=examples_section,
            input=input,
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        answer = _normalize_answer(answer, self._known_labels)
        return answer, {
            "full_response": response,
            "num_examples": num_examples,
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
