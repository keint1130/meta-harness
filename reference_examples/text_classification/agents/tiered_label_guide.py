"""Tiered label guide with query-adaptive context allocation.

Builds on llm_distilled_guide but changes how the context budget is allocated.
Instead of a uniform guide section (all 134 labels get equal space) followed by
BM25 examples, this system ranks labels by query relevance using label-level
BM25 scoring, then allocates context in tiers:

- Tier 1 (top 15 labels): Full guide description + 1 dedicated example each
- Tier 2 (next 35 labels): Guide description only
- Tier 3 (remaining ~84 labels): Names only, compactly listed

This concentrates context budget on the labels most likely to be relevant,
freeing ~2-3K chars for additional BM25 examples.

Key mechanism: label-level BM25 scoring (max doc score per label) drives a
tiered prompt architecture that adapts to each query.
"""

import json
import math
from collections import defaultdict
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
TRUNC_CHARS = 300
SNIPPET_CHARS = 50
SENTENCE_ENDS = set("。！？；.!?;\n")
MIN_EXAMPLES_FOR_SYNTHESIS = 3

TIER1_SIZE = 15
TIER2_SIZE = 35

SYNTHESIS_PROMPT = """Below are {count} case descriptions that all resulted in the charge "{label}".

{case_summaries}

Write ONE sentence (under 60 characters, in Chinese) describing the key distinguishing features of this charge based on these cases. Focus on what makes this charge DIFFERENT from similar charges.

Respond with just the sentence, nothing else."""

PROMPT_TEMPLATE = """You are classifying criminal cases.

**Most likely charges (with key features and example cases):**
{tier1_section}

**Other possible charges (with key features):**
{tier2_section}

**Remaining charges:**
{tier3_section}

{examples_section}

**New case to classify:**
{input}

**Rules:**
- Your answer MUST use EXACT charge names from the lists above
- If multiple charges apply, separate them with semicolons
- Focus first on the "most likely" charges but consider all categories
- Use the reference cases for detailed matching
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


def _extract_snippet(text: str, limit: int = SNIPPET_CHARS) -> str:
    s = text.strip()
    for prefix in ["事实:", "事实：", "经审理查明，", "经审理查明:"]:
        if s.startswith(prefix):
            s = s[len(prefix):].lstrip()
    s = s.lstrip("\n\r\t ")
    if len(s) <= limit:
        return s
    for i in range(limit, max(limit - 20, 0), -1):
        if s[i] in SENTENCE_ENDS:
            return s[: i + 1]
    return s[:limit] + "…"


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


class TieredLabelGuide(MemorySystem):

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self._known_labels: set[str] = set()
        self._label_descriptions: dict[str, str] = {}
        self._label_examples: dict[str, list[str]] = defaultdict(list)
        self._label_to_indices: dict[str, list[int]] = defaultdict(list)
        self._distilled = False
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

    def _rank_labels_by_query(self, query_tokens: list[str]) -> list[tuple[str, float]]:
        """Rank all known labels by their max BM25 score against the query."""
        label_scores: dict[str, float] = {}
        for label, indices in self._label_to_indices.items():
            if indices:
                label_scores[label] = max(
                    self._bm25_score(query_tokens, i) for i in indices
                )
            else:
                label_scores[label] = 0.0
        for label in self._known_labels:
            if label not in label_scores:
                label_scores[label] = 0.0
        return sorted(label_scores.items(), key=lambda x: -x[1])

    def _distill_labels(self) -> None:
        if self._distilled:
            return

        for label in sorted(self._known_labels):
            texts = self._label_examples.get(label, [])
            if len(texts) >= MIN_EXAMPLES_FOR_SYNTHESIS:
                summaries = []
                for i, text in enumerate(texts[:5]):
                    snippet = text[:150]
                    summaries.append(f"{i+1}. {snippet}")

                prompt = SYNTHESIS_PROMPT.format(
                    count=min(len(texts), 5),
                    label=label,
                    case_summaries="\n".join(summaries),
                )
                response = self.call_llm(prompt).strip()
                if len(response) < 100:
                    self._label_descriptions[label] = response
                else:
                    self._label_descriptions[label] = _extract_snippet(texts[0])
            else:
                if texts:
                    self._label_descriptions[label] = _extract_snippet(texts[0])
                else:
                    self._label_descriptions[label] = ""

        self._distilled = True

    def _build_tiered_sections(
        self, query_tokens: list[str]
    ) -> tuple[str, str, str, set[int]]:
        """Build tier1, tier2, tier3 guide sections and return dedicated example indices."""
        ranked_labels = self._rank_labels_by_query(query_tokens)

        tier1_labels = [l for l, _ in ranked_labels[:TIER1_SIZE]]
        tier2_labels = [l for l, _ in ranked_labels[TIER1_SIZE:TIER1_SIZE + TIER2_SIZE]]
        tier3_labels = [l for l, _ in ranked_labels[TIER1_SIZE + TIER2_SIZE:]]

        dedicated_indices: set[int] = set()
        tier1_lines = []
        for label in tier1_labels:
            desc = self._label_descriptions.get(label, "")
            line = f"{label}: {desc}" if desc else label
            indices = self._label_to_indices.get(label, [])
            if indices:
                best_idx = max(indices, key=lambda i: self._bm25_score(query_tokens, i))
                ex = self.examples[best_idx]
                snippet = _truncate_sentence(
                    ex.get("raw_question", ex["input"]), 150
                )
                line += f"\n  Example: {snippet}"
                dedicated_indices.add(best_idx)
            tier1_lines.append(line)

        tier2_lines = []
        for label in tier2_labels:
            desc = self._label_descriptions.get(label, "")
            tier2_lines.append(f"{label}: {desc}" if desc else label)

        tier3_section = "、".join(tier3_labels) if tier3_labels else ""

        return (
            "\n".join(tier1_lines),
            "\n".join(tier2_lines),
            tier3_section,
            dedicated_indices,
        )

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        self._distill_labels()
        self._rebuild_index()

        if not self.examples:
            guide = "\n".join(
                f"{l}: {self._label_descriptions.get(l, '')}"
                for l in sorted(self._known_labels)
            )
            prompt = PROMPT_TEMPLATE.format(
                tier1_section="(no examples yet)",
                tier2_section="",
                tier3_section=guide or "(no labels learned yet)",
                examples_section="",
                input=input,
            )
            response = self.call_llm(prompt)
            answer = extract_json_field(response, "final_answer")
            answer = _normalize_answer(answer, self._known_labels)
            return answer, {"full_response": response, "num_examples": 0}

        query_tokens = _tokenize(input)
        tier1_sec, tier2_sec, tier3_sec, dedicated = self._build_tiered_sections(
            query_tokens
        )

        overhead = len(tier1_sec) + len(tier2_sec) + len(tier3_sec) + 600
        example_budget = MAX_CHARS - overhead

        scores = [
            (i, self._bm25_score(query_tokens, i)) for i in range(len(self.examples))
        ]
        scores.sort(key=lambda x: -x[1])

        parts = []
        total = 0
        for idx, _ in scores:
            if idx in dedicated:
                continue
            ex = self.examples[idx]
            question = _truncate_sentence(ex.get("raw_question", ex["input"]))
            part = f"Case: {question}\nCharge: {ex['target']}"
            if total + len(part) > example_budget:
                break
            parts.append(part)
            total += len(part) + 2

        if parts:
            examples_section = "**Additional reference cases:**\n\n" + "\n\n".join(parts)
        else:
            examples_section = ""

        prompt = PROMPT_TEMPLATE.format(
            tier1_section=tier1_sec,
            tier2_section=tier2_sec,
            tier3_section=tier3_sec,
            examples_section=examples_section,
            input=input,
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        answer = _normalize_answer(answer, self._known_labels)
        return answer, {
            "full_response": response,
            "num_examples": len(parts) + len(dedicated),
            "guide_tiers": f"{TIER1_SIZE}/{TIER2_SIZE}/{len(self._known_labels) - TIER1_SIZE - TIER2_SIZE}",
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)

            raw_text = r.get("raw_question", r["input"])
            for label in r["ground_truth"].split(";"):
                label = label.strip()
                self._known_labels.add(label)
                self._label_examples[label].append(raw_text)

        self._index_dirty = True

    def get_state(self) -> str:
        return json.dumps({
            "examples": self.examples,
            "known_labels": sorted(self._known_labels),
            "label_descriptions": self._label_descriptions,
            "distilled": self._distilled,
        })

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._known_labels = set(data.get("known_labels", []))
        self._label_descriptions = data.get("label_descriptions", {})
        self._distilled = data.get("distilled", False)
        self._label_examples = defaultdict(list)
        for ex in self.examples:
            raw_text = ex.get("raw_question", ex["input"])
            for label in ex["target"].split(";"):
                self._label_examples[label.strip()].append(raw_text)
        self._index_dirty = True
