"""Keyword-guided retrieval with active guide participation.

Builds on llm_distilled_guide but changes how the guide interacts with retrieval.
During synthesis, extracts discriminative keywords per label alongside the
description. At prediction time, these keywords actively participate in retrieval
scoring: examples whose label keywords overlap with the query get a bonus.

In the frontier, the guide is purely for display — it sits in the prompt but
doesn't influence which examples are retrieved. This system makes the guide
an active part of retrieval, biasing example selection toward labels whose
characteristic vocabulary appears in the query.

Key mechanism change: guide-active retrieval (axis B+C).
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
KEYWORD_BOOST = 0.3

KEYWORD_SYNTHESIS_PROMPT = """Below are {count} case descriptions that all resulted in the charge "{label}".

{case_summaries}

Respond with TWO lines, nothing else:
1. ONE sentence (under 60 characters, in Chinese) describing the key distinguishing features of this charge.
2. 3-5 discriminative keywords (Chinese characters/terms) that are UNIQUE to this charge type, separated by commas. Pick words that appear in these cases but would NOT appear in other charge types.

Example format:
Description: 涉及非法使用他人信用卡进行消费或套现
Keywords: 信用卡,冒用,透支,持卡人"""

PROMPT_TEMPLATE = """You are classifying criminal cases.

**Classification guide (charge → key features):**
{guide_section}

{examples_section}

**New case to classify:**
{input}

**Rules:**
- Your answer MUST use EXACT charge names from the guide above
- If multiple charges apply, separate them with semicolons
- Use the guide to understand what distinguishes each charge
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


def _parse_keyword_response(response: str) -> tuple[str, list[str]]:
    """Parse LLM response into (description, keywords)."""
    lines = [l.strip() for l in response.strip().split("\n") if l.strip()]
    description = ""
    keywords = []

    for line in lines:
        lower = line.lower()
        if lower.startswith("description:") or lower.startswith("描述:") or lower.startswith("描述："):
            description = line.split(":", 1)[-1].split("：", 1)[-1].strip()
        elif lower.startswith("keywords:") or lower.startswith("关键词:") or lower.startswith("关键词："):
            kw_str = line.split(":", 1)[-1].split("：", 1)[-1].strip()
            keywords = [k.strip() for k in kw_str.replace("，", ",").split(",") if k.strip()]

    if not description and lines:
        description = lines[0]
        if description.lower().startswith("description:"):
            description = description.split(":", 1)[-1].strip()

    return description, keywords


class KeywordGuidedRetrieval(MemorySystem):

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self._known_labels: set[str] = set()
        self._label_descriptions: dict[str, str] = {}
        self._label_keywords: dict[str, list[str]] = {}
        self._label_examples: dict[str, list[str]] = defaultdict(list)
        self._example_labels: list[set[str]] = []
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
        self._example_labels = []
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
            labels = {l.strip() for l in ex["target"].split(";")}
            self._example_labels.append(labels)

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

    def _keyword_label_scores(self, query_text: str) -> dict[str, float]:
        """Score each label by how many of its keywords appear in the query."""
        scores: dict[str, float] = {}
        for label, keywords in self._label_keywords.items():
            if not keywords:
                continue
            matches = sum(1 for kw in keywords if kw in query_text)
            if matches > 0:
                scores[label] = matches / len(keywords)
        return scores

    def _distill_labels(self) -> None:
        if self._distilled:
            return

        for label in sorted(self._known_labels):
            texts = self._label_examples.get(label, [])
            if len(texts) >= MIN_EXAMPLES_FOR_SYNTHESIS:
                summaries = [f"{i+1}. {t[:150]}" for i, t in enumerate(texts[:5])]
                prompt = KEYWORD_SYNTHESIS_PROMPT.format(
                    count=min(len(texts), 5),
                    label=label,
                    case_summaries="\n".join(summaries),
                )
                response = self.call_llm(prompt).strip()
                desc, keywords = _parse_keyword_response(response)
                if desc and len(desc) < 100:
                    self._label_descriptions[label] = desc
                else:
                    self._label_descriptions[label] = _extract_snippet(texts[0])
                self._label_keywords[label] = keywords[:5]
            else:
                if texts:
                    self._label_descriptions[label] = _extract_snippet(texts[0])
                else:
                    self._label_descriptions[label] = ""
                self._label_keywords[label] = []

        self._distilled = True

    def _build_guide_section(self) -> str:
        if not self._label_descriptions:
            return "（no labels learned yet）"
        lines = []
        for label in sorted(self._label_descriptions):
            desc = self._label_descriptions[label]
            if desc:
                lines.append(f"{label}: {desc}")
            else:
                lines.append(label)
        return "\n".join(lines)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        self._distill_labels()
        self._rebuild_index()

        guide_section = self._build_guide_section()

        if not self.examples:
            prompt = PROMPT_TEMPLATE.format(
                guide_section=guide_section,
                examples_section="",
                input=input,
            )
            response = self.call_llm(prompt)
            answer = extract_json_field(response, "final_answer")
            answer = _normalize_answer(answer, self._known_labels)
            return answer, {"full_response": response, "num_examples": 0}

        query_tokens = _tokenize(input)
        raw_input = input

        label_kw_scores = self._keyword_label_scores(raw_input)

        scores = []
        for i in range(len(self.examples)):
            bm25 = self._bm25_score(query_tokens, i)
            kw_bonus = 0.0
            if label_kw_scores:
                ex_labels = self._example_labels[i]
                for lab in ex_labels:
                    if lab in label_kw_scores:
                        kw_bonus = max(kw_bonus, label_kw_scores[lab])
            combined = bm25 * (1.0 + KEYWORD_BOOST * kw_bonus)
            scores.append((i, combined))

        scores.sort(key=lambda x: -x[1])

        overhead = len(guide_section) + 500
        example_budget = MAX_CHARS - overhead

        parts = []
        total = 0
        for idx, _ in scores:
            ex = self.examples[idx]
            question = _truncate_sentence(ex.get("raw_question", ex["input"]))
            part = f"Case: {question}\nCharge: {ex['target']}"
            if total + len(part) > example_budget:
                break
            parts.append(part)
            total += len(part) + 2

        if parts:
            examples_section = "**Reference cases:**\n\n" + "\n\n".join(parts)
        else:
            examples_section = ""

        prompt = PROMPT_TEMPLATE.format(
            guide_section=guide_section,
            examples_section=examples_section,
            input=input,
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        answer = _normalize_answer(answer, self._known_labels)
        return answer, {
            "full_response": response,
            "num_examples": len(parts),
            "guide_size": len(guide_section),
            "keyword_labels_matched": len(label_kw_scores),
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
            "label_keywords": self._label_keywords,
            "distilled": self._distilled,
        })

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._known_labels = set(data.get("known_labels", []))
        self._label_descriptions = data.get("label_descriptions", {})
        self._label_keywords = data.get("label_keywords", {})
        self._distilled = data.get("distilled", False)
        self._label_examples = defaultdict(list)
        for ex in self.examples:
            raw_text = ex.get("raw_question", ex["input"])
            for label in ex["target"].split(";"):
                self._label_examples[label.strip()].append(raw_text)
        self._index_dirty = True
