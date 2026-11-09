"""Contrast-aware label description synthesis.

Builds on llm_distilled_guide but changes the synthesis mechanism: instead of
generating each label's description in isolation, provides the LLM with examples
from the 2 most text-similar neighbor labels. This produces descriptions that
highlight what DISTINGUISHES each label from its neighbors.

The frontier (llm_distilled_guide) only LLM-synthesizes descriptions for 31/134
labels (those with >=3 examples). The remaining 80 single-example labels get raw
snippets. This system synthesizes contrastive descriptions for ALL labels that
have a similar neighbor — even single-example labels — because the neighbor
context gives the LLM enough information to describe what's distinctive.

Key mechanism change: contrast-aware synthesis prompt (axis F).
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
MIN_NEIGHBOR_SIM = 0.08

CONTRAST_SYNTHESIS_PROMPT = """Below are case descriptions for the charge "{label}" and two similar but DIFFERENT charges.

**Cases for "{label}":**
{target_cases}

**Cases for similar charge "{neighbor1}":**
{neighbor1_cases}

**Cases for similar charge "{neighbor2}":**
{neighbor2_cases}

Write ONE sentence (under 80 characters, in Chinese) describing what makes "{label}" DIFFERENT from "{neighbor1}" and "{neighbor2}". Focus on the key distinguishing element.

Respond with just the sentence, nothing else."""

SOLO_SYNTHESIS_PROMPT = """Below are {count} case descriptions that all resulted in the charge "{label}".

{case_summaries}

Write ONE sentence (under 60 characters, in Chinese) describing the key distinguishing features of this charge based on these cases. Focus on what makes this charge DIFFERENT from similar charges.

Respond with just the sentence, nothing else."""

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


def _cosine_sim(a: dict[str, float], b: dict[str, float]) -> float:
    keys = set(a) & set(b)
    if not keys:
        return 0.0
    dot = sum(a[k] * b[k] for k in keys)
    na = sum(v ** 2 for v in a.values()) ** 0.5
    nb = sum(v ** 2 for v in b.values()) ** 0.5
    return dot / (na * nb) if na * nb > 0 else 0.0


class ContrastAwareSynthesis(MemorySystem):

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self._known_labels: set[str] = set()
        self._label_descriptions: dict[str, str] = {}
        self._label_examples: dict[str, list[str]] = defaultdict(list)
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

    def _compute_label_tfidf(self) -> dict[str, dict[str, float]]:
        label_tf: dict[str, dict[str, int]] = {}
        df: dict[str, int] = defaultdict(int)

        for label, texts in self._label_examples.items():
            combined = " ".join(texts)
            tokens = _tokenize(combined)
            tf: dict[str, int] = defaultdict(int)
            for t in tokens:
                tf[t] += 1
            label_tf[label] = dict(tf)
            for t in set(tf):
                df[t] += 1

        n = len(label_tf)
        idf = {t: math.log((n + 1) / (freq + 1)) for t, freq in df.items()}

        result = {}
        for label, tf in label_tf.items():
            total = sum(tf.values()) or 1
            result[label] = {t: (c / total) * idf.get(t, 0) for t, c in tf.items()}
        return result

    def _find_neighbors(
        self, label: str, label_tfidf: dict[str, dict[str, float]], top_k: int = 2
    ) -> list[str]:
        target_vec = label_tfidf.get(label, {})
        if not target_vec:
            return []
        sims = []
        for other, vec in label_tfidf.items():
            if other == label:
                continue
            sim = _cosine_sim(target_vec, vec)
            if sim > MIN_NEIGHBOR_SIM:
                sims.append((other, sim))
        sims.sort(key=lambda x: -x[1])
        return [s[0] for s in sims[:top_k]]

    def _distill_labels(self) -> None:
        if self._distilled:
            return

        label_tfidf = self._compute_label_tfidf()

        for label in sorted(self._known_labels):
            texts = self._label_examples.get(label, [])
            if not texts:
                self._label_descriptions[label] = ""
                continue

            neighbors = self._find_neighbors(label, label_tfidf)

            if len(neighbors) >= 2:
                target_cases = "\n".join(
                    f"{i+1}. {t[:120]}" for i, t in enumerate(texts[:3])
                )
                n1_texts = self._label_examples.get(neighbors[0], [])
                n2_texts = self._label_examples.get(neighbors[1], [])
                n1_cases = "\n".join(
                    f"{i+1}. {t[:120]}" for i, t in enumerate(n1_texts[:2])
                )
                n2_cases = "\n".join(
                    f"{i+1}. {t[:120]}" for i, t in enumerate(n2_texts[:2])
                )

                prompt = CONTRAST_SYNTHESIS_PROMPT.format(
                    label=label,
                    target_cases=target_cases,
                    neighbor1=neighbors[0],
                    neighbor1_cases=n1_cases,
                    neighbor2=neighbors[1],
                    neighbor2_cases=n2_cases,
                )
                response = self.call_llm(prompt).strip()
                if len(response) < 120:
                    self._label_descriptions[label] = response
                else:
                    self._label_descriptions[label] = _extract_snippet(texts[0])
            elif len(texts) >= 3:
                summaries = [f"{i+1}. {t[:150]}" for i, t in enumerate(texts[:5])]
                prompt = SOLO_SYNTHESIS_PROMPT.format(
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
                self._label_descriptions[label] = _extract_snippet(texts[0])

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
        scores = [
            (i, self._bm25_score(query_tokens, i)) for i in range(len(self.examples))
        ]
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
