"""Pairwise distinction guide with synthesized inter-label boundaries.

Builds on llm_distilled_guide by adding a second synthesis phase: after
generating per-label descriptions, identifies label pairs with high text
similarity (via centroid cosine) and uses the LLM to synthesize a concise
distinction note for each confusable pair.

Unlike confusion_contrastive (which tracks prediction errors — dead in offline
mode) or guide_contrastive_fusion (which adds bulky contrastive examples),
this system pre-synthesizes compact distinction notes from training data alone.
Each distinction note is ~40 chars, far cheaper than inline examples.

Key mechanism: text-similarity-based confusable pair detection + LLM-synthesized
pairwise distinction notes as a new memory structure.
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
MIN_EXAMPLES_FOR_PAIR = 2
MAX_DISTINCTION_PAIRS = 20

SYNTHESIS_PROMPT = """Below are {count} case descriptions that all resulted in the charge "{label}".

{case_summaries}

Write ONE sentence (under 60 characters, in Chinese) describing the key distinguishing features of this charge based on these cases. Focus on what makes this charge DIFFERENT from similar charges.

Respond with just the sentence, nothing else."""

DISTINCTION_PROMPT = """These two criminal charges are often confused:

Charge A: {label_a}
{desc_a}
Example cases for A:
{examples_a}

Charge B: {label_b}
{desc_b}
Example cases for B:
{examples_b}

Write ONE sentence (under 80 characters, in Chinese) explaining the KEY DIFFERENCE between these two charges. Focus on what distinguishes A from B.

Respond with just the sentence, nothing else."""

PROMPT_TEMPLATE = """You are classifying criminal cases.

**Classification guide (charge → key features):**
{guide_section}

{distinction_section}

{examples_section}

**New case to classify:**
{input}

**Rules:**
- Your answer MUST use EXACT charge names from the guide above
- If multiple charges apply, separate them with semicolons
- Pay attention to the distinction notes for commonly confused charges
- Use the guide to understand what distinguishes each charge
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


def _cosine_similarity(a: dict[str, float], b: dict[str, float]) -> float:
    keys = set(a) & set(b)
    if not keys:
        return 0.0
    dot = sum(a[k] * b[k] for k in keys)
    na = sum(v ** 2 for v in a.values()) ** 0.5
    nb = sum(v ** 2 for v in b.values()) ** 0.5
    return dot / (na * nb) if na * nb > 0 else 0.0


class PairwiseDistinctionGuide(MemorySystem):

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self._known_labels: set[str] = set()
        self._label_descriptions: dict[str, str] = {}
        self._label_examples: dict[str, list[str]] = defaultdict(list)
        self._distinction_notes: dict[str, str] = {}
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

    def _compute_label_centroids(self) -> dict[str, dict[str, float]]:
        centroids: dict[str, dict[str, float]] = {}
        for label, texts in self._label_examples.items():
            if len(texts) < MIN_EXAMPLES_FOR_PAIR:
                continue
            tf_sum: dict[str, float] = defaultdict(float)
            for text in texts:
                tokens = _tokenize(text)
                if not tokens:
                    continue
                text_tf: dict[str, int] = defaultdict(int)
                for t in tokens:
                    text_tf[t] += 1
                for t, c in text_tf.items():
                    tf_sum[t] += c / len(tokens)
            for t in tf_sum:
                tf_sum[t] /= len(texts)
            centroids[label] = dict(tf_sum)
        return centroids

    def _find_confusable_pairs(
        self, centroids: dict[str, dict[str, float]]
    ) -> list[tuple[str, str, float]]:
        labels = sorted(centroids.keys())
        pairs = []
        for i in range(len(labels)):
            for j in range(i + 1, len(labels)):
                sim = _cosine_similarity(centroids[labels[i]], centroids[labels[j]])
                if sim > 0.6:
                    pairs.append((labels[i], labels[j], sim))
        pairs.sort(key=lambda x: -x[2])
        return pairs[:MAX_DISTINCTION_PAIRS]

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

        centroids = self._compute_label_centroids()
        confusable = self._find_confusable_pairs(centroids)

        for label_a, label_b, sim in confusable:
            texts_a = self._label_examples.get(label_a, [])
            texts_b = self._label_examples.get(label_b, [])
            examples_a = "\n".join(f"- {t[:100]}" for t in texts_a[:3])
            examples_b = "\n".join(f"- {t[:100]}" for t in texts_b[:3])
            desc_a = self._label_descriptions.get(label_a, "")
            desc_b = self._label_descriptions.get(label_b, "")

            prompt = DISTINCTION_PROMPT.format(
                label_a=label_a,
                label_b=label_b,
                desc_a=f"Features: {desc_a}" if desc_a else "(no description)",
                desc_b=f"Features: {desc_b}" if desc_b else "(no description)",
                examples_a=examples_a,
                examples_b=examples_b,
            )
            response = self.call_llm(prompt).strip()
            if len(response) < 120:
                key = f"{label_a}||{label_b}"
                self._distinction_notes[key] = response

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

    def _build_distinction_section(self, query_tokens: list[str]) -> str:
        if not self._distinction_notes:
            return ""

        label_to_indices: dict[str, list[int]] = defaultdict(list)
        for i, ex in enumerate(self.examples):
            for label in ex["target"].split(";"):
                label_to_indices[label.strip()].append(i)

        label_scores: dict[str, float] = {}
        for label, indices in label_to_indices.items():
            if indices:
                label_scores[label] = max(
                    self._bm25_score(query_tokens, i) for i in indices
                )

        top_labels = {
            l for l, _ in sorted(label_scores.items(), key=lambda x: -x[1])[:30]
        }

        relevant_notes = []
        for key, note in self._distinction_notes.items():
            label_a, label_b = key.split("||")
            if label_a in top_labels or label_b in top_labels:
                relevant_notes.append(f"⚠ {label_a} vs {label_b}: {note}")

        if relevant_notes:
            return (
                "**Commonly confused charges (key differences):**\n"
                + "\n".join(relevant_notes[:8])
            )
        return ""

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        self._distill_labels()
        self._rebuild_index()

        guide_section = self._build_guide_section()

        if not self.examples:
            prompt = PROMPT_TEMPLATE.format(
                guide_section=guide_section,
                distinction_section="",
                examples_section="",
                input=input,
            )
            response = self.call_llm(prompt)
            answer = extract_json_field(response, "final_answer")
            answer = _normalize_answer(answer, self._known_labels)
            return answer, {"full_response": response, "num_examples": 0}

        query_tokens = _tokenize(input)
        distinction_section = self._build_distinction_section(query_tokens)

        overhead = len(guide_section) + len(distinction_section) + 600
        example_budget = MAX_CHARS - overhead

        scores = [
            (i, self._bm25_score(query_tokens, i)) for i in range(len(self.examples))
        ]
        scores.sort(key=lambda x: -x[1])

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
            distinction_section=distinction_section,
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
            "num_distinction_notes": len(self._distinction_notes),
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
            "distinction_notes": self._distinction_notes,
            "distilled": self._distilled,
        })

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._known_labels = set(data.get("known_labels", []))
        self._label_descriptions = data.get("label_descriptions", {})
        self._distinction_notes = data.get("distinction_notes", {})
        self._distilled = data.get("distilled", False)
        self._label_examples = defaultdict(list)
        for ex in self.examples:
            raw_text = ex.get("raw_question", ex["input"])
            for label in ex["target"].split(";"):
                self._label_examples[label.strip()].append(raw_text)
        self._index_dirty = True
