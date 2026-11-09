"""Fuses LLM-distilled label guide with confusion-aware contrastive retrieval.

Combines the two strongest mechanisms discovered:
1. LLM-synthesized per-label descriptions (from llm_distilled_guide, 50%)
2. Confusion-tracking contrastive pair selection (from confusion_contrastive, 46%)

The guide provides semantic anchors for all labels. The confusion tracker
identifies misclassified label pairs during training and adds explicit
contrastive examples with disambiguation cues at prediction time.

Key mechanism: fusion of two complementary prompt components — semantic
guide section for label understanding + confusion-aware contrastive section
for disambiguation of commonly confused charges.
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
TOP_K_FOR_CONFUSION = 10
MAX_CONTRAST_PAIRS = 4

SYNTHESIS_PROMPT = """Below are {count} case descriptions that all resulted in the charge "{label}".

{case_summaries}

Write ONE sentence (under 60 characters, in Chinese) describing the key distinguishing features of this charge based on these cases. Focus on what makes this charge DIFFERENT from similar charges.

Respond with just the sentence, nothing else."""

PROMPT_TEMPLATE = """You are classifying criminal cases.

**Classification guide (charge → key features):**
{guide_section}

{contrast_section}

{examples_section}

**New case to classify:**
{input}

**Rules:**
- Your answer MUST use EXACT charge names from the guide above
- If multiple charges apply, separate them with semicolons
- Pay careful attention to any disambiguation notes above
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


class GuideContrastiveFusion(MemorySystem):

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self._known_labels: set[str] = set()
        self._label_descriptions: dict[str, str] = {}
        self._label_examples: dict[str, list[str]] = defaultdict(list)
        self._confusion: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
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

    def _distill_labels(self) -> None:
        if self._distilled:
            return
        for label in sorted(self._known_labels):
            texts = self._label_examples.get(label, [])
            if len(texts) >= MIN_EXAMPLES_FOR_SYNTHESIS:
                summaries = []
                for i, text in enumerate(texts[:5]):
                    summaries.append(f"{i+1}. {text[:150]}")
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

    def _get_confusable_labels(self, candidate_labels: set[str]) -> list[tuple[str, str, int]]:
        pairs = []
        for label in candidate_labels:
            if label in self._confusion:
                for wrong, count in self._confusion[label].items():
                    pairs.append((label, wrong, count))
            for truth, preds in self._confusion.items():
                if label in preds:
                    pairs.append((truth, label, preds[label]))
        pairs.sort(key=lambda x: -x[2])
        seen = set()
        unique = []
        for truth, wrong, count in pairs:
            key = tuple(sorted([truth, wrong]))
            if key not in seen:
                seen.add(key)
                unique.append((truth, wrong, count))
        return unique[:MAX_CONTRAST_PAIRS]

    def _build_contrast_section(
        self, confusable_pairs: list[tuple[str, str, int]], query_tokens: list[str]
    ) -> tuple[str, set[int]]:
        if not confusable_pairs:
            return "", set()
        used_indices: set[int] = set()
        sections = []
        for label_a, label_b, count in confusable_pairs:
            examples_a = self._label_to_indices.get(label_a, [])
            examples_b = self._label_to_indices.get(label_b, [])
            if not examples_a or not examples_b:
                continue
            best_a = max(examples_a, key=lambda i: self._bm25_score(query_tokens, i))
            best_b = max(examples_b, key=lambda i: self._bm25_score(query_tokens, i))
            ex_a = self.examples[best_a]
            ex_b = self.examples[best_b]
            text_a = _truncate_sentence(ex_a.get("raw_question", ex_a["input"]), 200)
            text_b = _truncate_sentence(ex_b.get("raw_question", ex_b["input"]), 200)
            desc_a = self._label_descriptions.get(label_a, "")
            desc_b = self._label_descriptions.get(label_b, "")
            section = (
                f"⚠ '{label_a}' vs '{label_b}' (commonly confused):\n"
                f"  {label_a} ({desc_a}): {text_a}\n"
                f"  {label_b} ({desc_b}): {text_b}"
            )
            sections.append(section)
            used_indices.add(best_a)
            used_indices.add(best_b)
        if sections:
            return "**Disambiguation (commonly confused charges):**\n" + "\n\n".join(sections), used_indices
        return "", set()

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        self._distill_labels()
        self._rebuild_index()

        guide_section = self._build_guide_section()

        if not self.examples:
            prompt = PROMPT_TEMPLATE.format(
                guide_section=guide_section,
                contrast_section="",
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

        top_labels: set[str] = set()
        for idx, _ in scores[:TOP_K_FOR_CONFUSION]:
            for label in self.examples[idx]["target"].split(";"):
                top_labels.add(label.strip())

        confusable = self._get_confusable_labels(top_labels)
        contrast_section, contrast_indices = self._build_contrast_section(confusable, query_tokens)

        overhead = len(guide_section) + len(contrast_section) + 500
        example_budget = MAX_CHARS - overhead

        parts = []
        total = 0
        for idx, _ in scores:
            if idx in contrast_indices:
                continue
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
            contrast_section=contrast_section,
            examples_section=examples_section,
            input=input,
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        answer = _normalize_answer(answer, self._known_labels)
        return answer, {
            "full_response": response,
            "num_examples": len(parts),
            "num_contrast_pairs": len(confusable),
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

            if not r["was_correct"] and r.get("prediction"):
                pred_labels = {s.strip() for s in r["prediction"].split(";") if s.strip()}
                true_labels = {s.strip() for s in r["ground_truth"].split(";") if s.strip()}
                for true_l in true_labels:
                    for pred_l in pred_labels - true_labels:
                        self._confusion[true_l][pred_l] += 1

        self._index_dirty = True

    def get_state(self) -> str:
        confusion_serializable = {k: dict(v) for k, v in self._confusion.items()}
        return json.dumps({
            "examples": self.examples,
            "known_labels": sorted(self._known_labels),
            "label_descriptions": self._label_descriptions,
            "confusion": confusion_serializable,
            "distilled": self._distilled,
        })

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._known_labels = set(data.get("known_labels", []))
        self._label_descriptions = data.get("label_descriptions", {})
        self._distilled = data.get("distilled", False)
        raw_confusion = data.get("confusion", {})
        self._confusion = defaultdict(lambda: defaultdict(int))
        for k, v in raw_confusion.items():
            for k2, count in v.items():
                self._confusion[k][k2] = count
        self._label_examples = defaultdict(list)
        for ex in self.examples:
            raw_text = ex.get("raw_question", ex["input"])
            for label in ex["target"].split(";"):
                self._label_examples[label.strip()].append(raw_text)
        self._index_dirty = True
