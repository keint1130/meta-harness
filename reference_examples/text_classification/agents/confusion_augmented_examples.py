"""Confusion-augmented examples — retrieved examples carry disambiguation notes.

Builds on top3_selftest_guide (52%) with a novel prompt architecture:
instead of only putting confusion knowledge in the GUIDE section (as descriptions),
this system annotates individual EXAMPLES with confusion-aware notes. When a
retrieved example's label appears in the confusion map, the example format changes:
  "Case: [text] → 诈骗 (注意:常与盗窃混淆,关键区别在于是否使用欺骗手段)"

Previous systems put all disambiguation in the guide. This system puts it AT THE
POINT OF MATCHING — where the model compares the query to reference cases. The
hypothesis: disambiguation at the example level is more effective because the
model processes examples with higher attention during case-by-case comparison.

No previous system annotated individual examples with confusion-aware notes.
The annotation uses confusion data (from self-test) + synthesized descriptions
(from guide) to generate compact per-example disambiguation notes.

Axis B (Memory content): example-level confusion annotations.
"""

import json
import math
import random
from collections import defaultdict
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
TRUNC_CHARS = 300
SENTENCE_ENDS = set("。！？；.!?;\n")
SELF_TEST_SAMPLE = 30

SELF_TEST_TOP3_PROMPT = """You are classifying criminal cases.

**All possible charges:**
{label_list}

**Case to classify:**
{input}

List your top 3 most likely charges for this case, in order of confidence.
Respond in JSON: {{"top1": "[most likely charge]", "top2": "[second choice]", "top3": "[third choice]"}}"""

MULTI_EXAMPLE_SYNTHESIS_PROMPT = """Below are {count} case descriptions that all resulted in the charge "{label}".

{case_summaries}

Write ONE sentence (under 60 characters, in Chinese) describing the key distinguishing features of this charge based on these cases. Focus on what makes this charge DIFFERENT from similar charges.

Respond with just the sentence, nothing else."""

SINGLE_EXAMPLE_SYNTHESIS_PROMPT = """The charge name is "{label}".

Here is one case that resulted in this charge:
{case_text}

Based on the legal meaning of the charge name AND the case facts, write ONE sentence (under 60 characters, in Chinese) describing the key distinguishing features of this charge. Focus on what makes it DIFFERENT from charges with similar elements.

Respond with just the sentence, nothing else."""

ENHANCED_SYNTHESIS_PROMPT = """The charge "{label}" is frequently confused with {confused_with}.

**Cases for "{label}":**
{target_cases}

**Cases for commonly confused "{confused_label}":**
{confused_cases}

Write ONE sentence (under 80 characters, in Chinese) that clearly distinguishes "{label}" from "{confused_label}". Focus on the KEY difference a classifier should look for.

Respond with just the sentence, nothing else."""

EXAMPLE_ANNOTATION_PROMPT = """The charge "{label}" is often confused with "{confuser}".

Write a VERY short phrase (under 20 characters, in Chinese) that explains WHY this case is "{label}" and NOT "{confuser}". Focus on the single most decisive factor.

Respond with just the phrase, nothing else."""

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
- Pay attention to disambiguation notes (≠) in the reference cases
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


class ConfusionAugmentedExamples(MemorySystem):

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self._known_labels: set[str] = set()
        self._label_descriptions: dict[str, str] = {}
        self._label_examples: dict[str, list[str]] = defaultdict(list)
        self._confused_labels: dict[str, str] = {}
        self._label_annotations: dict[str, str] = {}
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

    def _self_test(self) -> dict[str, str]:
        if not self.examples:
            return {}

        label_list = "、".join(sorted(self._known_labels))
        rng = random.Random(42)
        sample_indices = rng.sample(
            range(len(self.examples)), min(SELF_TEST_SAMPLE, len(self.examples))
        )

        confusion: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

        for idx in sample_indices:
            ex = self.examples[idx]
            input_text = ex.get("raw_question", ex["input"])
            true_labels = {l.strip() for l in ex["target"].split(";")}

            prompt = SELF_TEST_TOP3_PROMPT.format(
                label_list=label_list,
                input=input_text[:300],
            )
            response = self.call_llm(prompt)

            candidates = []
            for field in ("top1", "top2", "top3"):
                raw = extract_json_field(response, field)
                if raw:
                    norm = _normalize_answer(raw, self._known_labels)
                    for lbl in norm.split(";"):
                        lbl = lbl.strip()
                        if lbl and lbl not in true_labels:
                            candidates.append(lbl)

            for tl in true_labels:
                for rank, cl in enumerate(candidates):
                    weight = 3 - rank if rank < 3 else 1
                    confusion[tl][cl] += weight

        result: dict[str, str] = {}
        for true_label, preds in confusion.items():
            if preds:
                most_confused = max(preds, key=preds.get)
                result[true_label] = most_confused

        return result

    def _synthesize_annotations(self) -> None:
        seen_pairs: set[tuple[str, str]] = set()
        for label, confuser in self._confused_labels.items():
            pair_key = tuple(sorted([label, confuser]))
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)

            prompt = EXAMPLE_ANNOTATION_PROMPT.format(
                label=label,
                confuser=confuser,
            )
            response = self.call_llm(prompt).strip()
            if len(response) < 25:
                self._label_annotations[label] = f"≠{confuser}: {response}"

            if confuser in self._confused_labels:
                continue
            rev_prompt = EXAMPLE_ANNOTATION_PROMPT.format(
                label=confuser,
                confuser=label,
            )
            rev_response = self.call_llm(rev_prompt).strip()
            if len(rev_response) < 25:
                self._label_annotations[confuser] = f"≠{label}: {rev_response}"

    def _distill_labels(self) -> None:
        if self._distilled:
            return

        self._confused_labels = self._self_test()

        for label in sorted(self._known_labels):
            texts = self._label_examples.get(label, [])

            if label in self._confused_labels and texts:
                confused_with = self._confused_labels[label]
                confused_texts = self._label_examples.get(confused_with, [])

                if confused_texts:
                    target_cases = "\n".join(
                        f"{i+1}. {t[:150]}" for i, t in enumerate(texts[:4])
                    )
                    confused_cases = "\n".join(
                        f"{i+1}. {t[:150]}" for i, t in enumerate(confused_texts[:3])
                    )
                    prompt = ENHANCED_SYNTHESIS_PROMPT.format(
                        label=label,
                        confused_with=f'"{confused_with}"',
                        target_cases=target_cases,
                        confused_label=confused_with,
                        confused_cases=confused_cases,
                    )
                    response = self.call_llm(prompt).strip()
                    if len(response) < 120:
                        self._label_descriptions[label] = response
                        continue

            if len(texts) >= 3:
                summaries = [f"{i+1}. {t[:150]}" for i, t in enumerate(texts[:5])]
                prompt = MULTI_EXAMPLE_SYNTHESIS_PROMPT.format(
                    count=min(len(texts), 5),
                    label=label,
                    case_summaries="\n".join(summaries),
                )
                response = self.call_llm(prompt).strip()
                if len(response) < 100:
                    self._label_descriptions[label] = response
                else:
                    self._label_descriptions[label] = label
            elif texts:
                prompt = SINGLE_EXAMPLE_SYNTHESIS_PROMPT.format(
                    label=label,
                    case_text=texts[0][:200],
                )
                response = self.call_llm(prompt).strip()
                if len(response) < 100:
                    self._label_descriptions[label] = response
                else:
                    self._label_descriptions[label] = label
            else:
                self._label_descriptions[label] = ""

        self._synthesize_annotations()
        self._distilled = True

    def _build_guide_section(self) -> str:
        if not self._label_descriptions:
            return "（no labels learned yet）"
        lines = []
        for label in sorted(self._label_descriptions):
            desc = self._label_descriptions[label]
            if desc and desc != label:
                lines.append(f"{label}: {desc}")
            else:
                lines.append(label)
        return "\n".join(lines)

    def _format_example(self, ex: dict[str, str]) -> str:
        question = _truncate_sentence(ex.get("raw_question", ex["input"]))
        target = ex["target"]
        labels = [l.strip() for l in target.split(";")]
        annotations = []
        for lbl in labels:
            if lbl in self._label_annotations:
                annotations.append(self._label_annotations[lbl])
        if annotations:
            ann_str = " (" + "; ".join(annotations) + ")"
        else:
            ann_str = ""
        return f"Case: {question}\nCharge: {target}{ann_str}"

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
        annotated_count = 0
        for idx, _ in scores:
            ex = self.examples[idx]
            part = self._format_example(ex)
            if total + len(part) > example_budget:
                break
            parts.append(part)
            if any(l.strip() in self._label_annotations
                   for l in ex["target"].split(";")):
                annotated_count += 1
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
            "annotated_examples": annotated_count,
            "guide_size": len(guide_section),
            "confused_labels": len(self._confused_labels),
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
            "confused_labels": self._confused_labels,
            "label_annotations": self._label_annotations,
            "distilled": self._distilled,
        })

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._known_labels = set(data.get("known_labels", []))
        self._label_descriptions = data.get("label_descriptions", {})
        self._confused_labels = data.get("confused_labels", {})
        self._label_annotations = data.get("label_annotations", {})
        self._distilled = data.get("distilled", False)
        self._label_examples = defaultdict(list)
        for ex in self.examples:
            raw_text = ex.get("raw_question", ex["input"])
            for label in ex["target"].split(";"):
                self._label_examples[label.strip()].append(raw_text)
        self._index_dirty = True
