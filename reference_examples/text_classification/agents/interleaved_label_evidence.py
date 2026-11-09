"""Interleaved label evidence — merge guide descriptions with per-label examples.

Builds on universal_synth_guide (52%) but fundamentally changes the prompt
architecture. Instead of separate "guide section" and "examples section",
this system interleaves them: for the top 15 BM25-relevant labels per query,
it shows the guide description immediately followed by the best matching
example for that label. Remaining labels get compact guide-only entries.
Any remaining context budget goes to additional BM25 examples.

The hypothesis is that co-locating description + evidence for each candidate
label reduces cross-referencing overhead — the model doesn't need to mentally
match guide entries to examples across separate sections.

Axis A (prompt architecture): interleaved guide+evidence vs separate sections.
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
TOP_INTERLEAVED_LABELS = 15

SELF_TEST_PROMPT = """You are classifying criminal cases.

**All possible charges:**
{label_list}

**Case to classify:**
{input}

Respond in JSON: {{"final_answer": "[charge name]"}}"""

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

PROMPT_TEMPLATE = """You are classifying criminal cases.

**Top candidate charges with evidence:**
{interleaved_section}

**Other known charges:**
{remaining_guide}

{extra_examples_section}

**New case to classify:**
{input}

**Rules:**
- Your answer MUST use EXACT charge names from above
- If multiple charges apply, separate them with semicolons
- Use the candidate evidence AND the charge list to make your decision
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


class InterleavedLabelEvidence(MemorySystem):

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self._known_labels: set[str] = set()
        self._label_descriptions: dict[str, str] = {}
        self._label_examples: dict[str, list[str]] = defaultdict(list)
        self._confused_labels: dict[str, str] = {}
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

            prompt = SELF_TEST_PROMPT.format(
                label_list=label_list,
                input=input_text[:300],
            )
            response = self.call_llm(prompt)
            pred = extract_json_field(response, "final_answer")
            pred = _normalize_answer(pred, self._known_labels)
            pred_labels = {l.strip() for l in pred.split(";") if l.strip()}

            if pred_labels != true_labels:
                for tl in true_labels:
                    for pl in pred_labels - true_labels:
                        confusion[tl][pl] += 1

        result: dict[str, str] = {}
        for true_label, preds in confusion.items():
            if preds:
                most_confused = max(preds, key=preds.get)
                result[true_label] = most_confused

        return result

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

        self._distilled = True

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        self._distill_labels()
        self._rebuild_index()

        if not self.examples:
            guide_lines = []
            for label in sorted(self._label_descriptions):
                desc = self._label_descriptions.get(label, "")
                if desc and desc != label:
                    guide_lines.append(f"{label}: {desc}")
                else:
                    guide_lines.append(label)
            prompt = PROMPT_TEMPLATE.format(
                interleaved_section="(no evidence yet)",
                remaining_guide="\n".join(guide_lines),
                extra_examples_section="",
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

        # Find best example per label (by BM25 score to query)
        label_best_score: dict[str, float] = {}
        label_best_idx: dict[str, int] = {}
        for idx, score in scores:
            for lbl in self.examples[idx]["target"].split(";"):
                lbl = lbl.strip()
                if lbl not in label_best_score or score > label_best_score[lbl]:
                    label_best_score[lbl] = score
                    label_best_idx[lbl] = idx

        # Top labels by BM25 relevance
        ranked_labels = sorted(label_best_score.keys(), key=lambda l: -label_best_score[l])
        top_labels = ranked_labels[:TOP_INTERLEAVED_LABELS]
        top_label_set = set(top_labels)

        # Build interleaved section: description + best example per top label
        interleaved_parts = []
        used_indices = set()
        for label in top_labels:
            desc = self._label_descriptions.get(label, "")
            entry = f"[{label}]"
            if desc and desc != label:
                entry += f" {desc}"
            if label in label_best_idx:
                idx = label_best_idx[label]
                ex = self.examples[idx]
                case_text = _truncate_sentence(ex.get("raw_question", ex["input"]), 200)
                entry += f"\n  Evidence: {case_text} → {ex['target']}"
                used_indices.add(idx)
            interleaved_parts.append(entry)

        interleaved_section = "\n\n".join(interleaved_parts)

        # Compact guide for remaining labels
        remaining_lines = []
        for label in sorted(self._label_descriptions):
            if label in top_label_set:
                continue
            desc = self._label_descriptions.get(label, "")
            if desc and desc != label:
                remaining_lines.append(f"{label}: {desc}")
            else:
                remaining_lines.append(label)
        remaining_guide = "\n".join(remaining_lines)

        # Additional examples from remaining budget
        overhead = len(interleaved_section) + len(remaining_guide) + 500
        example_budget = MAX_CHARS - overhead

        extra_parts = []
        total = 0
        for idx, _ in scores:
            if idx in used_indices:
                continue
            ex = self.examples[idx]
            question = _truncate_sentence(ex.get("raw_question", ex["input"]))
            part = f"Case: {question}\nCharge: {ex['target']}"
            if total + len(part) > example_budget:
                break
            extra_parts.append(part)
            total += len(part) + 2

        if extra_parts:
            extra_examples_section = "**Additional reference cases:**\n\n" + "\n\n".join(extra_parts)
        else:
            extra_examples_section = ""

        prompt = PROMPT_TEMPLATE.format(
            interleaved_section=interleaved_section,
            remaining_guide=remaining_guide,
            extra_examples_section=extra_examples_section,
            input=input,
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        answer = _normalize_answer(answer, self._known_labels)
        return answer, {
            "full_response": response,
            "num_examples": len(extra_parts) + len(used_indices),
            "interleaved_labels": len(top_labels),
            "guide_size": len(interleaved_section) + len(remaining_guide),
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
            "distilled": self._distilled,
        })

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._known_labels = set(data.get("known_labels", []))
        self._label_descriptions = data.get("label_descriptions", {})
        self._confused_labels = data.get("confused_labels", {})
        self._distilled = data.get("distilled", False)
        self._label_examples = defaultdict(list)
        for ex in self.examples:
            raw_text = ex.get("raw_question", ex["input"])
            for label in ex["target"].split(";"):
                self._label_examples[label.strip()].append(raw_text)
        self._index_dirty = True
