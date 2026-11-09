"""Disjoint refinement guide — two-phase learning with failure-aware re-synthesis.

Builds on top3_selftest_guide (52%) with a novel two-phase learning strategy:
Phase 1: top-3 self-test on samples 0-29, build initial guide via synthesis.
Phase 2: top-3 self-test on DISJOINT samples 30-59 WITH the guide + BM25 examples,
finding RESIDUAL confusions the guide fails to fix. Re-synthesize only those
persistent confusions with a failure-aware prompt that explicitly tells the LLM
the previous description was insufficient.

Different from iterative_refine_guide (48%) in three ways:
1. Uses top-3 extraction in both phases (denser confusion)
2. Uses truly DISJOINT samples (no overlap = 29 unique labels per split)
3. Uses failure-aware re-synthesis framing

Axis E (Learning trigger): two-phase disjoint self-test with residual detection.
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
PHASE1_SAMPLE = 30
PHASE2_SAMPLE = 30

SELF_TEST_TOP3_PROMPT = """You are classifying criminal cases.

**All possible charges:**
{label_list}

**Case to classify:**
{input}

List your top 3 most likely charges for this case, in order of confidence.
Respond in JSON: {{"top1": "[most likely charge]", "top2": "[second choice]", "top3": "[third choice]"}}"""

GUIDED_SELF_TEST_PROMPT = """You are classifying criminal cases.

**Classification guide (charge → key features):**
{guide_section}

{examples_section}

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

FAILURE_AWARE_RESYNTHESIS_PROMPT = """The charge "{label}" is STILL being confused with "{confused_label}" even after being given this description:
"{previous_desc}"

The previous description was INSUFFICIENT to prevent confusion. You must find a DIFFERENT, more decisive distinguishing criterion.

**Cases for "{label}":**
{target_cases}

**Cases for "{confused_label}":**
{confused_cases}

Write ONE sentence (under 80 characters, in Chinese) with a DIFFERENT distinguishing criterion than the previous description. Focus on a concrete factual difference, not an abstract legal distinction.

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


class DisjointRefinementGuide(MemorySystem):

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self._known_labels: set[str] = set()
        self._label_descriptions: dict[str, str] = {}
        self._label_examples: dict[str, list[str]] = defaultdict(list)
        self._phase1_confused: dict[str, str] = {}
        self._phase2_confused: dict[str, str] = {}
        self._resynthesized: set[str] = set()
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

    def _run_top3_selftest(self, sample_indices: list[int],
                            guide_section: str | None = None) -> dict[str, str]:
        """Run top-3 self-test on given indices, optionally with guide context."""
        if not self.examples:
            return {}

        label_list = "、".join(sorted(self._known_labels))
        confusion: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

        for idx in sample_indices:
            ex = self.examples[idx]
            input_text = ex.get("raw_question", ex["input"])
            true_labels = {l.strip() for l in ex["target"].split(";")}

            if guide_section is not None:
                self._rebuild_index()
                query_tokens = _tokenize(input_text)
                scores = [(i, self._bm25_score(query_tokens, i))
                          for i in range(len(self.examples)) if i != idx]
                scores.sort(key=lambda x: -x[1])
                parts = []
                total = 0
                for eidx, _ in scores[:15]:
                    e = self.examples[eidx]
                    q = _truncate_sentence(e.get("raw_question", e["input"]))
                    part = f"Case: {q}\nCharge: {e['target']}"
                    if total + len(part) > 5000:
                        break
                    parts.append(part)
                    total += len(part) + 2
                examples_section = "**Reference cases:**\n\n" + "\n\n".join(parts) if parts else ""

                prompt = GUIDED_SELF_TEST_PROMPT.format(
                    guide_section=guide_section,
                    examples_section=examples_section,
                    input=input_text[:300],
                )
            else:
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

    def _synthesize_label(self, label: str, confused_with: str | None) -> str | None:
        """Synthesize a description for a label, optionally contrastive."""
        texts = self._label_examples.get(label, [])

        if confused_with and texts:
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
                    return response

        if len(texts) >= 3:
            summaries = [f"{i+1}. {t[:150]}" for i, t in enumerate(texts[:5])]
            prompt = MULTI_EXAMPLE_SYNTHESIS_PROMPT.format(
                count=min(len(texts), 5),
                label=label,
                case_summaries="\n".join(summaries),
            )
            response = self.call_llm(prompt).strip()
            if len(response) < 100:
                return response
            return label
        elif texts:
            prompt = SINGLE_EXAMPLE_SYNTHESIS_PROMPT.format(
                label=label,
                case_text=texts[0][:200],
            )
            response = self.call_llm(prompt).strip()
            if len(response) < 100:
                return response
            return label
        return ""

    def _distill_labels(self) -> None:
        if self._distilled:
            return

        rng = random.Random(42)
        all_indices = list(range(len(self.examples)))
        rng.shuffle(all_indices)

        phase1_indices = all_indices[:PHASE1_SAMPLE]
        phase2_indices = all_indices[PHASE1_SAMPLE:PHASE1_SAMPLE + PHASE2_SAMPLE]

        # Phase 1: bare self-test, initial synthesis
        self._phase1_confused = self._run_top3_selftest(phase1_indices)

        for label in sorted(self._known_labels):
            confused_with = self._phase1_confused.get(label)
            desc = self._synthesize_label(label, confused_with)
            self._label_descriptions[label] = desc if desc else ""

        # Phase 2: guided self-test with the initial guide
        guide_section = self._build_guide_section()
        self._phase2_confused = self._run_top3_selftest(phase2_indices, guide_section)

        # Re-synthesize labels that are STILL confused in phase 2
        for label, confused_with in self._phase2_confused.items():
            prev_desc = self._label_descriptions.get(label, "")
            if not prev_desc or prev_desc == label:
                continue

            texts = self._label_examples.get(label, [])
            confused_texts = self._label_examples.get(confused_with, [])
            if not texts or not confused_texts:
                continue

            target_cases = "\n".join(
                f"{i+1}. {t[:150]}" for i, t in enumerate(texts[:4])
            )
            confused_cases = "\n".join(
                f"{i+1}. {t[:150]}" for i, t in enumerate(confused_texts[:3])
            )
            prompt = FAILURE_AWARE_RESYNTHESIS_PROMPT.format(
                label=label,
                confused_label=confused_with,
                previous_desc=prev_desc,
                target_cases=target_cases,
                confused_cases=confused_cases,
            )
            response = self.call_llm(prompt).strip()
            if len(response) < 120:
                self._label_descriptions[label] = response
                self._resynthesized.add(label)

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
            "phase1_confused": len(self._phase1_confused),
            "phase2_confused": len(self._phase2_confused),
            "resynthesized": len(self._resynthesized),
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
            "phase1_confused": self._phase1_confused,
            "phase2_confused": self._phase2_confused,
            "resynthesized": sorted(self._resynthesized),
            "distilled": self._distilled,
        })

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._known_labels = set(data.get("known_labels", []))
        self._label_descriptions = data.get("label_descriptions", {})
        self._phase1_confused = data.get("phase1_confused", {})
        self._phase2_confused = data.get("phase2_confused", {})
        self._resynthesized = set(data.get("resynthesized", []))
        self._distilled = data.get("distilled", False)
        self._label_examples = defaultdict(list)
        for ex in self.examples:
            raw_text = ex.get("raw_question", ex["input"])
            for label in ex["target"].split(";"):
                self._label_examples[label.strip()].append(raw_text)
        self._index_dirty = True
