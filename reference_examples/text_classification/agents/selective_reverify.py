"""Selective reverification for hard labels.

Builds on error_driven_resynthesize (52%) and adds a conditional second-pass
verification step at prediction time. After the initial prediction, if the
predicted label is in the "hard" set (labels frequently confused during
self-test), a focused verification call is made showing only the confused
pair with contrastive examples. For "easy" labels, the initial prediction
is accepted as-is.

Different from predict_then_verify (iter 7, 44%) which ALWAYS did 2 calls
per prediction, often changing correct predictions to incorrect ones. This
system only triggers verification for known-hard labels, preserving correct
predictions on easy labels while focusing extra effort on confusable ones.

Key mechanism change: conditional prediction refinement (axis A+C).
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

SELF_TEST_PROMPT = """You are classifying criminal cases.

**All possible charges:**
{label_list}

**Case to classify:**
{input}

Respond in JSON: {{"final_answer": "[charge name]"}}"""

STANDARD_SYNTHESIS_PROMPT = """Below are {count} case descriptions that all resulted in the charge "{label}".

{case_summaries}

Write ONE sentence (under 60 characters, in Chinese) describing the key distinguishing features of this charge based on these cases. Focus on what makes this charge DIFFERENT from similar charges.

Respond with just the sentence, nothing else."""

ENHANCED_SYNTHESIS_PROMPT = """The charge "{label}" is frequently confused with {confused_with}.

**Cases for "{label}":**
{target_cases}

**Cases for commonly confused "{confused_label}":**
{confused_cases}

Write ONE sentence (under 80 characters, in Chinese) that clearly distinguishes "{label}" from "{confused_label}". Focus on the KEY difference a classifier should look for.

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

REVERIFY_PROMPT = """You are verifying a criminal case classification.

The initial classifier predicted "{initial_prediction}" for this case. However, this charge is commonly confused with "{alternative}".

**How to distinguish them:**
- {label_a}: {desc_a}
- {label_b}: {desc_b}

**Cases for "{label_a}":**
{examples_a}

**Cases for "{label_b}":**
{examples_b}

**Case to classify:**
{input}

Which charge is correct: "{label_a}" or "{label_b}"? Consider the specific distinguishing features above.

Respond in JSON: {{"reasoning": "[your reasoning]", "final_answer": "[exact charge name]"}}"""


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


def _extract_snippet(text: str, limit: int = 50) -> str:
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


class SelectiveReverify(MemorySystem):

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self._known_labels: set[str] = set()
        self._label_descriptions: dict[str, str] = {}
        self._label_examples: dict[str, list[str]] = defaultdict(list)
        self._confused_labels: dict[str, str] = {}
        self._hard_labels: set[str] = set()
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

        self._hard_labels = set(result.keys())
        for v in result.values():
            self._hard_labels.add(v)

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
                prompt = STANDARD_SYNTHESIS_PROMPT.format(
                    count=min(len(texts), 5),
                    label=label,
                    case_summaries="\n".join(summaries),
                )
                response = self.call_llm(prompt).strip()
                if len(response) < 100:
                    self._label_descriptions[label] = response
                else:
                    self._label_descriptions[label] = _extract_snippet(texts[0])
            elif texts:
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

    def _find_best_examples_for_label(self, label: str, query_tokens: list[str], n: int = 2) -> list[str]:
        texts = self._label_examples.get(label, [])
        if not texts:
            return []
        label_indices = []
        for i, ex in enumerate(self.examples):
            if label in ex["target"]:
                label_indices.append(i)
        if not label_indices:
            return [_truncate_sentence(t, 150) for t in texts[:n]]
        scored = [(i, self._bm25_score(query_tokens, i)) for i in label_indices]
        scored.sort(key=lambda x: -x[1])
        result = []
        for idx, _ in scored[:n]:
            result.append(_truncate_sentence(
                self.examples[idx].get("raw_question", self.examples[idx]["input"]), 150
            ))
        return result

    def _reverify(self, initial_pred: str, input_text: str, query_tokens: list[str]) -> str:
        pred_labels = [l.strip() for l in initial_pred.split(";") if l.strip()]

        for pred_label in pred_labels:
            if pred_label not in self._confused_labels:
                continue

            alternative = self._confused_labels[pred_label]
            desc_a = self._label_descriptions.get(pred_label, pred_label)
            desc_b = self._label_descriptions.get(alternative, alternative)

            examples_a = self._find_best_examples_for_label(pred_label, query_tokens)
            examples_b = self._find_best_examples_for_label(alternative, query_tokens)

            examples_a_text = "\n".join(f"  {i+1}. {e}" for i, e in enumerate(examples_a)) if examples_a else "  (no examples)"
            examples_b_text = "\n".join(f"  {i+1}. {e}" for i, e in enumerate(examples_b)) if examples_b else "  (no examples)"

            prompt = REVERIFY_PROMPT.format(
                initial_prediction=pred_label,
                alternative=alternative,
                label_a=pred_label,
                label_b=alternative,
                desc_a=desc_a,
                desc_b=desc_b,
                examples_a=examples_a_text,
                examples_b=examples_b_text,
                input=input_text[:500],
            )
            response = self.call_llm(prompt)
            verified = extract_json_field(response, "final_answer")
            verified = _normalize_answer(verified, self._known_labels)

            if verified and verified in (pred_label, alternative):
                pred_labels = [verified if l == pred_label else l for l in pred_labels]

        return ";".join(pred_labels)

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
        initial_answer = extract_json_field(response, "final_answer")
        initial_answer = _normalize_answer(initial_answer, self._known_labels)

        reverified = False
        answer = initial_answer
        pred_labels = {l.strip() for l in initial_answer.split(";") if l.strip()}
        if pred_labels & self._hard_labels:
            answer = self._reverify(initial_answer, input, query_tokens)
            reverified = answer != initial_answer

        return answer, {
            "full_response": response,
            "num_examples": len(parts),
            "guide_size": len(guide_section),
            "confused_labels": len(self._confused_labels),
            "reverified": reverified,
            "initial_answer": initial_answer,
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
            "hard_labels": sorted(self._hard_labels),
            "distilled": self._distilled,
        })

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._known_labels = set(data.get("known_labels", []))
        self._label_descriptions = data.get("label_descriptions", {})
        self._confused_labels = data.get("confused_labels", {})
        self._hard_labels = set(data.get("hard_labels", []))
        self._distilled = data.get("distilled", False)
        self._label_examples = defaultdict(list)
        for ex in self.examples:
            raw_text = ex.get("raw_question", ex["input"])
            for label in ex["target"].split(";"):
                self._label_examples[label.strip()].append(raw_text)
        self._index_dirty = True
