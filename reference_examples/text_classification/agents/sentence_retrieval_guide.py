"""Sentence-level BM25 retrieval with LLM-distilled guide.

Instead of retrieving entire case descriptions by BM25, splits each training
case into sentences and indexes them individually. At prediction time, retrieves
the most relevant SENTENCES (not full cases), each tagged with its label.
This allows 3-5x more label-tagged evidence to fit in the context window.

Combined with the LLM-distilled guide from the frontier system, this provides
both semantic label anchors (guide) and fine-grained evidence (sentences).

Key mechanism: sentence-level memory structure and retrieval — each training
case is decomposed into individual sentences that are independently indexed
and retrieved. This is fundamentally different from document-level BM25.
"""

import json
import math
from collections import defaultdict
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
SNIPPET_CHARS = 50
SENTENCE_ENDS = set("。！？；.!?;\n")
MIN_EXAMPLES_FOR_SYNTHESIS = 3
MIN_SENTENCE_CHARS = 15
MAX_SENTENCES_IN_PROMPT = 80

SYNTHESIS_PROMPT = """Below are {count} case descriptions that all resulted in the charge "{label}".

{case_summaries}

Write ONE sentence (under 60 characters, in Chinese) describing the key distinguishing features of this charge based on these cases. Focus on what makes this charge DIFFERENT from similar charges.

Respond with just the sentence, nothing else."""

PROMPT_TEMPLATE = """You are classifying criminal cases.

**Classification guide (charge → key features):**
{guide_section}

{evidence_section}

**New case to classify:**
{input}

**Rules:**
- Your answer MUST use EXACT charge names from the guide above
- If multiple charges apply, separate them with semicolons
- Use the guide for charge definitions, evidence sentences for detailed matching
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


def _split_sentences(text: str) -> list[str]:
    sentences = []
    current = []
    for ch in text:
        current.append(ch)
        if ch in SENTENCE_ENDS and len(current) >= MIN_SENTENCE_CHARS:
            sent = "".join(current).strip()
            if len(sent) >= MIN_SENTENCE_CHARS:
                sentences.append(sent)
            current = []
    remainder = "".join(current).strip()
    if len(remainder) >= MIN_SENTENCE_CHARS:
        sentences.append(remainder)
    return sentences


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


class SentenceRetrievalGuide(MemorySystem):

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self._known_labels: set[str] = set()
        self._label_descriptions: dict[str, str] = {}
        self._label_examples: dict[str, list[str]] = defaultdict(list)
        self._distilled = False
        self._sentences: list[dict] = []
        self._sent_index_dirty = True
        self._sent_tf: list[dict[str, int]] = []
        self._sent_lens: list[int] = []
        self._sent_idf: dict[str, float] = {}
        self._sent_avgdl: float = 1.0

    def _rebuild_sentence_index(self) -> None:
        if not self._sent_index_dirty:
            return
        n = len(self._sentences)
        if n == 0:
            self._sent_index_dirty = False
            return
        self._sent_tf = []
        self._sent_lens = []
        df: dict[str, int] = defaultdict(int)

        for sent_rec in self._sentences:
            tokens = _tokenize(sent_rec["text"])
            self._sent_lens.append(len(tokens))
            tf: dict[str, int] = {}
            for t in tokens:
                tf[t] = tf.get(t, 0) + 1
            self._sent_tf.append(tf)
            for t in set(tokens):
                df[t] += 1

        self._sent_avgdl = sum(self._sent_lens) / n if n else 1.0
        self._sent_idf = {}
        for t, freq in df.items():
            self._sent_idf[t] = math.log((n - freq + 0.5) / (freq + 0.5) + 1)
        self._sent_index_dirty = False

    def _bm25_sentence_score(self, query_tokens: list[str], sent_idx: int) -> float:
        tf = self._sent_tf[sent_idx]
        dl = self._sent_lens[sent_idx]
        k1, b = 1.2, 0.75
        score = 0.0
        for t in query_tokens:
            if t not in tf:
                continue
            idf = self._sent_idf.get(t, 0)
            term_tf = tf[t]
            score += idf * (term_tf * (k1 + 1)) / (
                term_tf + k1 * (1 - b + b * dl / self._sent_avgdl)
            )
        return score

    def _add_sentences(self, text: str, label: str) -> None:
        sentences = _split_sentences(text)
        for sent in sentences:
            self._sentences.append({"text": sent, "label": label})
        self._sent_index_dirty = True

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

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        self._distill_labels()
        self._rebuild_sentence_index()

        guide_section = self._build_guide_section()

        if not self._sentences:
            prompt = PROMPT_TEMPLATE.format(
                guide_section=guide_section,
                evidence_section="",
                input=input,
            )
            response = self.call_llm(prompt)
            answer = extract_json_field(response, "final_answer")
            answer = _normalize_answer(answer, self._known_labels)
            return answer, {"full_response": response, "num_sentences": 0}

        query_tokens = _tokenize(input)
        scores = [
            (i, self._bm25_sentence_score(query_tokens, i))
            for i in range(len(self._sentences))
        ]
        scores.sort(key=lambda x: -x[1])

        overhead = len(guide_section) + 500
        evidence_budget = MAX_CHARS - overhead

        lines = []
        total = 0
        seen_labels: dict[str, int] = defaultdict(int)
        for idx, _ in scores:
            if len(lines) >= MAX_SENTENCES_IN_PROMPT:
                break
            sent_rec = self._sentences[idx]
            label = sent_rec["label"]
            if seen_labels[label] >= 5:
                continue
            line = f"[{label}] {sent_rec['text']}"
            if total + len(line) > evidence_budget:
                break
            lines.append(line)
            total += len(line) + 1
            seen_labels[label] += 1

        if lines:
            evidence_section = "**Evidence sentences (charge → case excerpt):**\n" + "\n".join(lines)
        else:
            evidence_section = ""

        prompt = PROMPT_TEMPLATE.format(
            guide_section=guide_section,
            evidence_section=evidence_section,
            input=input,
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        answer = _normalize_answer(answer, self._known_labels)
        return answer, {
            "full_response": response,
            "num_sentences": len(lines),
            "unique_labels_in_evidence": len(seen_labels),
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
                self._add_sentences(raw_text, label)

        self._sent_index_dirty = True

    def get_state(self) -> str:
        return json.dumps({
            "examples": self.examples,
            "known_labels": sorted(self._known_labels),
            "label_descriptions": self._label_descriptions,
            "sentences": self._sentences,
            "distilled": self._distilled,
        })

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._known_labels = set(data.get("known_labels", []))
        self._label_descriptions = data.get("label_descriptions", {})
        self._sentences = data.get("sentences", [])
        self._distilled = data.get("distilled", False)
        self._label_examples = defaultdict(list)
        for ex in self.examples:
            raw_text = ex.get("raw_question", ex["input"])
            for label in ex["target"].split(";"):
                self._label_examples[label.strip()].append(raw_text)
        self._sent_index_dirty = True
