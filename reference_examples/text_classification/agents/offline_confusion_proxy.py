"""Proxy confusion matrix built from BM25 nearest-neighbor label mismatches.

In offline mode, was_correct is always True, so error-based confusion tracking
never fires. This system builds a "proxy confusion matrix" instead: for each
training example, it finds the BM25 nearest neighbor with a DIFFERENT label
and records (true_label, neighbor_label) as a potential confusion pair.

At prediction time, the proxy confusion matrix drives contrastive example
selection — showing explicit disambiguation pairs for labels that are
confusable based on text similarity, even without observing actual errors.

Key mechanism: the learning trigger is changed from error-based (which is
dead in offline mode) to similarity-based (which works regardless of mode).
"""

import json
import math
from collections import defaultdict
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
TRUNC_CHARS = 300
SENTENCE_ENDS = set("。！？；.!?;\n")
TOP_K_FOR_CONFUSION = 10
MAX_CONTRAST_PAIRS = 5
PROXY_NEIGHBOR_DEPTH = 5

PROMPT_TEMPLATE = """You are classifying criminal cases.

**All possible charges (罪名):**
{label_list}

{contrast_section}

{examples_section}

**New case to classify:**
{input}

**Rules:**
- Your answer MUST use EXACT charge names from the list above
- If multiple charges apply, separate them with semicolons
- Pay careful attention to the disambiguation notes above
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


class OfflineConfusionProxy(MemorySystem):

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self._known_labels: set[str] = set()
        self._proxy_confusion: dict[str, dict[str, int]] = defaultdict(
            lambda: defaultdict(int)
        )
        self._label_to_indices: dict[str, list[int]] = defaultdict(list)
        self._index_dirty = True
        self._confusion_dirty = True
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

    def _rebuild_proxy_confusion(self) -> None:
        """Build proxy confusion matrix from BM25 nearest-neighbor mismatches."""
        if not self._confusion_dirty or len(self.examples) < 2:
            return
        self._rebuild_index()
        self._proxy_confusion = defaultdict(lambda: defaultdict(int))
        n = len(self.examples)

        for i in range(n):
            text = self.examples[i].get("raw_question", self.examples[i]["input"])
            query_tokens = _tokenize(text)
            true_labels = {
                l.strip() for l in self.examples[i]["target"].split(";")
            }

            scores = [
                (j, self._bm25_score(query_tokens, j))
                for j in range(n)
                if j != i
            ]
            scores.sort(key=lambda x: -x[1])

            found = 0
            for j, _ in scores[:PROXY_NEIGHBOR_DEPTH]:
                neighbor_labels = {
                    l.strip() for l in self.examples[j]["target"].split(";")
                }
                diff_labels = neighbor_labels - true_labels
                if diff_labels:
                    for tl in true_labels:
                        for nl in diff_labels:
                            self._proxy_confusion[tl][nl] += 1
                    found += 1
                    if found >= 2:
                        break

        self._confusion_dirty = False

    def _get_confusable_labels(
        self, candidate_labels: set[str]
    ) -> list[tuple[str, str, int]]:
        pairs = []
        for label in candidate_labels:
            if label in self._proxy_confusion:
                for wrong, count in self._proxy_confusion[label].items():
                    pairs.append((label, wrong, count))
            for truth, preds in self._proxy_confusion.items():
                if label in preds:
                    pairs.append((truth, label, preds[label]))
        pairs.sort(key=lambda x: -x[2])
        seen: set[tuple[str, ...]] = set()
        unique = []
        for truth, wrong, count in pairs:
            key = tuple(sorted([truth, wrong]))
            if key not in seen:
                seen.add(key)
                unique.append((truth, wrong, count))
        return unique[:MAX_CONTRAST_PAIRS]

    def _build_contrast_section(
        self,
        confusable_pairs: list[tuple[str, str, int]],
        query_tokens: list[str],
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

            best_a = max(
                examples_a, key=lambda i: self._bm25_score(query_tokens, i)
            )
            best_b = max(
                examples_b, key=lambda i: self._bm25_score(query_tokens, i)
            )

            ex_a = self.examples[best_a]
            ex_b = self.examples[best_b]
            text_a = _truncate_sentence(
                ex_a.get("raw_question", ex_a["input"]), 200
            )
            text_b = _truncate_sentence(
                ex_b.get("raw_question", ex_b["input"]), 200
            )

            sections.append(
                f"⚠ '{label_a}' vs '{label_b}' (easily confused):\n"
                f"  → {label_a}: {text_a}\n"
                f"  → {label_b}: {text_b}"
            )
            used_indices.add(best_a)
            used_indices.add(best_b)

        if sections:
            return (
                "**Disambiguation notes:**\n" + "\n\n".join(sections),
                used_indices,
            )
        return "", set()

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        self._rebuild_index()
        self._rebuild_proxy_confusion()

        label_list = (
            "、".join(sorted(self._known_labels))
            if self._known_labels
            else "（no labels learned yet）"
        )

        if not self.examples:
            prompt = PROMPT_TEMPLATE.format(
                label_list=label_list,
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
            (i, self._bm25_score(query_tokens, i))
            for i in range(len(self.examples))
        ]
        scores.sort(key=lambda x: -x[1])

        top_labels: set[str] = set()
        for idx, _ in scores[:TOP_K_FOR_CONFUSION]:
            for label in self.examples[idx]["target"].split(";"):
                top_labels.add(label.strip())

        confusable = self._get_confusable_labels(top_labels)
        contrast_section, contrast_indices = self._build_contrast_section(
            confusable, query_tokens
        )

        overhead = len(label_list) + len(contrast_section) + 500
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
            label_list=label_list,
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
            "proxy_confusion_size": sum(
                len(v) for v in self._proxy_confusion.values()
            ),
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
            for label in r["ground_truth"].split(";"):
                self._known_labels.add(label.strip())
        self._index_dirty = True
        self._confusion_dirty = True

    def get_state(self) -> str:
        confusion_serializable = {
            k: dict(v) for k, v in self._proxy_confusion.items()
        }
        return json.dumps({
            "examples": self.examples,
            "known_labels": sorted(self._known_labels),
            "proxy_confusion": confusion_serializable,
        })

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._known_labels = set(data.get("known_labels", []))
        raw_confusion = data.get("proxy_confusion", {})
        self._proxy_confusion = defaultdict(lambda: defaultdict(int))
        for k, v in raw_confusion.items():
            for k2, count in v.items():
                self._proxy_confusion[k][k2] = count
        self._index_dirty = True
        self._confusion_dirty = not bool(raw_confusion)
