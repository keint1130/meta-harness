"""TF-IDF centroid label ranker: scores input against per-label centroids.

Computes a TF-IDF centroid vector for each label from its training examples.
At prediction time, ranks labels by cosine similarity between the input's TF-IDF
vector and each label's centroid, then presents the top candidates with their
best BM25-matched examples.

Key mechanism: retrieval operates at the LABEL level (cosine with centroids)
instead of the DOCUMENT level (BM25 with individual examples). This ensures the
model sees examples from the most relevant label categories, not just the most
similar individual documents (which may cluster around common labels).
"""

import json
import math
from collections import Counter, defaultdict
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
TRUNC_CHARS = 300
SENTENCE_ENDS = set("。！？；.!?;\n")
TOP_LABELS = 15

PROMPT_TEMPLATE = """You are classifying criminal cases.

**Top candidate charges (ranked by relevance to this case):**
{candidate_section}

**All {total_labels} charges are valid, but the correct answer is very likely among the candidates above.**

{examples_section}

**New case to classify:**
{input}

**Rules:**
- Your answer MUST use EXACT charge names
- If multiple charges apply, separate them with semicolons
- The candidates above are ranked by statistical similarity — trust this ranking
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[charge(s)]"}}"""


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
                segment = segment[len(prefix) :]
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


class CentroidLabelRanker(MemorySystem):

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self._known_labels: set[str] = set()
        self._index_dirty = True
        # Per-document TF-IDF data
        self._doc_tfs: list[dict[str, int]] = []
        self._doc_lens: list[int] = []
        self._idf: dict[str, float] = {}
        # Per-label structures
        self._label_to_indices: dict[str, list[int]] = defaultdict(list)
        self._centroids: dict[str, dict[str, float]] = {}
        # BM25 structures
        self._avgdl: float = 1.0

    def _rebuild_index(self) -> None:
        if not self._index_dirty:
            return
        n = len(self.examples)
        if n == 0:
            self._index_dirty = False
            return

        self._doc_tfs = []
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
            self._doc_tfs.append(tf)
            for t in set(tokens):
                df[t] += 1
            for label in ex["target"].split(";"):
                self._label_to_indices[label.strip()].append(i)

        self._avgdl = sum(self._doc_lens) / n if n else 1.0
        self._idf = {}
        for t, freq in df.items():
            self._idf[t] = math.log((n + 1) / (freq + 1))

        self._centroids = {}
        for label, indices in self._label_to_indices.items():
            centroid: dict[str, float] = {}
            for idx in indices:
                for t, count in self._doc_tfs[idx].items():
                    w = count * self._idf.get(t, 0) / len(indices)
                    centroid[t] = centroid.get(t, 0) + w
            norm = math.sqrt(sum(v * v for v in centroid.values())) or 1.0
            self._centroids[label] = {t: v / norm for t, v in centroid.items()}

        self._index_dirty = False

    def _cosine_with_centroid(self, query_tfidf: dict[str, float], query_norm: float, label: str) -> float:
        centroid = self._centroids.get(label)
        if not centroid or query_norm == 0:
            return 0.0
        dot = sum(centroid.get(t, 0) * w for t, w in query_tfidf.items())
        return dot / query_norm

    def _bm25_score(self, query_tokens: list[str], doc_idx: int) -> float:
        tf = self._doc_tfs[doc_idx]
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

    def _rank_labels(self, input_text: str) -> list[tuple[str, float]]:
        tokens = _tokenize(input_text)
        tf = Counter(tokens)
        query_tfidf = {t: count * self._idf.get(t, 0) for t, count in tf.items()}
        query_norm = math.sqrt(sum(v * v for v in query_tfidf.values())) or 1.0

        scores = []
        for label in self._known_labels:
            sim = self._cosine_with_centroid(query_tfidf, query_norm, label)
            scores.append((label, sim))
        scores.sort(key=lambda x: -x[1])
        return scores

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        self._rebuild_index()

        if not self.examples:
            prompt = PROMPT_TEMPLATE.format(
                candidate_section="（no labels learned yet）",
                total_labels=0,
                examples_section="",
                input=input,
            )
            response = self.call_llm(prompt)
            answer = extract_json_field(response, "final_answer")
            return answer, {"full_response": response, "num_examples": 0}

        ranked_labels = self._rank_labels(input)
        top_labels = ranked_labels[:TOP_LABELS]

        candidate_lines = []
        for i, (label, score) in enumerate(top_labels, 1):
            candidate_lines.append(f"{i}. {label} (similarity: {score:.3f})")
        candidate_section = "\n".join(candidate_lines)

        query_tokens = _tokenize(input)
        top_label_set = {label for label, _ in top_labels}
        candidate_indices: set[int] = set()
        for label in top_label_set:
            candidate_indices.update(self._label_to_indices.get(label, []))

        scored_docs = []
        for idx in candidate_indices:
            scored_docs.append((idx, self._bm25_score(query_tokens, idx)))
        scored_docs.sort(key=lambda x: -x[1])

        overhead = len(candidate_section) + 500
        example_budget = MAX_CHARS - overhead

        parts = []
        total = 0
        for idx, _ in scored_docs:
            ex = self.examples[idx]
            question = _truncate_sentence(ex.get("raw_question", ex["input"]))
            part = f"Case: {question}\nCharge: {ex['target']}"
            if total + len(part) > example_budget:
                break
            parts.append(part)
            total += len(part) + 2

        if parts:
            examples_section = "**Reference cases for candidate charges:**\n\n" + "\n\n".join(parts)
        else:
            examples_section = ""

        prompt = PROMPT_TEMPLATE.format(
            candidate_section=candidate_section,
            total_labels=len(self._known_labels),
            examples_section=examples_section,
            input=input,
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        answer = _normalize_answer(answer, self._known_labels)
        return answer, {
            "full_response": response,
            "num_examples": len(parts),
            "top_labels": [l for l, _ in top_labels],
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

    def get_state(self) -> str:
        return json.dumps({
            "examples": self.examples,
            "known_labels": sorted(self._known_labels),
        })

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._known_labels = set(data.get("known_labels", []))
        self._index_dirty = True
