"""Confusion cluster guide — cluster-level comparative synthesis.

Builds on error_driven_resynthesize (52%) but replaces pairwise confusion
handling with CLUSTER-level synthesis. After self-test reveals confused pairs,
builds a confusion graph and finds connected components (clusters of mutually
confusable labels). For each cluster, synthesizes a single COMPARATIVE guide
entry that contrasts ALL labels in the cluster simultaneously.

Pairwise synthesis (A vs B) misses transitive relationships: if A↔B and B↔C,
the model needs to distinguish all three simultaneously, not just pairs.
Cluster synthesis generates holistic "within this group, A is X, B is Y, C is Z"
descriptions that capture the full disambiguation structure.

Key mechanism change: cluster-level comparative synthesis (axis B+F).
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

MULTI_EXAMPLE_SYNTHESIS_PROMPT = """Below are {count} case descriptions that all resulted in the charge "{label}".

{case_summaries}

Write ONE sentence (under 60 characters, in Chinese) describing the key distinguishing features of this charge based on these cases. Focus on what makes this charge DIFFERENT from similar charges.

Respond with just the sentence, nothing else."""

SINGLE_EXAMPLE_SYNTHESIS_PROMPT = """The charge name is "{label}".

Here is one case that resulted in this charge:
{case_text}

Based on the legal meaning of the charge name AND the case facts, write ONE sentence (under 60 characters, in Chinese) describing the key distinguishing features of this charge. Focus on what makes it DIFFERENT from charges with similar elements.

Respond with just the sentence, nothing else."""

CLUSTER_SYNTHESIS_PROMPT = """These charges are frequently confused with each other:

{cluster_info}

For EACH charge listed above, write ONE sentence (under 50 characters, in Chinese) that clearly distinguishes it from the others in this group. Focus on the KEY difference that separates each charge.

Format: one charge per line, as "charge: distinguishing description"
No extra explanation."""


PROMPT_TEMPLATE = """You are classifying criminal cases.

**Classification guide (charge → key features):**
{guide_section}

{cluster_section}

{examples_section}

**New case to classify:**
{input}

**Rules:**
- Your answer MUST use EXACT charge names from the guide above
- If multiple charges apply, separate them with semicolons
- Pay special attention to the "Commonly confused charges" section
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


class ConfusionClusterGuide(MemorySystem):

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self._known_labels: set[str] = set()
        self._label_descriptions: dict[str, str] = {}
        self._label_examples: dict[str, list[str]] = defaultdict(list)
        self._confused_labels: dict[str, str] = {}
        self._clusters: list[set[str]] = []
        self._cluster_descriptions: list[str] = []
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

    def _find_clusters(self) -> list[set[str]]:
        graph: dict[str, set[str]] = defaultdict(set)
        for a, b in self._confused_labels.items():
            if a in self._known_labels and b in self._known_labels:
                graph[a].add(b)
                graph[b].add(a)

        visited: set[str] = set()
        clusters: list[set[str]] = []
        for node in graph:
            if node in visited:
                continue
            cluster: set[str] = set()
            stack = [node]
            while stack:
                n = stack.pop()
                if n in visited:
                    continue
                visited.add(n)
                cluster.add(n)
                for neighbor in graph.get(n, set()):
                    if neighbor not in visited:
                        stack.append(neighbor)
            if len(cluster) >= 2:
                clusters.append(cluster)

        clusters.sort(key=len, reverse=True)
        return clusters

    def _synthesize_cluster(self, cluster: set[str]) -> str:
        cluster_info_parts = []
        for label in sorted(cluster):
            texts = self._label_examples.get(label, [])
            if texts:
                snippet = texts[0][:120]
                cluster_info_parts.append(f"- {label}\n  Example case: {snippet}")
            else:
                cluster_info_parts.append(f"- {label}")

        prompt = CLUSTER_SYNTHESIS_PROMPT.format(
            cluster_info="\n".join(cluster_info_parts),
        )
        response = self.call_llm(prompt).strip()
        lines = [l.strip() for l in response.split("\n") if l.strip()]

        result_lines = []
        for line in lines:
            if len(line) < 100:
                result_lines.append(line)
        return "\n".join(result_lines) if result_lines else ""

    def _distill_labels(self) -> None:
        if self._distilled:
            return

        self._confused_labels = self._self_test()
        self._clusters = self._find_clusters()

        clustered_labels: set[str] = set()
        self._cluster_descriptions = []
        for cluster in self._clusters:
            desc = self._synthesize_cluster(cluster)
            if desc:
                self._cluster_descriptions.append(desc)
            clustered_labels.update(cluster)

        for label in sorted(self._known_labels):
            texts = self._label_examples.get(label, [])

            if label in clustered_labels:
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

    def _build_cluster_section(self) -> str:
        if not self._cluster_descriptions:
            return ""
        parts = []
        for i, desc in enumerate(self._cluster_descriptions):
            parts.append(f"Group {i+1}:\n{desc}")
        return "**Commonly confused charges (pay special attention):**\n\n" + "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        self._distill_labels()
        self._rebuild_index()

        guide_section = self._build_guide_section()
        cluster_section = self._build_cluster_section()

        if not self.examples:
            prompt = PROMPT_TEMPLATE.format(
                guide_section=guide_section,
                cluster_section=cluster_section,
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

        overhead = len(guide_section) + len(cluster_section) + 600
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
            cluster_section=cluster_section,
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
            "cluster_size": len(cluster_section),
            "num_clusters": len(self._clusters),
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
            "clusters": [sorted(c) for c in self._clusters],
            "cluster_descriptions": self._cluster_descriptions,
            "distilled": self._distilled,
        })

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._known_labels = set(data.get("known_labels", []))
        self._label_descriptions = data.get("label_descriptions", {})
        self._confused_labels = data.get("confused_labels", {})
        self._clusters = [set(c) for c in data.get("clusters", [])]
        self._cluster_descriptions = data.get("cluster_descriptions", [])
        self._distilled = data.get("distilled", False)
        self._label_examples = defaultdict(list)
        for ex in self.examples:
            raw_text = ex.get("raw_question", ex["input"])
            for label in ex["target"].split(";"):
                self._label_examples[label.strip()].append(raw_text)
        self._index_dirty = True
