"""Error Corrective Coverage — LLM-generated correction rules from training errors.

Builds on coverage_bm25. New mechanism: during learn_from_batch, accumulates
prediction errors from the later training phase (after 100+ examples are
stored). On first predict call, uses one LLM call to generate concise
correction rules from these errors. Rules are BM25-indexed so that per-query,
the most relevant 3 rules are retrieved and injected as "Correction Notes"
before the examples.

Different from reflexion_learner (iter 1): that generated GENERIC rules from
all errors. This generates SPECIFIC rules and retrieves them per-query via BM25.

Different from calibrated_coverage (iter 15): that tracked prediction BIAS
counts. This captures error PATTERNS at the content level via LLM analysis.

Different from confusion_aware (iter 5): that tracked confusion pair counts.
This uses the LLM to extract ACTIONABLE disambiguation rules from specific
errors.

Dense regime uses single-call Jaccard+diversity (unchanged).
"""

import json
import math
import re
from collections import Counter
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

PROMPT_SIMPLE = """Solve the problem below based on the examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

PROMPT_COVERAGE = """Solve the problem below based on the examples provided.

{correction_notes}{label_hint}{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- The label distribution hint above shows likely categories for similar inputs
- Pay attention to the correction notes if present — they highlight common mistakes
- Choose from the labels shown in the examples when possible
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

MAX_CHARS = 30000
TRUNC_CHARS = 300
LABEL_HINT_K = 20
DENSITY_THRESHOLD = 3.0
BM25_K1 = 1.5
BM25_B = 0.75
ERROR_COLLECTION_START = 100
MAX_RULES = 10
RULES_PER_QUERY = 3


def _tokenize_set(text: str) -> set[str]:
    tokens = set(re.findall(r"[a-zA-Z0-9]+", text.lower()))
    chinese = re.findall(r"[一-鿿]", text)
    tokens.update(chinese)
    for i in range(len(chinese) - 1):
        tokens.add(chinese[i] + chinese[i + 1])
    return tokens


def _tokenize_counter(text: str) -> Counter:
    words = re.findall(r"[a-zA-Z0-9]+", text.lower())
    chinese = re.findall(r"[一-鿿]", text)
    bigrams = [chinese[i] + chinese[i + 1] for i in range(len(chinese) - 1)]
    tf: Counter = Counter(words)
    tf.update(chinese)
    tf.update(bigrams)
    return tf


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _truncate(text: str, max_len: int) -> str:
    if len(text) <= max_len:
        return text
    cut = text[:max_len]
    for sep in ("\n", "。", ".", "；", "，", ",", " "):
        last = cut.rfind(sep)
        if last > max_len * 0.5:
            return cut[: last + 1].rstrip()
    return cut


class BM25Index:

    def __init__(self, k1: float = BM25_K1, b: float = BM25_B) -> None:
        self.k1 = k1
        self.b = b
        self.doc_freqs: Counter = Counter()
        self.num_docs: int = 0
        self.total_doc_len: int = 0
        self.doc_lengths: list[int] = []
        self.doc_tfs: list[Counter] = []

    @property
    def avgdl(self) -> float:
        return self.total_doc_len / self.num_docs if self.num_docs > 0 else 1.0

    def add_document(self, tf: Counter) -> None:
        self.num_docs += 1
        doc_len = sum(tf.values())
        self.total_doc_len += doc_len
        self.doc_lengths.append(doc_len)
        self.doc_tfs.append(tf)
        for term in tf:
            self.doc_freqs[term] += 1

    def idf(self, term: str) -> float:
        df = self.doc_freqs.get(term, 0)
        if df == 0:
            return 0.0
        return math.log(1.0 + (self.num_docs - df + 0.5) / (df + 0.5))

    def score(self, query_terms: set[str], doc_idx: int) -> float:
        doc_tf = self.doc_tfs[doc_idx]
        doc_len = self.doc_lengths[doc_idx]
        avg = self.avgdl

        score = 0.0
        for term in query_terms:
            if term not in doc_tf:
                continue
            tf = doc_tf[term]
            term_idf = self.idf(term)
            numerator = tf * (self.k1 + 1)
            denominator = tf + self.k1 * (1 - self.b + self.b * doc_len / avg)
            score += term_idf * numerator / denominator
        return score


class ErrorCorrectiveCoverage(MemorySystem):
    """BM25 coverage with LLM-generated correction rules from training errors."""

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        self._set_cache: list[set[str]] = []
        self._bm25_index = BM25Index()
        self._label_set: set[str] = set()
        self._errors: list[dict[str, str]] = []
        self._rules: list[str] = []
        self._rule_bm25 = BM25Index()
        self._step: int = 0
        self._rules_generated: bool = False

    def _is_dense(self) -> bool:
        if not self._label_set:
            return False
        return len(self.examples) / len(self._label_set) >= DENSITY_THRESHOLD

    def _generate_rules(self) -> None:
        if not self._errors or self._rules_generated:
            return
        self._rules_generated = True

        error_lines = []
        for i, e in enumerate(self._errors[:20]):
            error_lines.append(
                f"{i+1}. Input: \"{e['snippet']}\" "
                f"-> Predicted: \"{e['predicted']}\" but correct: \"{e['correct']}\""
            )

        prompt = (
            "Analyze these classification errors and generate correction rules.\n\n"
            + "\n".join(error_lines)
            + "\n\nGenerate concise correction rules that identify PATTERNS across"
            " multiple errors. Each rule should help classify future similar inputs"
            " correctly. Include key terms from the inputs so the rules are"
            " searchable.\n\n"
            "Respond in JSON:\n"
            "{\"rules\": [\"rule 1 text\", \"rule 2 text\", ...]}\n"
        )
        response = self.call_llm(prompt)
        self._parse_rules(response)

    def _parse_rules(self, response: str) -> None:
        for start in range(len(response)):
            if response[start] != "{":
                continue
            depth, pos, in_str = 1, start + 1, False
            while pos < len(response) and depth > 0:
                c = response[pos]
                if c == '"' and (pos == 0 or response[pos - 1] != "\\"):
                    in_str = not in_str
                elif not in_str:
                    depth += 1 if c == "{" else (-1 if c == "}" else 0)
                pos += 1
            if depth == 0:
                try:
                    data = json.loads(response[start:pos])
                    if isinstance(data, dict) and "rules" in data:
                        for rule in data["rules"]:
                            if isinstance(rule, str) and len(rule) > 10:
                                self._rules.append(rule)
                                self._rule_bm25.add_document(
                                    _tokenize_counter(rule)
                                )
                                if len(self._rules) >= MAX_RULES:
                                    return
                        return
                except (json.JSONDecodeError, TypeError):
                    pass

    def _retrieve_rules(self, query_terms: set[str]) -> str:
        if not self._rules:
            return ""
        scored = []
        for i in range(len(self._rules)):
            s = self._rule_bm25.score(query_terms, i)
            scored.append((s, i))
        scored.sort(reverse=True)

        top = [(self._rules[i], s) for s, i in scored[:RULES_PER_QUERY] if s > 0]
        if not top:
            return ""
        lines = ["**Correction Notes (common classification patterns):**"]
        for rule, _ in top:
            lines.append(f"- {rule}")
        return "\n".join(lines) + "\n\n"

    def _predict_dense(self, input_text: str, query_tokens: set[str]) -> tuple[str, dict[str, Any]]:
        scored = []
        for i in range(len(self.examples)):
            sim = _jaccard(query_tokens, self._set_cache[i])
            scored.append((sim, i))
        scored.sort(reverse=True)

        all_labels = set(self._label_set)
        uncovered = set(all_labels)
        selected_indices: set[int] = set()
        total_chars = 0

        for sim, i in scored:
            label = self.examples[i]["target"]
            if label not in uncovered:
                continue
            raw_q = self.examples[i].get("raw_question", self.examples[i]["input"])
            part_len = len(f"Q: {raw_q}\nA: {label}") + 2
            if total_chars + part_len > MAX_CHARS:
                continue
            selected_indices.add(i)
            total_chars += part_len
            uncovered.discard(label)

        for sim, i in scored:
            if i in selected_indices:
                continue
            ex = self.examples[i]
            raw_q = ex.get("raw_question", ex["input"])
            part_len = len(f"Q: {raw_q}\nA: {ex['target']}") + 2
            if total_chars + part_len > MAX_CHARS:
                continue
            selected_indices.add(i)
            total_chars += part_len

        result = []
        for sim, i in scored:
            if i in selected_indices:
                result.append(self.examples[i])

        parts = []
        for ex in result:
            raw_q = ex.get("raw_question", ex["input"])
            parts.append(f"Q: {raw_q}\nA: {ex['target']}")
        examples_section = "\n\n".join(parts)

        prompt = PROMPT_SIMPLE.format(
            examples_section=examples_section,
            input=input_text,
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {
            "full_response": response,
            "num_selected": len(result),
            "strategy": "dense_jaccard_diversity",
        }

    def _build_label_hint(self, scored: list[tuple[float, int]]) -> str:
        k = min(LABEL_HINT_K, len(scored))
        if k == 0:
            return ""
        label_votes = Counter()
        for _, i in scored[:k]:
            label_votes[self.examples[i]["target"]] += 1
        if not label_votes:
            return ""
        lines = ["**Labels most frequently seen for similar inputs:**"]
        for label, count in label_votes.most_common(10):
            lines.append(f"- {label} ({count}x)")
        return "\n".join(lines) + "\n\n"

    def _predict_sparse(self, input_text: str, query_terms: set[str]) -> tuple[str, dict[str, Any]]:
        if not self._rules_generated:
            self._generate_rules()

        scored = []
        for i in range(len(self.examples)):
            sim = self._bm25_index.score(query_terms, i)
            scored.append((sim, i))
        scored.sort(reverse=True)

        label_hint = self._build_label_hint(scored)
        correction_notes = self._retrieve_rules(query_terms)

        seen_labels: set[str] = set()
        selected: list[tuple[float, int]] = []
        total_chars = 0

        for sim, i in scored:
            ex = self.examples[i]
            label = ex["target"]
            if label in seen_labels:
                continue
            raw_q = ex.get("raw_question", ex["input"])
            display_q = _truncate(raw_q, TRUNC_CHARS)
            part_len = len(f"Q: {display_q}\nA: {label}") + 2
            if total_chars + part_len > MAX_CHARS:
                continue
            selected.append((sim, i))
            total_chars += part_len
            seen_labels.add(label)

        selected.reverse()

        parts = []
        for _, i in selected:
            ex = self.examples[i]
            raw_q = ex.get("raw_question", ex["input"])
            display_q = _truncate(raw_q, TRUNC_CHARS)
            parts.append(f"Q: {display_q}\nA: {ex['target']}")
        examples_section = "\n\n".join(parts)

        prompt = PROMPT_COVERAGE.format(
            correction_notes=correction_notes,
            label_hint=label_hint,
            examples_section=examples_section,
            input=input_text,
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {
            "full_response": response,
            "num_selected": len(selected),
            "num_labels_covered": len(seen_labels),
            "num_rules": len(self._rules),
            "rules_retrieved": correction_notes != "",
            "strategy": "sparse_error_corrective_bm25",
        }

    def predict(self, input_text: str) -> tuple[str, dict[str, Any]]:
        if not self.examples:
            prompt = PROMPT_SIMPLE.format(
                examples_section="", input=input_text
            )
            response = self.call_llm(prompt)
            answer = extract_json_field(response, "final_answer")
            return answer, {"full_response": response, "num_selected": 0}

        query_tokens = _tokenize_set(input_text)

        if self._is_dense():
            return self._predict_dense(input_text, query_tokens)
        else:
            return self._predict_sparse(input_text, query_tokens)

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
            self._label_set.add(ex["target"])
            raw_q = ex.get("raw_question", ex["input"])
            self._set_cache.append(_tokenize_set(raw_q))
            self._bm25_index.add_document(_tokenize_counter(raw_q))

            self._step += 1
            if not r["was_correct"] and self._step >= ERROR_COLLECTION_START:
                self._errors.append({
                    "snippet": raw_q[:200],
                    "predicted": str(r.get("prediction", "")),
                    "correct": r["ground_truth"],
                })

    def get_state(self) -> str:
        return json.dumps({
            "examples": self.examples,
            "rules": self._rules,
            "errors": self._errors,
        }, indent=2)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._rules = data.get("rules", [])
        self._errors = data.get("errors", [])
        self._set_cache = [
            _tokenize_set(ex.get("raw_question", ex["input"])) for ex in self.examples
        ]
        self._label_set = set(ex["target"] for ex in self.examples)
        self._bm25_index = BM25Index()
        for ex in self.examples:
            raw_q = ex.get("raw_question", ex["input"])
            self._bm25_index.add_document(_tokenize_counter(raw_q))
        self._rule_bm25 = BM25Index()
        for rule in self._rules:
            self._rule_bm25.add_document(_tokenize_counter(rule))
        self._rules_generated = bool(self._rules)
        self._step = len(self.examples)
