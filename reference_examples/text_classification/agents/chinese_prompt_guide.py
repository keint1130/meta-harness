"""Chinese-native prompt guide — all instructions in Chinese.

All 57 prior systems used English prompts for Chinese legal classification.
This system translates every prompt (prediction, self-test, synthesis) to Chinese,
eliminating language-switching overhead between English instructions and Chinese
case text. The hypothesis: reasoning about Chinese legal concepts in Chinese
reduces cognitive load and produces more accurate charge predictions.

Axis A (Prompt template): Chinese-language instructions throughout.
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

SELF_TEST_TOP3_PROMPT = """你是一位刑事案件分类专家。

**所有可能的罪名：**
{label_list}

**待分类案件：**
{input}

列出最可能的前3个罪名，按可能性从高到低排列。
以JSON格式回答：{{"top1": "[最可能的罪名]", "top2": "[第二可能]", "top3": "[第三可能]"}}"""

MULTI_EXAMPLE_SYNTHESIS_PROMPT = """以下是{count}个被判定为"{label}"的案件：

{case_summaries}

用一句话（不超过60个中文字符）描述该罪名的关键区别特征。重点描述该罪名与其他类似罪名的不同之处。

只回复这一句话，不要其他内容。"""

SINGLE_EXAMPLE_SYNTHESIS_PROMPT = """罪名为"{label}"。

以下是一个该罪名的案件：
{case_text}

基于该罪名的法律含义及案件事实，用一句话（不超过60个中文字符）描述该罪名的关键区别特征。

只回复这一句话，不要其他内容。"""

ENHANCED_SYNTHESIS_PROMPT = """罪名"{label}"经常与{confused_with}混淆。

**"{label}"的案件：**
{target_cases}

**"{confused_label}"的案件：**
{confused_cases}

用一句话（不超过80个中文字符）清楚区分"{label}"和"{confused_label}"。重点描述分类时应关注的关键差异。

只回复这一句话，不要其他内容。"""

PROMPT_TEMPLATE = """你是一位刑事案件分类专家。

**罪名指南（罪名 → 关键特征）：**
{guide_section}

{examples_section}

**待分类案件：**
{input}

**分类规则：**
- 罪名必须严格使用上述指南中的原始名称
- 如涉及多项罪名，用分号分隔
- 参考指南理解各罪名的区别特征
- 参考案例进行详细匹配
- 以JSON格式回答

{{"reasoning": "[推理过程]", "final_answer": "[罪名]"}}"""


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


class ChinesePromptGuide(MemorySystem):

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

    def _build_guide_section(self) -> str:
        if not self._label_descriptions:
            return "（尚未学习任何罪名）"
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

        overhead = len(guide_section) + 400
        example_budget = MAX_CHARS - overhead

        parts = []
        total = 0
        for idx, _ in scores:
            ex = self.examples[idx]
            question = _truncate_sentence(ex.get("raw_question", ex["input"]))
            part = f"案件：{question}\n罪名：{ex['target']}"
            if total + len(part) > example_budget:
                break
            parts.append(part)
            total += len(part) + 2

        if parts:
            examples_section = "**参考案例：**\n\n" + "\n\n".join(parts)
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
