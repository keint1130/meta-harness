from __future__ import annotations

import json
import math
import re
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

TOKEN_RE = re.compile(r"[A-Za-z0-9]+|[\u4e00-\u9fff]+|[^\W\d_]", re.UNICODE)
PROMPT = """The retrieved passages are short portions of labeled examples. Use the associated answer only when the passage is relevant to the current problem. Reconstruct the decision from the current input and follow its requested output format.

Retrieved evidence:
{passages}

Current problem:
{input}

Return JSON with a concise final_answer field:
{{"reasoning":"brief analysis","final_answer":"answer"}}"""


def _tokens(text: str) -> set[str]:
    result: set[str] = set()
    for token in TOKEN_RE.findall(text.casefold()):
        if token and "\u4e00" <= token[0] <= "\u9fff":
            result.update(token[i:i + 2] for i in range(max(1, len(token) - 1)))
            if len(token) == 1:
                result.add(token)
        else:
            result.add(token)
    return result


def _body(text: str) -> str:
    fields = list(re.finditer(r"(?:^|\n)\s*(?:Input|Problem|Case|Text|Patient Symptoms)\s*:\s*", text, re.I))
    if fields:
        return text[fields[-1].end():].split("\nAnswer:", 1)[0].strip()
    headings = list(re.finditer(r"(?:^|\n)\s*#{1,4}\s+[^\n]*\n", text))
    return text[headings[-1].end():].strip() if headings else text.strip()


def _passages(text: str, width: int = 520, overlap: int = 100) -> list[str]:
    body = _body(text)
    # Preserve whitespace-delimited symbolic strings while allowing long prose to yield local windows.
    paras = [part.strip() for part in re.split(r"\n\s*\n", body) if part.strip()]
    out: list[str] = []
    for para in paras:
        if len(para) <= width:
            out.append(para)
            continue
        start = 0
        while start < len(para):
            end = min(len(para), start + width)
            if end < len(para):
                boundary = max(para.rfind("。", start, end), para.rfind(". ", start, end), para.rfind(";", start, end), para.rfind("；", start, end))
                if boundary > start + width // 2:
                    end = boundary + 1
            out.append(para[start:end].strip())
            if end == len(para):
                break
            start = max(start + 1, end - overlap)
    return out or [body[:width]]


class Candidate(MemorySystem):
    """Index local content passages so a small relevant span can represent a long example."""

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, Any]] = []

    def _select(self, query: str) -> list[tuple[float, str, str]]:
        if not self.examples:
            return []
        passages = [(row, passage, _tokens(passage)) for row in self.examples for passage in row["passages"]]
        q = _tokens(_body(query))
        n = len(passages)
        df: dict[str, int] = {}
        for _, _, terms in passages:
            for term in terms:
                df[term] = df.get(term, 0) + 1
        weights = {term: math.log(1 + (n + 1) / (1 + df.get(term, 0))) for term in q}
        denom = sum(weights.values()) or 1.0
        ranked = []
        seen = set()
        for row, passage, terms in passages:
            score = sum(weights[t] for t in q & terms) / denom
            key = (row["target"], passage)
            if score > 0 and key not in seen:
                ranked.append((score, passage, row["target"]))
                seen.add(key)
        ranked.sort(key=lambda item: item[0], reverse=True)
        return ranked[:5]

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        selected = self._select(input)
        evidence = "\n\n".join(
            f"Passage {i + 1} (match {score:.2f}):\n{passage}\nExpected answer: {target}"
            for i, (score, passage, target) in enumerate(selected)
        ) or "No relevant passages are available yet."
        response = self.call_llm(PROMPT.format(passages=evidence, input=input))
        return extract_json_field(response, "final_answer"), {
            "full_response": response,
            "num_passages": len(selected),
            "retrieval_scores": [round(score, 4) for score, _, _ in selected],
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for row in batch_results:
            raw = str(row["input"])
            self.examples.append({"input": raw, "passages": _passages(raw), "target": str(row["ground_truth"])})

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, ensure_ascii=False)

    def set_state(self, state: str) -> None:
        self.examples = json.loads(state).get("examples", [])
