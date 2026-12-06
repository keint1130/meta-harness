from __future__ import annotations

import json
import math
import re
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

TOKEN_RE = re.compile(r"[A-Za-z0-9]+|[\u4e00-\u9fff]+|[^\W\d_]", re.UNICODE)
PROMPT = """Use demonstrations whose task context and substantive input both resemble the current problem. Context match helps select the right kind of example; content match helps select a useful precedent. Follow the current output format.

{examples}

Current problem:
{input}

Return JSON with a concise final_answer field:
{{\"reasoning\":\"brief analysis\",\"final_answer\":\"answer\"}}"""


def _tokens(text: str) -> set[str]:
    out: set[str] = set()
    for token in TOKEN_RE.findall(text.casefold()):
        if token and "\u4e00" <= token[0] <= "\u9fff":
            out.update(token[i:i+2] for i in range(len(token)-1))
            if len(token) == 1:
                out.add(token)
        else:
            out.add(token)
    return out


def _views(text: str) -> tuple[str, str]:
    # Split on the last payload marker so a repeated instruction template is not mistaken for content.
    marks = list(re.finditer(r"(?:^|\n)\s*(?:Input|Case|Text|Patient Symptoms|事实)\s*[:：]\s*", text, re.I))
    if not marks:
        return "", text.strip()
    mark = marks[-1]
    prefix = text[:mark.start()].strip()
    content = text[mark.end():].strip()
    for p in (r"\n\s*Answer\s*:", r"\n\s*Strategic Context:", r"\n\s*Instructions:"):
        m = re.search(p, content, re.I)
        if m:
            content = content[:m.start()].strip()
    # Keep task metadata from the immediate prefix, excluding long repeated instruction blocks.
    prefix = prefix[-850:]
    return prefix, content


def _sim(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / math.sqrt(len(a) * len(b))


class Candidate(MemorySystem):
    """Two-view retrieval scores task metadata and payload independently."""

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []

    def _rank(self, query: str) -> list[tuple[float, dict[str, str]]]:
        if not self.examples:
            return []
        qp, qc = _views(query)
        qpt, qct = _tokens(qp), _tokens(qc)
        scored = []
        for row in self.examples:
            ep, ec = _views(row["input"])
            # Content has the larger weight; context offers a separate tie-breaker / task cue.
            score = 0.78 * _sim(qct, _tokens(ec)) + 0.22 * _sim(qpt, _tokens(ep))
            if score > 0:
                scored.append((score, row))
        scored.sort(key=lambda x: x[0], reverse=True)
        return scored[:5]

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        selected = self._rank(input)
        examples = "\n\n".join(f"Example {i+1} (two-view match {score:.2f}):\nTask context: {_views(row['input'])[0][-350:]}\nInput: {_views(row['input'])[1][:900]}\nExpected answer: {row['target']}" for i, (score, row) in enumerate(selected))
        response = self.call_llm(PROMPT.format(examples=examples or "No relevant examples are available.", input=input))
        return extract_json_field(response, "final_answer"), {"full_response": response, "num_examples": len(selected)}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        self.examples.extend({"input": str(row["input"]), "target": str(row["ground_truth"])} for row in batch_results)

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, ensure_ascii=False)

    def set_state(self, state: str) -> None:
        self.examples = json.loads(state).get("examples", [])
