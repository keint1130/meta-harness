from __future__ import annotations

import json
import math
import re
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

TOKEN_RE = re.compile(r"[A-Za-z0-9]+|[\u4e00-\u9fff]+|[^\W\d_]", re.UNICODE)
PROMPT = """Retrieve examples by their substantive content. Repeated instructions and formatting text are less informative than the described case, symptoms, or structured object. Use examples as evidence and answer the current problem in its requested format.

Relevant labeled examples:
{examples}

Current problem:
{input}

Return JSON with a concise final_answer field:
{{\"reasoning\":\"brief analysis\",\"final_answer\":\"answer\"}}"""


def _tokens(text: str) -> list[str]:
    out: list[str] = []
    for token in TOKEN_RE.findall(text.casefold()):
        if token and "\u4e00" <= token[0] <= "\u9fff":
            out.extend(token[i:i + 2] for i in range(len(token) - 1))
            if len(token) == 1:
                out.append(token)
        else:
            out.append(token)
    return out


def _focus(text: str) -> str:
    # Prefer the last explicitly marked payload field, which handles nested task templates.
    marks = list(re.finditer(r"(?:^|\n)\s*(?:Input|Case|Text|Patient Symptoms|事实)\s*[:：]\s*", text, re.I))
    body = text[marks[-1].end():] if marks else text
    stops = [m.start() for p in (r"\n\s*Answer\s*:", r"\n\s*Strategic Context:", r"\n\s*Instructions:") for m in re.finditer(p, body, re.I)]
    if stops:
        body = body[:min(stops)]
    return body.strip()


def _clip(text: str, limit: int = 1150) -> str:
    if len(text) <= limit:
        return text
    left = limit * 2 // 3
    return text[:left] + "\n[...middle omitted...]\n" + text[-(limit-left-22):]


class Candidate(MemorySystem):
    """Substantive-content BM25 retrieval discounts repeated task boilerplate."""

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []

    def _rank(self, query: str) -> list[tuple[float, dict[str, str]]]:
        if not self.examples:
            return []
        q = set(_tokens(_focus(query)))
        docs = [_tokens(_focus(row["input"])) for row in self.examples]
        df: dict[str, int] = {}
        for doc in docs:
            for term in set(doc):
                df[term] = df.get(term, 0) + 1
        avg = sum(map(len, docs)) / max(1, len(docs))
        ranked = []
        for idx, doc in enumerate(docs):
            tf: dict[str, int] = {}
            for term in doc:
                tf[term] = tf.get(term, 0) + 1
            score = 0.0
            norm = 1.2 * (0.25 + 0.75 * len(doc) / max(1.0, avg))
            for term in q.intersection(tf):
                idf = math.log(1 + (len(docs) - df[term] + 0.5) / (df[term] + 0.5))
                f = tf[term]
                score += idf * f * 2.2 / (f + norm)
            if score:
                ranked.append((score, self.examples[idx]))
        ranked.sort(key=lambda x: x[0], reverse=True)
        return ranked[:5]

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        selected = self._rank(input)
        examples = "\n\n".join(f"Example {i+1}:\nInput: {_clip(_focus(row['input']))}\nExpected answer: {row['target']}" for i, (_, row) in enumerate(selected))
        response = self.call_llm(PROMPT.format(examples=examples or "No relevant examples are available.", input=input))
        return extract_json_field(response, "final_answer"), {"full_response": response, "num_examples": len(selected)}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        self.examples.extend({"input": str(row["input"]), "target": str(row["ground_truth"])} for row in batch_results)

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, ensure_ascii=False)

    def set_state(self, state: str) -> None:
        self.examples = json.loads(state).get("examples", [])
