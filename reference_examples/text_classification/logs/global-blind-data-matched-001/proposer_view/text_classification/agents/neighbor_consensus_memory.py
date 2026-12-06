from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

TOKEN_RE = re.compile(r"[A-Za-z0-9]+|[\u4e00-\u9fff]+|[^\W\d_]", re.UNICODE)
PROMPT = """The examples below are the closest stored cases. Their answer tally summarizes how often nearby cases had each exact answer; use that tally as supporting evidence, then check the current problem directly. Follow the current problem's requested output format.

Nearest examples:
{examples}

Neighborhood answer tally:
{tally}

Current problem:
{input}

Return JSON with a concise final_answer field:
{{"reasoning":"brief analysis","final_answer":"answer"}}"""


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


class Candidate(MemorySystem):
    """Expose weighted answer agreement among nearest neighbors alongside examples."""

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []

    def _neighbors(self, query: str) -> list[tuple[float, dict[str, str]]]:
        if not self.examples:
            return []
        q = set(_tokens(query))
        docs = [set(_tokens(row["input"])) for row in self.examples]
        n = len(docs)
        df: dict[str, int] = defaultdict(int)
        for doc in docs:
            for term in doc:
                df[term] += 1
        weights = {t: math.log(1 + (n + 1) / (1 + df[t])) for t in q}
        qnorm = math.sqrt(sum(w * w for w in weights.values())) or 1.0
        ranked = []
        for row, doc in zip(self.examples, docs):
            overlap = sum(weights[t] for t in q & doc)
            denom = qnorm * (math.sqrt(sum(math.log(1 + (n + 1) / (1 + df[t])) ** 2 for t in doc)) or 1.0)
            score = overlap / denom
            if score > 0:
                ranked.append((score, row))
        ranked.sort(key=lambda item: item[0], reverse=True)
        return ranked[:7]

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        selected = self._neighbors(input)
        weights: dict[str, float] = defaultdict(float)
        for score, row in selected:
            weights[row["target"]] += score
        total = sum(weights.values()) or 1.0
        tally = "\n".join(f"- {answer}: {weight / total:.2f} weighted share" for answer, weight in sorted(weights.items(), key=lambda x: -x[1])) or "No neighbor answers are available."
        examples = "\n\n".join(
            f"Neighbor {i + 1} (similarity {score:.3f}):\nInput: {row['input'][:1250]}\nExpected answer: {row['target']}"
            for i, (score, row) in enumerate(selected)
        ) or "No labeled neighbors are available yet."
        response = self.call_llm(PROMPT.format(examples=examples, tally=tally, input=input))
        return extract_json_field(response, "final_answer"), {
            "full_response": response,
            "num_neighbors": len(selected),
            "answer_support": {k: round(v / total, 4) for k, v in weights.items()},
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for row in batch_results:
            self.examples.append({"input": str(row["input"]), "target": str(row["ground_truth"])})

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, ensure_ascii=False)

    def set_state(self, state: str) -> None:
        self.examples = json.loads(state).get("examples", [])
