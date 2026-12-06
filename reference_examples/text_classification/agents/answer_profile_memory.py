from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

TOKEN_RE = re.compile(r"[A-Za-z0-9]+|[\u4e00-\u9fff]+|[^\W\d_]", re.UNICODE)
PROMPT = """Answer using the answer-conditioned profiles as candidate hypotheses. A profile summarizes terms that distinguish prior examples with that answer; check each candidate against the actual details and produce the requested format.

Candidate answer profiles:
{profiles}

Current problem:
{input}

Return JSON with a concise final_answer field:
{{\"reasoning\":\"brief analysis\",\"final_answer\":\"answer\"}}"""


def _tokens(text: str) -> list[str]:
    out: list[str] = []
    for token in TOKEN_RE.findall(text.casefold()):
        if token and "\u4e00" <= token[0] <= "\u9fff":
            out.extend(token[i:i+2] for i in range(len(token)-1))
            if len(token) == 1:
                out.append(token)
        else:
            out.append(token)
    return out


def _focus(text: str) -> str:
    marks = list(re.finditer(r"(?:^|\n)\s*(?:Input|Case|Text|Patient Symptoms|事实)\s*[:：]\s*", text, re.I))
    if marks:
        text = text[marks[-1].end():]
    for p in (r"\n\s*Answer\s*:", r"\n\s*Strategic Context:", r"\n\s*Instructions:"):
        m = re.search(p, text, re.I)
        if m:
            text = text[:m.start()]
    return text.strip()


class Candidate(MemorySystem):
    """Represent memory as per-answer discriminative token profiles, with exemplar support."""

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []

    def _profiles(self, query: str) -> list[tuple[float, str, list[dict[str, str]], list[str]]]:
        if not self.examples:
            return []
        groups: dict[str, list[dict[str, str]]] = defaultdict(list)
        for row in self.examples:
            groups[row["target"]].append(row)
        all_docs = [_tokens(_focus(row["input"])) for row in self.examples]
        df = Counter(t for doc in all_docs for t in set(doc))
        n = len(all_docs)
        q = set(_tokens(_focus(query)))
        ranked = []
        for label, rows in groups.items():
            class_df = Counter(t for row in rows for t in set(_tokens(_focus(row["input"]))))
            size = len(rows)
            # Smoothed class-vs-rest likelihood rewards terms concentrated in this answer class.
            gains = {}
            for term in q:
                inside = (class_df[term] + 0.5) / (size + 1.0)
                outside_n = n - size
                outside = (df[term] - class_df[term] + 0.5) / (outside_n + 1.0)
                gains[term] = math.log(inside / outside)
            score = sum(gains.values()) / max(1, len(q)) if q else 0.0
            terms = sorted((t for t in q if t in class_df), key=lambda t: gains[t], reverse=True)[:8]
            supports = sorted(rows, key=lambda row: len(q & set(_tokens(_focus(row["input"])))), reverse=True)[:2]
            ranked.append((score, label, supports, terms))
        ranked.sort(key=lambda x: x[0], reverse=True)
        return ranked[:5]

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        selected = self._profiles(input)
        section = "\n\n".join(f"Candidate {i+1} (profile score {score:.3f}): {label}\nDiscriminative matching terms: {', '.join(terms) or 'none'}\nSupporting examples: " + " | ".join(_focus(row["input"])[:420] for row in rows) for i, (score, label, rows, terms) in enumerate(selected))
        response = self.call_llm(PROMPT.format(profiles=section or "No answer profiles are available yet.", input=input))
        return extract_json_field(response, "final_answer"), {"full_response": response, "num_profiles": len(selected)}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        self.examples.extend({"input": str(row["input"]), "target": str(row["ground_truth"])} for row in batch_results)

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, ensure_ascii=False)

    def set_state(self, state: str) -> None:
        self.examples = json.loads(state).get("examples", [])
