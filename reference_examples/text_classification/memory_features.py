"""Sparse, language-independent features and packing for episodic memories."""

import math
import re
import unicodedata
from collections import Counter
from typing import Any


def normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold()


def example_text(example: dict[str, Any]) -> str:
    return example.get("raw_question") or example["input"]


def feature_counts(text: str) -> Counter[str]:
    normalized = normalize(text)
    words = re.findall(r"[^\W_]+", normalized)
    terms = Counter("w:" + word for word in words if len(word) <= 40)
    terms.update(
        "p:" + left + " " + right
        for left, right in zip(words, words[1:])
        if len(left + right) <= 50
    )
    compact = re.sub(r"\s+", "", normalized)
    for width in (2, 3, 4):
        terms.update(
            "c:" + compact[offset : offset + width]
            for offset in range(len(compact) - width + 1)
        )
    return terms


def dot(left: dict[str, float], right: dict[str, float]) -> float:
    if len(left) > len(right):
        left, right = right, left
    return sum(weight * right.get(term, 0.0) for term, weight in left.items())


def query_text(input: str, examples: list[dict[str, Any]]) -> str:
    best = input
    matched_chars = 0
    for example in examples:
        raw = example.get("raw_question")
        full = example["input"]
        if not raw or raw not in full:
            continue
        start = full.index(raw)
        prefix, suffix = full[:start], full[start + len(raw) :]
        wrapper_chars = len(prefix) + len(suffix)
        if (
            wrapper_chars > matched_chars
            and wrapper_chars < len(input)
            and input.startswith(prefix)
            and input.endswith(suffix)
        ):
            best = input[len(prefix) : len(input) - len(suffix) if suffix else None]
            matched_chars = wrapper_chars
    return best


def add_examples(
    examples: list[dict[str, Any]], batch: list[dict[str, Any]]
) -> int:
    known = {(example_text(example), example["target"]) for example in examples}
    added = 0
    for result in batch:
        example = {"input": result["input"], "target": str(result["ground_truth"])}
        raw = result.get("raw_question") or (result.get("metadata") or {}).get(
            "raw_question"
        )
        if raw:
            example["raw_question"] = raw
        key = (example_text(example), example["target"])
        if key in known:
            continue
        if result.get("was_correct") is False:
            example["mistake"] = str(result.get("prediction", ""))
        examples.append(example)
        known.add(key)
        added += 1
    return added


def pack_sections(parts: list[str], budget: int = 30000) -> str:
    return pack_items(list(enumerate(parts)), budget)[0]


def pack_items(
    items: list[tuple[Any, str]], budget: int = 30000
) -> tuple[str, list[Any]]:
    packed = []
    selected = []
    used = 0
    for identifier, part in items:
        size = len(part) + (2 if packed else 0)
        if used + size <= budget:
            packed.append(part)
            selected.append(identifier)
            used += size
    return "\n\n".join(packed), selected


class SparseIndex:
    def __init__(self, examples: list[dict[str, Any]]):
        self.counts = [feature_counts(example_text(example)) for example in examples]
        self.df = Counter(term for counts in self.counts for term in counts)
        self.idf = {
            term: math.log((len(examples) + 1) / (count + 0.5))
            for term, count in self.df.items()
        }
        self.vectors = [self.vector(counts) for counts in self.counts]

    def vector(self, counts: Counter[str]) -> dict[str, float]:
        vector = {
            term: (1 + math.log(count)) * self.idf[term]
            for term, count in counts.items()
            if term in self.idf
        }
        norm = math.sqrt(sum(weight * weight for weight in vector.values())) or 1.0
        return {term: weight / norm for term, weight in vector.items()}

    def scores(self, query: str) -> list[float]:
        vector = self.vector(feature_counts(query))
        return [dot(vector, stored) for stored in self.vectors]
