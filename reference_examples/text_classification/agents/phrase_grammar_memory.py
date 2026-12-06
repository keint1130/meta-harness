"""Learn a lossless answer phrase grammar by measured description-length savings."""

import json
import math
import re
import threading
from collections import Counter, defaultdict
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field
from ..memory_features import (
    SparseIndex, add_examples, dot, example_text, feature_counts, pack_items, query_text,
)

MAX_CHARS = 30000


def _fragments(text: str) -> list[str]:
    pieces = re.split(r"(?<=[.!?。！？;；\n])", text)
    return [
        piece[start:start + 260]
        for piece in pieces
        for start in range(0, len(piece), 260)
        if piece[start:start + 260].strip()
    ]


def _separator(targets: list[str]) -> str | None:
    """Infer list syntax from recurrence across distinct training targets."""
    candidates = [";", "；", "|", "\n"]
    support = {
        sep: sum(sep in target and all(part.strip() for part in target.split(sep))
                 for target in dict.fromkeys(targets))
        for sep in candidates
    }
    best = max(candidates, key=support.get)
    return best if support[best] >= 2 else None


def _parts(target: str, separator: str | None) -> list[str]:
    if separator is None or separator not in target:
        return [target]
    parts = [part.strip() for part in target.split(separator)]
    return list(dict.fromkeys(parts)) if all(parts) else [target]


def _encode(text: str, phrases: dict[str, str]) -> str:
    """Represent a string as literal/reference concatenation only when shorter."""
    literal = json.dumps(text, ensure_ascii=False)
    if not phrases:
        return literal
    pattern = "|".join(re.escape(s) for s in sorted(phrases, key=lambda s: (-len(s), s)))
    tokens = []
    position = 0
    for match in re.finditer(pattern, text):
        if match.start() > position:
            tokens.append(json.dumps(text[position:match.start()], ensure_ascii=False))
        tokens.append(phrases[match.group()])
        position = match.end()
    if position < len(text):
        tokens.append(json.dumps(text[position:], ensure_ascii=False))
    expression = "+".join(tokens) if tokens else literal
    return expression if len(expression) < len(literal) else literal


def _decode(expression: str, phrases: dict[str, str]) -> str:
    """Decode only our restricted literal/reference grammar, without execution."""
    values = {reference: text for text, reference in phrases.items()}
    decoder = json.JSONDecoder()
    pieces = []
    position = 0
    while position < len(expression):
        if expression[position] == '"':
            text, consumed = decoder.raw_decode(expression[position:])
            if not isinstance(text, str):
                raise ValueError("Expected a string literal")
            pieces.append(text)
            position += consumed
        else:
            match = re.match(r"C\d+", expression[position:])
            if match is None or match[0] not in values:
                raise ValueError("Unknown phrase reference")
            pieces.append(values[match[0]])
            position += len(match[0])
        if position < len(expression):
            if expression[position] != "+" or position + 1 == len(expression):
                raise ValueError("Expected another concatenated token")
            position += 1
    return "".join(pieces)


def _learn_phrases(values: list[str], candidates: list[str]) -> dict[str, str]:
    """Greedily admit a phrase only if all definitions and encoded fields shrink."""
    chosen: dict[str, str] = {}
    remaining = {s for s in candidates if s}

    def size(mapping: dict[str, str]) -> int:
        return (sum(len(_encode(value, mapping)) for value in values)
                + sum(len(reference) + 1 + len(json.dumps(text, ensure_ascii=False)) + 1
                      for text, reference in mapping.items()))

    current = size(chosen)
    while remaining:
        trials = []
        for text in sorted(remaining):
            reference = "C" + str(len(chosen))
            if len(json.dumps(text, ensure_ascii=False)) <= len(reference):
                continue
            trial = {**chosen, text: reference}
            trials.append((current - size(trial), text))
        if not trials:
            break
        gain, text = max(trials, key=lambda item: (item[0], item[1]))
        if gain <= 0:
            break
        chosen[text] = "C" + str(len(chosen))
        remaining.remove(text)
        current -= gain
    return chosen


class PhraseGrammarMemory(MemorySystem):
    """Compress repeated answer substrings with a verified two-level grammar."""

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, Any]] = []
        self._cards: list[dict[str, Any]] | None = None
        self._card_index: SparseIndex | None = None
        self._factor_vectors: list[dict[str, float]] = []
        self._bundles: dict[str, list[str]] = {}
        self._separator: str | None = None
        self._phrases: dict[str, str] = {}
        self._expressions: dict[str, str] = {}
        self._index_lock = threading.Lock()

    def _ensure_cards(self) -> tuple[list[dict[str, Any]], SparseIndex]:
        with self._index_lock:
            if self._cards is None:
                index = SparseIndex(self.examples)
                groups: dict[str, list[int]] = defaultdict(list)
                separator = _separator([ex["target"] for ex in self.examples])
                bundles = {ex["target"]: _parts(ex["target"], separator)
                           for ex in self.examples}
                for i, ex in enumerate(self.examples):
                    for component in bundles[ex["target"]]:
                        groups[component].append(i)
                cards = []
                vectors = []
                for target, indices in groups.items():
                    centroid: Counter[str] = Counter()
                    for i in indices:
                        centroid.update(index.vectors[i])
                    norm = math.sqrt(sum(value * value for value in centroid.values())) or 1.0
                    vectors.append({term: value / norm for term, value in centroid.items()})
                    # A verbatim fragment prevents invented rules or relabeling.
                    choices = (
                        (i, fragment)
                        for i in indices
                        for fragment in _fragments(example_text(self.examples[i]))
                    )
                    def salience(choice: tuple[int, str]) -> float:
                        text = choice[1]
                        return sum(
                            index.idf.get(term, 0.0) for term in feature_counts(text)
                        ) / math.sqrt(len(text) + 1)
                    source, fragment = max(choices, key=salience, default=(indices[0], ""))
                    cards.append({
                        "input": fragment,
                        "target": target,
                        "source": source,
                        "support_count": len(indices),
                        "solo_support": sum(len(bundles[self.examples[i]["target"]]) == 1
                                            for i in indices),
                        "source_bundle": self.examples[source]["target"],
                    })
                self._card_index = index
                self._factor_vectors = vectors
                self._bundles = bundles
                self._separator = separator
                values = list(bundles) + [card["target"] for card in cards]
                self._phrases = _learn_phrases(values, [card["target"] for card in cards])
                self._expressions = {text: _encode(text, self._phrases) for text in values}
                if any(_decode(expression, self._phrases) != text
                       for text, expression in self._expressions.items()):
                    raise ValueError("Answer grammar failed exact reconstruction")
                self._cards = cards
            assert self._card_index is not None
            return self._cards, self._card_index

    def _plain_context(self, input: str) -> tuple[str, list[str], list[int]]:
        cards, index = self._ensure_cards()
        if not cards:
            return "", [], []
        vector = index.vector(feature_counts(query_text(input, self.examples)))
        scores = [dot(vector, factor) for factor in self._factor_vectors]
        ranked = sorted(range(len(cards)), key=lambda i: (-scores[i], i))
        atom_scores = {card["target"]: scores[i] for i, card in enumerate(cards)}
        bundle_order = sorted(self._bundles,
                              key=lambda target: -sum(atom_scores[part] for part in self._bundles[target])
                              / len(self._bundles[target]))
        catalogue, labels = pack_items([
            (target, json.dumps(target, ensure_ascii=False)) for target in bundle_order
        ], 8000)
        header = "Observed COMPLETE answer bundles (not an exhaustive answer space):\n"
        divider = "\n\nReusable components and the complete answers witnessing them:\n"
        evidence, selected = pack_items([
            (i, f"Answer component: {json.dumps(cards[i]['target'], ensure_ascii=False)}\n"
                f"Sources with this component: {cards[i]['support_count']}; "
                f"sources with it alone: {cards[i]['solo_support']}\n"
                f"Source {cards[i]['source']} COMPLETE correct answer: "
                f"{json.dumps(cards[i]['source_bundle'], ensure_ascii=False)}\n"
                f"Source verbatim evidence fragment: {cards[i]['input']}")
            for i in ranked
        ], MAX_CHARS - len(header) - len(divider) - len(catalogue))
        return header + catalogue + divider + evidence, labels, selected

    def _grammar_context(self, input: str) -> tuple[str, list[str], list[int], bool]:
        cards, index = self._ensure_cards()
        if not cards or not self._phrases:
            context, labels, selected = self._plain_context(input)
            return context, labels, selected, False
        vector = index.vector(feature_counts(query_text(input, self.examples)))
        scores = [dot(vector, factor) for factor in self._factor_vectors]
        ranked = sorted(range(len(cards)), key=lambda i: (-scores[i], i))
        atom_scores = {card["target"]: scores[i] for i, card in enumerate(cards)}
        targets = sorted(self._bundles, key=lambda target:
                         -sum(atom_scores[part] for part in self._bundles[target])
                         / len(self._bundles[target]))
        references = {target: f"B{i}" for i, target in enumerate(targets)}
        dictionary = "\n".join(reference + "=" + json.dumps(text, ensure_ascii=False)
                               for text, reference in self._phrases.items())
        recipes = "\n".join(references[text] + "=" + self._expressions[text] for text in targets)
        header = ("Exact answer grammar: C references denote literal strings. In B definitions, "
                  "+ concatenates strings with NO added spaces. Decode before comparing answers. "
                  "B references denote complete observed answers, not an exhaustive answer space.\n")
        table = dictionary + "\n" + recipes
        divider = "\n\nReusable components with exact complete-source answer references:\n"
        # Keep all definitions atomically; partial dictionaries create dangling references.
        if len(header) + len(table) + len(divider) > 8000:
            context, labels, selected = self._plain_context(input)
            return context, labels, selected, False
        evidence, selected = pack_items([
            (i, f"Answer component: {self._expressions[cards[i]['target']]}\n"
                f"Sources with this component: {cards[i]['support_count']}; "
                f"sources with it alone: {cards[i]['solo_support']}\n"
                f"Source {cards[i]['source']} COMPLETE correct answer: "
                f"{references[cards[i]['source_bundle']]}\n"
                f"Source verbatim evidence fragment: {cards[i]['input']}")
            for i in ranked
        ], MAX_CHARS - len(header) - len(table) - len(divider))
        return header + table + divider + evidence, targets, selected, True

    def _context(self, input: str) -> tuple[str, list[str], list[int]]:
        context, labels, selected, _ = self._grammar_context(input)
        return context, labels, selected

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        context, labels, selected, grammar_active = self._grammar_context(input)
        prompt = (
            "Solve the current problem. If an answer grammar is present, resolve "
            "C phrases and B concatenation recipes to their exact strings. These "
            "are storage references, not task labels. Return actual answer strings, "
            "never references. Compression does not restrict new combinations. "
            "The memory separates reusable answer "
            "components from complete observed answers using recurrent list syntax "
            "learned from training targets. Internal punctuation is preserved. "
            "Determine which components are independently required by the current "
            "facts, then assemble the complete answer in the requested format. A "
            "component quoted from a combined answer is weakly associated with the "
            "whole source, not separately proven by that quotation. Co-occurrence "
            "does not require including another component; avoid omissions and "
            "unsupported additions. New combinations are allowed. A card "
            "contains a partial quotation, not a complete rule. Use the problem's "
            "facts and instructions to decide applicability. Preserve observed answer "
            "spellings when appropriate; do not choose a label just because it is "
            "listed or frequent. Unseen answers are allowed.\n\n"
            f"Memory:\n{context}\n\nProblem:\n{input}\n\n"
            "Honor the problem's answer format inside final_answer. Return JSON: "
            '{"reasoning": "brief explanation", "final_answer": "answer"}'
        )
        response = self.call_llm(prompt)
        self._prompt_local.context_chars = len(context)
        return extract_json_field(response, "final_answer"), {
            "full_response": response,
            "num_catalogue_labels": len(labels),
            "num_evidence_cards": len(selected),
            "card_indices": selected,
            "inferred_list_separator": self._separator,
            "num_answer_components": len(self._factor_vectors),
            "memory_context_chars": len(context),
            "llm_calls": 1,
            "phrase_grammar_active": grammar_active,
            "num_answer_phrases": len(self._phrases),
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        with self._index_lock:
            if add_examples(self.examples, batch_results):
                self._cards = None
                self._card_index = None
                self._phrases = {}
                self._expressions = {}

    def get_context_length(self) -> int:
        return getattr(self._prompt_local, "context_chars", 0)

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples}, ensure_ascii=False)

    def set_state(self, state: str) -> None:
        with self._index_lock:
            self.examples = json.loads(state).get("examples", [])
            self._cards = None
            self._card_index = None
            self._phrases = {}
            self._expressions = {}
