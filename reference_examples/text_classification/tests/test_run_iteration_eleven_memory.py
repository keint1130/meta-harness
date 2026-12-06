"""Focused mechanism and lifecycle checks; every model response is scripted."""

import json
import re
import unittest
from concurrent.futures import ThreadPoolExecutor

from text_classification.agents.answer_factor_memory import AnswerFactorMemory
from text_classification.agents.answer_bridge_memory import AnswerBridgeMemory, _bridge_order
from text_classification.agents.anchor_window_memory import (
    AnchorWindowMemory, _anchor_window, _source_spans,
)
from text_classification.agents.phrase_grammar_memory import (
    PhraseGrammarMemory, _encode, _decode, _learn_phrases,
)
from text_classification.inner_loop import load_memory_system
from text_classification.memory_features import example_text, feature_counts


SYSTEMS = (AnswerBridgeMemory, AnchorWindowMemory, PhraseGrammarMemory)


def records():
    return [
        {"input": "Instructions\n" + text + "\nEnd", "prediction": "unverified",
         "ground_truth": target, "was_correct": False,
         "metadata": {"raw_question": text}}
        for text, target in [
            ("amber. Keep intervening conditions. cobalt.", "canonical_alpha_response;canonical_beta_response"),
            ("amber and isolated evidence.", "canonical_alpha_response"),
            ("cobalt plus different evidence.", "canonical_beta_response;canonical_gamma_response"),
            ("another complete case.", "canonical_gamma_response"),
        ]
    ]


class IterationElevenTests(unittest.TestCase):
    def test_discovery_cold_start_and_standard_extraction(self):
        for cls in SYSTEMS:
            seen = []
            system = load_memory_system(cls.__module__.rsplit(".", 1)[-1],
                                        lambda p: seen.append(p) or '```json\n{"final_answer":"ok"}\n```')
            self.assertIs(type(system), cls)
            before = system.get_state()
            answer, meta = system.predict("unseen")
            self.assertEqual(answer, "ok")
            self.assertEqual(len(seen), meta["llm_calls"])
            self.assertEqual(meta["llm_calls"], 1)
            self.assertEqual(meta["memory_context_chars"], 0)
            self.assertEqual(system.get_state(), before)

    def test_verified_learning_dedup_rebuild_and_restore(self):
        for cls in SYSTEMS:
            calls = []
            system = cls(lambda p: calls.append(p) or '{"final_answer":"new answer"}')
            for row in records():
                system.learn_from_batch([row])
                system._context(row["input"])
            self.assertEqual(calls, [])
            self.assertNotIn("unverified", {e["target"] for e in system.examples})
            before = system.get_state()
            context = system._context(records()[0]["input"])
            system.learn_from_batch(records())
            self.assertEqual(system.get_state(), before)
            restored = cls(lambda _: '{}')
            restored.set_state(before)
            self.assertEqual(restored._context(records()[0]["input"]), context)
            self.assertEqual(system.predict("unseen")[0], "new answer")
            self.assertEqual(system.get_state(), before)
            system.set_state('{"examples":[]}')
            _, meta = system.predict("unseen")
            self.assertEqual(meta["num_answer_components"], 0)
            self.assertEqual(meta.get("answer_wording_match_indices", []), [])
            self.assertEqual(meta.get("anchor_windows", []), [])

    def test_bridge_rescues_answer_vocabulary_and_preserves_unmatched_tail(self):
        self.assertEqual(_bridge_order([.9, .6, .1], [0, 0, 1]), [2, 0, 1])
        self.assertEqual(_bridge_order([.1, .9, .6], [0, 0, 0]), [1, 2, 0])
        self.assertEqual(_bridge_order([], []), [])
        system = AnswerBridgeMemory(lambda _: '{}')
        system.learn_from_batch(records())
        cards, _ = system._ensure_cards()
        self.assertEqual(len(system._title_index.vectors), len(cards))
        # A query can reach answer wording absent from all source bodies.
        _, meta = system.predict("canonical_gamma_response")
        self.assertTrue(meta["answer_wording_match_indices"])
        first = meta["card_indices"][0]
        self.assertEqual(cards[first]["target"], "canonical_gamma_response")

    def test_bridge_unmatched_query_uses_exact_base_context(self):
        system = AnswerBridgeMemory(lambda _: '{}')
        base = AnswerFactorMemory(lambda _: '{}')
        system.learn_from_batch(records())
        base.set_state(system.get_state())
        self.assertEqual(system._context("***"), base._context("***"))

    def test_anchor_keeps_intervening_conditions_and_obeys_interval_cap(self):
        text = "amber. Never transfer without checking conditions. cobalt."
        spans = _source_spans(text)
        terms = [set(feature_counts(text[a:b])) for a, b in spans]
        start, end, score = _anchor_window(spans, terms, {"w:amber": 1, "w:cobalt": 1})
        self.assertEqual(text[start:end], text)
        self.assertEqual(score, 2)
        text = "amber." + "x" * 900 + ".cobalt."
        spans = _source_spans(text)
        terms = [set(feature_counts(text[a:b])) for a, b in spans]
        start, end, score = _anchor_window(spans, terms, {"w:amber": 1, "w:cobalt": 1})
        self.assertLessEqual(end - start, 780)
        self.assertEqual(score, 1)
        self.assertEqual(_anchor_window(spans, terms, {}), (0, 0, 0.0))

    def test_anchor_source_provenance_and_lossless_partition(self):
        text = "\n  a。\n" + "long" * 180 + ";  end  "
        spans = _source_spans(text)
        self.assertEqual("".join(text[a:b] for a, b in spans), text)
        system = AnchorWindowMemory(lambda _: '{"final_answer":"ok"}')
        system.learn_from_batch(records())
        context, _, _ = system._context("amber cobalt")
        cards, _ = system._ensure_cards()
        self.assertTrue(system._prompt_local.anchor_records)
        for item in system._prompt_local.anchor_records:
            source = item["source"]
            start, end = item["interval"]
            quote = example_text(system.examples[source])[start:end]
            self.assertIn(quote, context)
            self.assertIn(cards[item["card"]]["target"],
                          system._bundles[system.examples[source]["target"]])

    def test_phrase_grammar_exact_escaping_overlap_and_unknown_references(self):
        phrases = {"a very long phrase": "C0", "long phrase": "C1"}
        for text in ["", 'C0+B2 "literal"\n', "a very long phrase; long phrase",
                     " a very long phrase + a very long phrase ", "孤立した文字列"]:
            self.assertEqual(_decode(_encode(text, phrases), phrases), text)
        for invalid in ["C99", "C0+", 'C0;"oops"', "__import__('os')"]:
            with self.assertRaises(ValueError):
                _decode(invalid, phrases)
        self.assertEqual(_learn_phrases(["x"], ["x", ""]), {})

    def test_phrase_grammar_context_has_closed_exact_references(self):
        system = PhraseGrammarMemory(lambda _: '{"final_answer":"actual spelling"}')
        system.learn_from_batch(records())
        context, labels, selected, active = system._grammar_context("amber cobalt")
        self.assertTrue(active)
        table = context.split("\n\nReusable components", 1)[0]
        phrases = {}
        bundles = {}
        for line in table.splitlines():
            if re.match(r"C\d+=", line):
                reference, value = line.split("=", 1)
                phrases[json.loads(value)] = reference
            if re.match(r"B\d+=", line):
                reference, expression = line.split("=", 1)
                bundles[reference] = _decode(expression, phrases)
        self.assertEqual(list(bundles.values()), labels)
        for i in selected:
            card = system._cards[i]
            self.assertIn(card["source_bundle"], bundles.values())
            self.assertEqual(_decode(system._expressions[card["target"]], phrases), card["target"])
        self.assertEqual(system.predict("amber")[0], "actual spelling")

    def test_oversized_grammar_falls_back_without_dangling_references(self):
        system = PhraseGrammarMemory(lambda _: '{}')
        system.learn_from_batch([{"input": "source", "ground_truth": "z" * 8500}])
        context, _, selected, active = system._grammar_context("source")
        self.assertFalse(active)
        self.assertEqual(selected, [0])
        self.assertLessEqual(len(context), 30000)
        self.assertNotIn("Exact answer grammar:", context)

    def test_concurrent_predictions_keep_state_and_thread_local_metadata(self):
        for cls in SYSTEMS:
            system = cls(lambda _: '{"final_answer":"ok"}')
            system.learn_from_batch(records())
            before = system.get_state()

            def predict(query):
                answer, meta = system.predict(query)
                self.assertEqual(system.get_context_length(), meta["memory_context_chars"])
                self.assertLessEqual(meta["memory_context_chars"], 30000)
                self.assertIn(query, system.get_last_prompt_info()["prompt_text"])
                return answer

            with ThreadPoolExecutor(max_workers=4) as pool:
                self.assertEqual(list(pool.map(predict, ["amber", "cobalt", "***", "new"] * 2)), ["ok"] * 8)
            self.assertEqual(system.get_state(), before)


if __name__ == "__main__":
    unittest.main()
