"""Offline contracts for rehearsal routing, shared citations, and aligned analogies."""

import json
import unittest
from concurrent.futures import ThreadPoolExecutor

from text_classification.agents.rehearsal_route_memory import RehearsalRouteMemory
from text_classification.agents.shared_witness_memory import SharedWitnessMemory
from text_classification.agents.sequence_analogy_memory import SequenceAnalogyMemory, _align, _fragments
from text_classification.inner_loop import load_memory_system
from text_classification.memory_features import example_text, feature_counts, query_text


SYSTEMS = (RehearsalRouteMemory, SharedWitnessMemory, SequenceAnalogyMemory)


def result(text, target):
    return {"input": f"Instructions\n{text}\nEnd", "raw_question": text,
            "ground_truth": target, "prediction": "UNTRUSTED_PREDICTION",
            "was_correct": False, "metadata": {}}


def stub(prompt):
    return '```json\n{"final_answer":"ok"}\n```'


def training():
    return [result("alpha red signal. Other original details.", "red"),
            result("beta blue signal. Other original conditions.", "blue"),
            result("gamma green signal. Original qualifications.", "green"),
            result("alpha red signal. beta blue signal.", "red;blue"),
            result("alpha red signal. gamma green signal.", "red;green")]


class IterationSixTests(unittest.TestCase):
    def test_discovery_cold_start_shared_extraction_and_one_call(self):
        for cls in SYSTEMS:
            calls = []
            memory = load_memory_system(cls.__module__.rsplit(".", 1)[-1],
                                        lambda prompt: calls.append(prompt) or stub(prompt))
            self.assertIs(type(memory), cls)
            before = memory.get_state()
            answer, meta = memory.predict("unseen complete input")
            self.assertEqual(answer, "ok")
            self.assertEqual(meta["llm_calls"], 1)
            self.assertEqual(len(calls), 1)
            self.assertEqual(memory.get_context_length(), 0)
            self.assertEqual(memory.get_state(), before)
            self.assertEqual(memory.get_last_prompt_info()["prompt_text"], calls[0])

    def test_incremental_learning_restore_dedup_and_concurrent_prediction(self):
        for cls in SYSTEMS:
            with self.subTest(system=cls.__name__):
                calls = []
                memory = cls(lambda prompt: calls.append(prompt) or stub(prompt))
                memory.learn_from_batch(training()[:2])
                memory._ensure_cards()
                memory.learn_from_batch(training()[2:])
                memory.learn_from_batch(training())
                memory.learn_from_batch([])
                self.assertFalse(calls)
                self.assertEqual(len(memory.examples), 5)
                context = memory._context("alpha signal")
                self.assertNotIn("UNTRUSTED_PREDICTION", context[0])
                state = memory.get_state()
                clone = cls(stub)
                clone.set_state(state)
                self.assertEqual(context, clone._context("alpha signal"))

                def predict(query):
                    answer, meta = clone.predict(query)
                    return answer, meta, clone.get_context_length(), clone.get_last_prompt_info()

                queries = ["alpha current signal", "beta current signal", "gamma current signal"]
                with ThreadPoolExecutor(max_workers=3) as pool:
                    outputs = list(pool.map(predict, queries))
                for query, (answer, meta, length, info) in zip(queries, outputs):
                    self.assertEqual(answer, "ok")
                    self.assertEqual(length, meta["memory_context_chars"])
                    self.assertLessEqual(length, 30000)
                    self.assertIn(f"Problem:\n{query}", info["prompt_text"])
                self.assertEqual(clone.get_state(), state)
                clone.set_state('{"examples":[]}')
                self.assertEqual(clone._context("alpha")[0], "")

    def test_rehearsal_excludes_all_identical_raw_sources(self):
        memory = RehearsalRouteMemory(stub)
        memory.learn_from_batch([result("shared duplicate original", "red"),
                                 result("shared duplicate original", "blue"),
                                 result("separate source", "green")])
        cards, index = memory._ensure_cards()
        centroids, nearest = memory._experts(index.vectors[0], index, {0, 1})
        for i, card in enumerate(cards):
            if card["target"] in {"red", "blue"}:
                self.assertEqual(centroids[i], 0.0)
                self.assertEqual(nearest[i], 0.0)
        self.assertEqual(memory._advantages[:2], [0.0, 0.0])
        _, meta = memory.predict("no-overlap-字")
        self.assertEqual(meta["retrieval_expert"], "centroid")
        self.assertIsNone(meta["rehearsal_source"])

    def test_shared_references_are_grounded_once_and_expansion_keeps_cards(self):
        memory = SharedWitnessMemory(stub)
        memory.learn_from_batch(training())
        context, _, selected = memory._context("alpha red signal")
        self.assertTrue(selected["expanded"])
        for source in selected["sources"]:
            self.assertEqual(context.count(f"S{source} COMPLETE correct answer:"), 1)
        for i in selected["cards"]:
            card = memory._cards[i]
            self.assertIn(card["source"], selected["sources"])
            self.assertIn(f"Component {json.dumps(card['target'])};", context)
            self.assertIn(card["target"], memory._bundles[memory.examples[card["source"]]["target"]])
        fragments, _ = memory._render(selected["cards"], set())
        for source in selected["expanded"]:
            self.assertIn(example_text(memory.examples[source]), context)
        for i in selected["cards"]:
            label = f"Component {json.dumps(memory._cards[i]['target'])};"
            self.assertIn(label, fragments)
            self.assertIn(label, context)

    def test_alignment_forbids_reuse_crossing_and_zero_matches(self):
        x, y = {"x": 1.0}, {"y": 1.0}
        self.assertEqual(len(_align([x, x], [x])), 1)
        self.assertEqual(len(_align([x, y], [y, x])), 1)
        self.assertEqual([(i, j) for i, j, _ in _align([x, y], [x, y])], [(0, 0), (1, 1)])
        self.assertEqual(_align([x], [y]), [])
        self.assertEqual(_align([], [y]), [])

    def test_rendered_analogies_keep_exact_provenance_and_full_current_problem(self):
        memory = SequenceAnalogyMemory(stub)
        memory.learn_from_batch(training())
        query = "Instructions\nalpha red signal. beta blue signal. novel condition.\nEnd"
        _, meta = memory.predict(query)
        prompt = memory.get_last_prompt_info()["prompt_text"]
        spans = _fragments(query_text(query, memory.examples))
        self.assertTrue(meta["analogy_alignments"])
        for item in meta["analogy_alignments"]:
            pairs = item["pairs"]
            qi = [pair[0] for pair in pairs]
            si = [pair[1] for pair in pairs]
            self.assertEqual(qi, sorted(set(qi)))
            self.assertEqual(si, sorted(set(si)))
            for q, s, score in pairs:
                self.assertGreater(score, 0)
                self.assertIn(f"Current fragment {q} (verbatim): {spans[q]}", prompt)
                source_span = memory._source_spans[item["source"]][s]
                self.assertIn(source_span, example_text(memory.examples[item["source"]]))
                self.assertIn(f"Source fragment {s} (verbatim): {source_span}", prompt)
        self.assertIn(f"Problem:\n{query}", prompt)

    def test_oversized_records_cannot_break_memory_budget(self):
        records = training() + [result("long source. " * 3500, "oversize_" + "z" * 40000)]
        for cls in SYSTEMS:
            with self.subTest(system=cls.__name__):
                memory = cls(stub)
                memory.learn_from_batch(records)
                context, _, _ = memory._context("long source. alpha red signal.")
                self.assertLessEqual(len(context), 30000)
                self.assertNotIn(records[-1]["ground_truth"], context)


if __name__ == "__main__":
    unittest.main()
