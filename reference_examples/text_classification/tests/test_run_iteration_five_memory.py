"""Offline checks for attributed evidence, block panels, and correction promotion."""

import json
import unittest
from concurrent.futures import ThreadPoolExecutor

from text_classification.agents.attributed_span_memory import AttributedSpanMemory
from text_classification.agents.episode_panel_memory import EpisodePanelMemory, _blocks
from text_classification.agents.retrieval_exception_memory import RetrievalExceptionMemory
from text_classification.inner_loop import load_memory_system
from text_classification.memory_features import dot, example_text, feature_counts


SYSTEMS = (AttributedSpanMemory, EpisodePanelMemory, RetrievalExceptionMemory)


def result(text, target):
    return {"input": f"Instructions\n{text}\nEnd", "raw_question": text,
            "ground_truth": target, "prediction": "untrusted answer",
            "was_correct": False, "metadata": {}}


def stub(prompt):
    return '```json\n{"final_answer":"ok"}\n```'


def training():
    return [result("alpha red signal. Other original details.", "red"),
            result("beta blue signal. Other original conditions.", "blue"),
            result("gamma green signal. Original qualifications.", "green"),
            result("alpha red signal. beta blue signal.", "red;blue"),
            result("alpha red signal. gamma green signal.", "red;green")]


class IterationFiveTests(unittest.TestCase):
    def test_discovery_cold_start_one_call_and_shared_extraction(self):
        for cls in SYSTEMS:
            calls = []
            memory = load_memory_system(cls.__module__.rsplit(".", 1)[-1],
                                        lambda prompt: calls.append(prompt) or stub(prompt))
            self.assertIs(type(memory), cls)
            before = memory.get_state()
            answer, meta = memory.predict("unseen")
            self.assertEqual(answer, "ok")
            self.assertEqual(meta["llm_calls"], 1)
            self.assertEqual(len(calls), 1)
            self.assertEqual(memory.get_last_prompt_info()["prompt_text"], calls[0])
            self.assertEqual(memory.get_context_length(), 0)
            self.assertEqual(memory.get_state(), before)

    def test_incremental_learning_deduplication_restore_and_thread_local_tracking(self):
        for cls in SYSTEMS:
            with self.subTest(system=cls.__name__):
                memory = cls(stub)
                memory.learn_from_batch(training()[:2])
                memory._ensure_cards()
                memory.learn_from_batch(training()[2:])
                memory.learn_from_batch(training())
                memory.learn_from_batch([])
                self.assertEqual(len(memory.examples), 5)
                state = memory.get_state()
                clone = cls(stub)
                clone.set_state(state)
                self.assertEqual(memory._context("alpha signal"), clone._context("alpha signal"))
                self.assertNotIn("untrusted answer", memory._context("alpha signal")[0])
                def predict(query):
                    answer, meta = clone.predict(query)
                    return answer, meta, clone.get_context_length(), clone.get_last_prompt_info()
                queries = ["alpha current signal", "beta current signal", "gamma current signal"]
                with ThreadPoolExecutor(max_workers=3) as pool:
                    results = list(pool.map(predict, queries))
                for query, (answer, meta, length, info) in zip(queries, results):
                    self.assertEqual(answer, "ok")
                    self.assertEqual(length, meta["memory_context_chars"])
                    self.assertLessEqual(length, 30000)
                    self.assertIn(f"Problem:\n{query}", info["prompt_text"])
                self.assertEqual(clone.get_state(), state)
                clone.set_state('{"examples":[]}')
                self.assertEqual(clone._context("alpha")[0], "")

    def test_span_responsibilities_partition_combined_source_evidence(self):
        memory = AttributedSpanMemory(stub)
        memory.learn_from_batch(training())
        cards, index = memory._ensure_cards()
        red = next(i for i, card in enumerate(cards) if card["target"] == "red")
        blue = next(i for i, card in enumerate(cards) if card["target"] == "blue")
        for text in ("alpha red signal.", " beta blue signal."):
            shares = [next(choice[3] for choice in memory._span_options[i]
                           if choice[0] == 3 and choice[1] == text) for i in (red, blue)]
            self.assertAlmostEqual(sum(shares), 1.0)
            self.assertTrue(all(0 <= share <= 1 for share in shares))
            if "alpha" in text:
                self.assertGreater(shares[0], shares[1])
            else:
                self.assertGreater(shares[1], shares[0])
        query = index.vector(feature_counts("beta blue signal"))
        source, quote, vector, _ = memory._best_span(blue, query)
        self.assertIn(quote, example_text(memory.examples[source]))
        self.assertIn("blue", memory._bundles[memory.examples[source]["target"]])
        self.assertGreater(dot(query, vector), 0)

    def test_block_partition_preserves_whitespace_and_round_robin_covers_owners(self):
        text = "alpha red signal.\n\n" * 40 + "beta blue signal.\n" * 40
        self.assertEqual("".join(_blocks(text)), text)
        self.assertTrue(all(len(block) <= 520 for block in _blocks(text)))
        memory = EpisodePanelMemory(stub)
        memory.learn_from_batch(training())
        blocks, queries, owners, order = memory._panel_order(text)
        represented = set(owners)
        self.assertEqual({owners[i] for i in order[:len(represented)]}, represented)
        context, _, selected = memory._context(text)
        self.assertEqual(len({item["card"] for item in selected}), len(selected))
        for item in selected:
            self.assertIn(blocks[item["block"]], context)
            self.assertIn(memory.examples[item["source"]]["target"], context)
        self.assertIn("CURRENT TEXT BLOCK", context)
        self.assertLessEqual(len(context), 30000)

    def test_exception_bank_promotes_only_verified_retrieval_disagreements(self):
        memory = RetrievalExceptionMemory(stub)
        batch = [result("alpha common signal first.", "red"),
                 result("alpha common signal second.", "red"),
                 result("alpha common signal third.", "blue")]
        memory.learn_from_batch(batch)
        memory._ensure_cards()
        self.assertEqual(len(memory._exceptions), 1)
        event = memory._exceptions[0]
        self.assertEqual(event["source"], 2)
        self.assertLess(event["prior"], event["source"])
        self.assertEqual(event["missing"], ["blue"])
        self.assertEqual(event["extra"], ["red"])
        self.assertEqual(event["loss"], 1)
        context, _, selected = memory._context("alpha common signal")
        self.assertEqual(selected["exceptions"], [2])
        self.assertIn(example_text(memory.examples[2]), context)
        self.assertIn("retrieval proxy", context)
        self.assertNotIn("untrusted answer", context)
        changed = [{**row, "prediction": "different", "was_correct": True} for row in batch]
        clone = RetrievalExceptionMemory(stub)
        clone.learn_from_batch(changed)
        clone._ensure_cards()
        self.assertEqual(memory._exceptions, clone._exceptions)

    def test_unrelated_query_leaves_correction_bank_budget_to_factor_cards(self):
        memory = RetrievalExceptionMemory(stub)
        memory.learn_from_batch(training())
        context, _, selected = memory._context("zzzzzzzz")
        self.assertEqual(selected["exceptions"], [])
        self.assertNotIn("Training retrieval failures", context)
        self.assertIn("Observed COMPLETE answer bundles", context)

    def test_oversized_records_cannot_hide_short_valid_evidence_or_exceed_budget(self):
        for cls in SYSTEMS:
            memory = cls(stub)
            memory.learn_from_batch([result("large label source.", "X" * 31000),
                                     result("large source. " * 1800, "large"),
                                     result("short original evidence.", "short")])
            context = memory._context("short original evidence")[0]
            self.assertLessEqual(len(context), 30000)
            self.assertIn('"short"', context)
            self.assertIn("short original evidence.", context)


if __name__ == "__main__":
    unittest.main()
