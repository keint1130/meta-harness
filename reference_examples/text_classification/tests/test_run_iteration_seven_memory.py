"""Offline invariants for local prototypes, bundle exceptions, and size witnesses."""

import json
import unittest
from concurrent.futures import ThreadPoolExecutor

from text_classification.agents.mode_prototype_memory import ModePrototypeMemory
from text_classification.agents.bundle_counterexample_memory import BundleCounterexampleMemory
from text_classification.agents.cardinality_witness_memory import CardinalityWitnessMemory
from text_classification.inner_loop import load_memory_system
from text_classification.memory_features import example_text


SYSTEMS = (ModePrototypeMemory, BundleCounterexampleMemory, CardinalityWitnessMemory)


def record(text, target):
    return {"input": f"Instructions\n{text}\nEnd", "ground_truth": target,
            "prediction": "untrusted", "was_correct": False,
            "metadata": {"raw_question": text}}


def training():
    return [record("orchard apple ripe. orchard original details.", "red;blue"),
            record("orchard apple green. orchard original conditions.", "red;blue"),
            record("ocean wave current. ocean original details.", "red"),
            record("ocean wave tide. ocean original conditions.", "red;green"),
            record("meadow grass growing. meadow original details.", "green")]


def stub(prompt):
    return '```json\n{"final_answer":"ok"}\n```'


class IterationSevenTests(unittest.TestCase):
    def test_discovery_cold_start_and_shared_extraction(self):
        for cls in SYSTEMS:
            calls = []
            memory = load_memory_system(cls.__module__.rsplit(".", 1)[-1],
                                        lambda prompt: calls.append(prompt) or stub(prompt))
            self.assertIs(type(memory), cls)
            state = memory.get_state()
            answer, meta = memory.predict("complete unseen input")
            self.assertEqual(answer, "ok")
            self.assertEqual(len(calls), 1)
            self.assertEqual(meta["llm_calls"], 1)
            self.assertEqual(memory.get_context_length(), 0)
            self.assertEqual(memory.get_state(), state)
            self.assertIn("Problem:\ncomplete unseen input", calls[0])

    def test_incremental_learning_dedup_restore_and_concurrency(self):
        queries = ["orchard apple ripe", "ocean wave current", "meadow grass growing"]
        for cls in SYSTEMS:
            with self.subTest(system=cls.__name__):
                calls = []
                memory = cls(lambda prompt: calls.append(prompt) or stub(prompt))
                for row in training():
                    memory.learn_from_batch([row])
                    memory._context("orchard apple")  # Materialize each successive index.
                self.assertEqual(calls, [])
                state = memory.get_state()
                memory.learn_from_batch(training())
                self.assertEqual(memory.get_state(), state)
                contexts = [memory._context(query) for query in queries]
                clone = cls(stub)
                clone.set_state(state)
                self.assertEqual([clone._context(query) for query in queries], contexts)
                def predict(query):
                    answer, meta = clone.predict(query)
                    return answer, meta, clone.get_context_length(), clone.get_last_prompt_info()
                with ThreadPoolExecutor(max_workers=3) as executor:
                    outputs = list(executor.map(predict, queries))
                for query, context, (answer, meta, length, info) in zip(queries, contexts, outputs):
                    self.assertEqual(answer, "ok")
                    self.assertEqual(length, len(context[0]))
                    self.assertEqual(length, meta["memory_context_chars"])
                    self.assertLessEqual(length, 30000)
                    self.assertIn(f"Problem:\n{query}", info["prompt_text"])
                    self.assertNotIn("untrusted", context[0])
                self.assertEqual(clone.get_state(), state)
                clone.set_state('{"examples":[]}')
                self.assertEqual(clone._context("orchard")[0], "")

    def test_modes_partition_support_and_quote_a_member_of_chosen_mode(self):
        memory = ModePrototypeMemory(stub)
        memory.learn_from_batch(training())
        cards, _ = memory._ensure_cards()
        red = next(i for i, card in enumerate(cards) if card["target"] == "red")
        modes = memory._modes[red]
        members = [i for mode in modes for i in mode["members"]]
        self.assertEqual(sorted(members), [0, 1, 2, 3])
        self.assertEqual(len(members), len(set(members)))
        self.assertEqual(len(modes), 2)
        self.assertTrue(any(set(mode["members"]) == {0, 1} for mode in modes))
        orchard = memory._context("orchard apple ripe")[0]
        ocean = memory._context("ocean wave tide")[0]
        self.assertIn('Source 0 COMPLETE correct answer: "red;blue"', orchard)
        self.assertIn('Source 3 COMPLETE correct answer: "red;green"', ocean)
        self.assertIn("orchard apple ripe.", orchard)
        self.assertIn("ocean wave tide.", ocean)

    def test_bundle_exception_pairs_have_verified_joint_and_separate_targets(self):
        memory = BundleCounterexampleMemory(stub)
        memory.learn_from_batch(training())
        context, _, _, pairs = memory._context("orchard apple ripe")
        self.assertTrue(pairs)
        self.assertTrue(any(p["antecedent"] == "red" and p["consequent"] == "blue" for p in pairs))
        for pair in pairs:
            a, b = pair["antecedent"], pair["consequent"]
            joint = pair["joint_source"]
            separate = pair["separate_source"]
            self.assertTrue({a, b} <= set(memory._bundles[memory.examples[joint]["target"]]))
            self.assertIn(a, memory._bundles[memory.examples[separate]["target"]])
            self.assertNotIn(b, memory._bundles[memory.examples[separate]["target"]])
            self.assertIn(f"Together source {joint} COMPLETE correct answer:", context)
            self.assertIn(f"Separated source {separate} COMPLETE correct answer:", context)
        # All factor cards retain the base ranking; comparison records do not promote labels.
        from text_classification.agents.answer_factor_memory import AnswerFactorMemory
        base = AnswerFactorMemory(stub)
        base.set_state(memory.get_state())
        self.assertEqual(memory._context("orchard")[2], base._context("orchard")[2])

    def test_bundle_comparison_requires_recurrence_and_a_real_exception(self):
        memory = BundleCounterexampleMemory(stub)
        memory.learn_from_batch(training()[:2] + [record("orchard other context", "red;blue;green")])
        memory._ensure_cards()
        self.assertFalse(any(rule["antecedent"] == "red" and rule["consequent"] == "blue"
                             for rule in memory._counterexamples))
        memory.learn_from_batch([record("ocean separate case", "red")])
        memory._ensure_cards()
        self.assertTrue(any(rule["antecedent"] == "red" and rule["consequent"] == "blue"
                            for rule in memory._counterexamples))

    def test_count_task_keeps_complete_witnesses_and_allows_unseen_counts(self):
        memory = CardinalityWitnessMemory(stub)
        memory.learn_from_batch(training())
        context, profile = memory._size_context("ocean wave current")
        self.assertEqual(profile["suggested_component_count"], 1)
        self.assertEqual(profile["training_count_histogram"], {1: 2, 2: 3})
        witnesses = profile["count_witness_sources"]
        self.assertEqual(witnesses[0], 2)
        self.assertEqual(len(witnesses), 2)
        for source in witnesses:
            self.assertIn(example_text(memory.examples[source]), context)
            self.assertIn(json.dumps(memory.examples[source]["target"]), context)
        self.assertIn("unseen counts remain possible", context)
        self.assertIsNone(memory._size_context("零匹配字")[1]["suggested_component_count"])

    def test_oversized_size_witness_is_abstained_from(self):
        memory = CardinalityWitnessMemory(stub)
        long = "uniquelongsource " * 1000
        memory.learn_from_batch(training() + [record(long, "orange")])
        context, profile = memory._size_context(long)
        self.assertEqual(context, "")
        self.assertIsNone(profile["suggested_component_count"])

    def test_memory_budget_with_oversized_targets(self):
        data = training() + [record("long source. " * 1000, "z" * 40000)]
        for cls in SYSTEMS:
            memory = cls(stub)
            memory.learn_from_batch(data)
            context = memory._context("long source. orchard apple.")[0]
            self.assertLessEqual(len(context), 30000)
            self.assertNotIn("z" * 40000, context)


if __name__ == "__main__":
    unittest.main()
