import json
import re
import unittest
from concurrent.futures import ThreadPoolExecutor

from text_classification.agents.anchored_edit_memory import AnchoredEditMemory
from text_classification.agents.compositional_target_memory import CompositionalTargetMemory
from text_classification.agents.residual_cover_memory import ResidualCoverMemory
from text_classification.memory_features import query_text


SYSTEMS = (ResidualCoverMemory, CompositionalTargetMemory, AnchoredEditMemory)


def result(question, target, prediction=None):
    return {
        "input": f"Task wrapper\n{question}\nEnd wrapper",
        "raw_question": question,
        "ground_truth": target,
        "prediction": target if prediction is None else prediction,
        "was_correct": prediction is None or prediction == target,
        "metadata": {},
    }


class IterationTwoContractTests(unittest.TestCase):
    def test_cold_start_shared_extraction_and_one_call(self):
        for system in SYSTEMS:
            with self.subTest(system=system.__name__):
                prompts = []

                def llm(prompt):
                    prompts.append(prompt)
                    return '```json\n{"final_answer": "ok"}\n```'

                memory = system(llm)
                before = memory.get_state()
                answer, metadata = memory.predict("unseen question")
                self.assertEqual(answer, "ok")
                self.assertEqual(metadata["num_examples"], 0)
                self.assertEqual(metadata["memory_context_chars"], 0)
                self.assertEqual(memory.get_context_length(), 0)
                self.assertEqual(memory.get_state(), before)
                self.assertEqual(len(prompts), 1)
                self.assertEqual(memory.get_last_prompt_info()["prompt_text"], prompts[0])

    def test_learning_is_deduplicated_and_makes_no_model_calls(self):
        for system in SYSTEMS:
            with self.subTest(system=system.__name__):
                def unexpected_call(prompt):
                    self.fail("Learning must not call the model")

                memory = system(unexpected_call)
                batch = [result("red round", "alpha"), result("blue square", "beta", "alpha")]
                memory.learn_from_batch(batch)
                memory.learn_from_batch(batch)
                memory.learn_from_batch([])
                self.assertEqual(len(memory.examples), 2)
                self.assertEqual(memory.examples[1]["mistake"], "alpha")

    def test_metadata_questions_and_numeric_targets(self):
        for system in SYSTEMS:
            with self.subTest(system=system.__name__):
                memory = system(lambda prompt: '{"final_answer":"ok"}')
                item = result("red round", 17)
                item["metadata"]["raw_question"] = item.pop("raw_question")
                memory.learn_from_batch([item])
                self.assertEqual(memory.examples[0]["raw_question"], "red round")
                self.assertEqual(memory.examples[0]["target"], "17")
                self.assertEqual(query_text(item["input"], memory.examples), "red round")

    def test_state_round_trip_replay_and_wrapper_removal(self):
        batch = [result("red round", "alpha"), result("blue square", "beta")]
        for system in SYSTEMS:
            with self.subTest(system=system.__name__):
                memory = system(lambda prompt: '{"final_answer":"ok"}')
                memory.learn_from_batch(batch)
                state = memory.get_state()
                clone = system(lambda prompt: '{"final_answer":"ok"}')
                clone.set_state(state)
                self.assertEqual(memory.predict(batch[0]["input"]), clone.predict(batch[0]["input"]))
                self.assertEqual(memory.get_state(), state)
                clone.learn_from_batch(batch)
                self.assertEqual(clone.get_state(), state)
                context, _ = memory._context("red round")
                self.assertNotIn("Task wrapper", context)
                self.assertEqual(len(context), memory.get_context_length())

    def test_concurrent_predictions_preserve_learned_state(self):
        for system in SYSTEMS:
            with self.subTest(system=system.__name__):
                memory = system(lambda prompt: '{"final_answer":"ok"}')
                memory.learn_from_batch([
                    result("red round", "alpha"), result("blue square", "beta")
                ])
                before = memory.get_state()
                with ThreadPoolExecutor(max_workers=4) as executor:
                    replies = list(executor.map(memory.predict, ["red round", "blue square"] * 4))
                self.assertTrue(all(answer == "ok" for answer, _ in replies))
                self.assertEqual(memory.get_state(), before)

    def test_budget_and_injected_case_provenance(self):
        for system in SYSTEMS:
            with self.subTest(system=system.__name__):
                memory = system(lambda prompt: '{"final_answer":"ok"}')
                memory.learn_from_batch([
                    result("red round " * 4000, "huge"),
                    result("red round", "alpha"),
                    result("blue square", "beta"),
                ])
                _, metadata = memory.predict("red round")
                context, selected = memory._context("red round")
                self.assertLessEqual(len(context), 30000)
                self.assertEqual(len(context), metadata["memory_context_chars"])
                self.assertNotIn(0, selected)
                self.assertIn(1, selected)
                self.assertNotIn("Verified answer: huge", context)

    def test_loader_discovers_only_the_new_class(self):
        from text_classification.inner_loop import load_memory_system

        for name, system in (
            ("residual_cover_memory", ResidualCoverMemory),
            ("compositional_target_memory", CompositionalTargetMemory),
            ("anchored_edit_memory", AnchoredEditMemory),
        ):
            with self.subTest(name=name):
                self.assertIsInstance(load_memory_system(name, lambda prompt: "{}"), system)


class ResidualCoverageTests(unittest.TestCase):
    def test_redundant_neighbor_loses_to_complementary_witness(self):
        class ToyIndex:
            vectors = [{"first": 1.0}, {"first": 0.9}, {"second": 1.0}]

            def scores(self, query):
                return [0.9, 0.85, 0.6]

            def vector(self, counts):
                return {"first": 0.6, "second": 0.4}

        memory = ResidualCoverMemory(lambda prompt: "{}")
        memory._index = ToyIndex()
        self.assertEqual(memory._select_witnesses("query")[:2], [0, 2])

    def test_zero_overlap_abstains_from_irrelevant_evidence(self):
        memory = ResidualCoverMemory(lambda prompt: "{}")
        memory.learn_from_batch([result("aaaa", "alpha")])
        self.assertEqual(memory._context("zzzz"), ("", []))

    def test_selection_is_independent_of_target_identity(self):
        memory = ResidualCoverMemory(lambda prompt: "{}")
        memory.learn_from_batch([result(f"red feature{position}", f"label{position}") for position in range(9)])
        selected = memory._select_witnesses("red feature2")
        for example in memory.examples:
            example["target"] = "same"
        self.assertEqual(memory._select_witnesses("red feature2"), selected)
        self.assertEqual(len(set(selected)), 6)


class CompositionalTargetTests(unittest.TestCase):
    def test_description_length_discovers_reusable_compounds(self):
        memory = CompositionalTargetMemory(lambda prompt: "{}")
        targets = ("alpha", "beta", "gamma", "alpha;beta", "beta;gamma")
        memory.learn_from_batch([result(f"feature{position}", target) for position, target in enumerate(targets)])
        schema = memory._get_schema()
        self.assertEqual(schema["separator"], ";")
        self.assertEqual(schema["parts"]["alpha;beta"], ("alpha", "beta"))
        self.assertEqual(schema["support"]["beta"], 3)
        context, selected = memory._context("feature0")
        self.assertIn("Verified answer: alpha;beta", context)
        for identifiers in re.findall(r"supplied case IDs: (\[[^\n]*\])", context):
            self.assertTrue(set(json.loads(identifiers)) <= set(selected))

    def test_punctuation_alone_does_not_force_output_factorization(self):
        memory = CompositionalTargetMemory(lambda prompt: "{}")
        memory.learn_from_batch([
            result("first", "opaque(01).blob(02)"),
            result("second", "opaque(03).blob(04)"),
        ])
        self.assertEqual(memory._get_schema()["separator"], "")

    def test_schema_invalidates_after_learning_and_restore(self):
        memory = CompositionalTargetMemory(lambda prompt: "{}")
        memory.learn_from_batch([result("first", "alpha")])
        self.assertEqual(memory._get_schema()["support"]["alpha"], 1)
        memory.learn_from_batch([result("second", "alpha")])
        self.assertEqual(memory._get_schema()["support"]["alpha"], 2)
        memory.set_state('{"examples": []}')
        self.assertFalse(memory._get_schema()["support"])
        self.assertEqual(memory._context("query"), ("", []))


class AnchoredEditTests(unittest.TestCase):
    def test_edits_exactly_reconstruct_their_verified_source(self):
        source = "prefix red cube suffix"
        target = "prefix blue cube suffix"
        program = AnchoredEditMemory._compile_program(source, target)
        self.assertTrue(program)
        self.assertEqual(AnchoredEditMemory._reconstruct(source, program), target)
        self.assertTrue(AnchoredEditMemory._matching_edits(source, program))
        self.assertEqual(AnchoredEditMemory._matching_edits(source + source, program), [])
        self.assertEqual(AnchoredEditMemory._matching_edits("unrelated", program), [])

    def test_insert_delete_and_unicode_spans(self):
        for source, target in (
            ("prefix red cube suffix", "prefix cube suffix"),
            ("prefix red cube suffix", "prefix red tall cube suffix"),
            ("prefix \u03b1\u03b2 cube suffix", "prefix \u03b1\u03b3 cube suffix"),
        ):
            with self.subTest(source=source):
                program = AnchoredEditMemory._compile_program(source, target)
                self.assertTrue(program)
                self.assertEqual(AnchoredEditMemory._reconstruct(source, program), target)

    def test_unrelated_outputs_never_become_rewrite_rules(self):
        self.assertEqual(AnchoredEditMemory._compile_program("unrelated long description", "yes"), [])

    def test_programs_are_source_bound_and_checkpoint_rebuildable(self):
        source, target = "prefix red cube suffix", "prefix blue cube suffix"
        memory = AnchoredEditMemory(lambda prompt: '{"final_answer":"ok"}')
        memory.learn_from_batch([result(source, target)])
        memory.learn_from_batch([result("unrelated long description", "yes")])
        clone = AnchoredEditMemory(lambda prompt: '{"final_answer":"ok"}')
        clone.set_state(memory.get_state())
        self.assertEqual(clone._programs, memory._programs)
        context, selected = memory._context(source)
        self.assertIn("Verified edit ledger for supplied case 0", context)
        self.assertIn(0, selected)
        self.assertNotIn(1, memory._programs)

    def test_invalid_offsets_and_stale_source_spans_are_rejected(self):
        self.assertIsNone(AnchoredEditMemory._reconstruct("abc", [
            {"start": 1, "end": 8, "old": "b", "new": "x"}
        ]))
        self.assertIsNone(AnchoredEditMemory._reconstruct("abc", [
            {"start": 1, "end": 2, "old": "wrong", "new": "x"}
        ]))


if __name__ == "__main__":
    unittest.main()
