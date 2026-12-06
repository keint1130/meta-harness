import json
import re
import unittest
from concurrent.futures import ThreadPoolExecutor

from text_classification.agents.component_witness_memory import ComponentWitnessMemory
from text_classification.agents.field_partition_memory import FieldPartitionMemory
from text_classification.memory_features import SparseIndex, query_text


def result(question, target, prediction=None):
    return {
        "input": f"Task wrapper\n{question}\nEnd wrapper",
        "metadata": {"raw_question": question},
        "ground_truth": target,
        "prediction": target if prediction is None else prediction,
        "was_correct": prediction is None or prediction == target,
    }


def systems():
    from text_classification.agents.draft_audit_memory import DraftAuditMemory

    return (FieldPartitionMemory, ComponentWitnessMemory, DraftAuditMemory)


def examples():
    return [
        result(f"Kind: {kind}\nPayload: {kind} token {position}", f"label{position}")
        for kind in ("left", "right") for position in range(6)
    ]


class IterationThreeContractTests(unittest.TestCase):
    def test_cold_start_extraction_and_prompt_tracking(self):
        for system in systems():
            with self.subTest(system=system.__name__):
                prompts = []

                def llm(prompt):
                    prompts.append(prompt)
                    return '```json\n{"final_answer":"ok"}\n```'

                memory = system(llm)
                before = memory.get_state()
                answer, metadata = memory.predict("unseen question")
                self.assertEqual(answer, "ok")
                self.assertEqual(len(prompts), 1)
                self.assertEqual(metadata["num_examples"], 0)
                self.assertEqual(metadata["memory_context_chars"], 0)
                self.assertEqual(memory.get_context_length(), 0)
                self.assertEqual(memory.get_state(), before)
                self.assertEqual(memory.get_last_prompt_info()["prompt_text"], prompts[-1])

    def test_learning_is_verified_deduplicated_and_model_free(self):
        for system in systems():
            with self.subTest(system=system.__name__):
                def unexpected(prompt):
                    self.fail("Learning must not call a model")

                memory = system(unexpected)
                batch = [result("red round", "alpha", "wrong"), result("blue square", "beta")]
                memory.learn_from_batch(batch)
                state = memory.get_state()
                memory.learn_from_batch(batch)
                self.assertEqual(memory.get_state(), state)
                self.assertEqual(len(memory.examples), 2)
                self.assertEqual(memory.examples[0]["target"], "alpha")
                self.assertEqual(memory.examples[0]["mistake"], "wrong")
                self.assertEqual(memory.examples[0]["raw_question"], "red round")

    def test_round_trip_and_wrapper_removal(self):
        for system in systems():
            with self.subTest(system=system.__name__):
                memory = system(lambda prompt: '{"final_answer":"ok"}')
                memory.learn_from_batch(examples())
                memory.predict(examples()[0]["input"])
                state = memory.get_state()
                clone = system(lambda prompt: '{"final_answer":"ok"}')
                clone.set_state(state)
                self.assertEqual(memory.predict(examples()[0]["input"]), clone.predict(examples()[0]["input"]))
                self.assertEqual(memory.get_state(), state)
                query = query_text(examples()[0]["input"], memory.examples)
                context, _ = memory._context(query)
                self.assertNotIn("Task wrapper", context)

    def test_concurrent_predictions_do_not_learn(self):
        for system in systems():
            with self.subTest(system=system.__name__):
                memory = system(lambda prompt: '{"final_answer":"ok"}')
                memory.learn_from_batch(examples())
                before = memory.get_state()
                with ThreadPoolExecutor(max_workers=4) as executor:
                    answers = list(executor.map(memory.predict, [row["input"] for row in examples()[:8]]))
                self.assertTrue(all(answer == "ok" for answer, _ in answers))
                self.assertEqual(memory.get_state(), before)

    def test_budget_and_provenance_skip_oversize_cases(self):
        for system in systems():
            with self.subTest(system=system.__name__):
                memory = system(lambda prompt: '{"final_answer":"ok"}')
                memory.learn_from_batch([
                    result("red round " * 4000, "huge"),
                    result("red round", "alpha"), result("blue square", "beta"),
                ])
                _, metadata = memory.predict("red round")
                context, selected = memory._context("red round")
                self.assertLessEqual(len(context), 30000)
                self.assertNotIn(0, selected)
                self.assertIn(1, selected)
                self.assertNotIn("Verified answer: huge", context)
                self.assertLessEqual(metadata["memory_context_chars"], 30000)
                for identifiers in re.findall(r"supplied case IDs: (\[[^\n]*?\])", context):
                    self.assertTrue(set(json.loads(identifiers)) <= set(selected))

    def test_restore_empty_invalidates_all_caches(self):
        for system in systems():
            with self.subTest(system=system.__name__):
                memory = system(lambda prompt: '{"final_answer":"ok"}')
                memory.learn_from_batch(examples())
                memory.predict(examples()[0]["input"])
                memory.set_state('{"examples":[]}')
                self.assertEqual(memory._context("query"), ("", []))
                self.assertEqual(memory.get_context_length(), 0)

    def test_loader_discovers_new_classes(self):
        from text_classification.inner_loop import load_memory_system

        for name, system in zip(
            ("field_partition_memory", "component_witness_memory", "draft_audit_memory"), systems()
        ):
            with self.subTest(name=name):
                self.assertIsInstance(load_memory_system(name, lambda prompt: "{}"), system)


class FieldPartitionTests(unittest.TestCase):
    def test_detects_repeated_categorical_fields_without_target_information(self):
        memory = FieldPartitionMemory(lambda prompt: "{}")
        memory.learn_from_batch(examples())
        self.assertEqual(list(memory._get_routes()), ["kind"])
        routes = memory._get_routes()
        for example in memory.examples:
            example["target"] = "same"
        memory._routes = None
        self.assertEqual(memory._get_routes(), routes)

    def test_field_parser_normalizes_and_rejects_duplicates(self):
        self.assertEqual(FieldPartitionMemory._field_values(" Kind ： LEFT \nPayload: value"),
                         {"kind": "left", "payload": "value"})
        self.assertEqual(FieldPartitionMemory._field_values("Kind: left\nKIND: right"), {})
        self.assertEqual(FieldPartitionMemory._field_values("Answer: \nfree prose"), {})

    def test_dual_path_keeps_local_payload_and_global_evidence(self):
        memory = FieldPartitionMemory(lambda prompt: "{}")
        memory.learn_from_batch(examples())
        query = "Kind: left\nPayload: right token 5"
        ranking = memory._rank_cases(query)
        self.assertTrue(all(position < 6 for position in ranking[:4]))
        self.assertEqual(len(set(ranking)), len(memory.examples))
        self.assertIn("right token 5", memory._payload(query))
        self.assertNotIn("Kind:", memory._payload(query))
        context, selected = memory._context(query)
        self.assertIn("Observed input partition", context)
        self.assertEqual(len(selected), 6)

    def test_unknown_or_ambiguous_categories_fall_back(self):
        memory = FieldPartitionMemory(lambda prompt: "{}")
        memory.learn_from_batch(examples())
        for query in ("Kind: unseen\nPayload: token", "Kind: left\nKind: right\nPayload: token"):
            with self.subTest(query=query):
                self.assertIsNone(memory._route_for(query))
                scores = memory._get_index().scores(query)
                expected = sorted(range(len(scores)), key=lambda position: (-scores[position], position))
                self.assertEqual(memory._rank_cases(query), expected)

    def test_learning_rebuilds_bucket_indexes(self):
        memory = FieldPartitionMemory(lambda prompt: "{}")
        memory.learn_from_batch(examples())
        memory._rank_cases("Kind: left\nPayload: new token")
        self.assertTrue(memory._payload_indexes)
        memory.learn_from_batch([result("Kind: left\nPayload: new token", "new")])
        self.assertFalse(memory._payload_indexes)
        self.assertIn(12, memory._get_routes()["kind"]["left"])


class ComponentWitnessTests(unittest.TestCase):
    def make_memory(self):
        memory = ComponentWitnessMemory(lambda prompt: '{"final_answer":"ok"}')
        memory.learn_from_batch([result(text, target) for text, target in (
            ("red round bright", "alpha;beta"), ("red square bright", "alpha;gamma"),
            ("blue round dull", "beta;delta"), ("blue square dull", "gamma;delta"),
            ("red round dim", "alpha;beta"), ("green round bright", "epsilon;beta"),
            ("green square bright", "epsilon;gamma"), ("blue triangle dim", "delta;zeta"),
        )])
        return memory

    def test_component_graph_links_different_compound_targets(self):
        memory = self.make_memory()
        self.assertEqual(memory._get_schema()["separator"], ";")
        graph = memory._get_graph()
        self.assertEqual(graph["alpha"], [0, 1, 4])
        chosen = memory._select_witnesses("red round bright")
        self.assertIn(0, chosen)
        self.assertIn(1, chosen)
        self.assertEqual(len(set(chosen)), 6)

    def test_component_witnesses_do_not_present_frequency_as_confidence(self):
        memory = self.make_memory()
        context, selected = memory._context("red round bright")
        self.assertIn("distinct supplied companion sets", context)
        _, metadata = memory.predict("red round bright")
        for component, positions in metadata["witness_components"].items():
            self.assertTrue(set(positions) <= set(selected))
            for position in positions:
                self.assertIn(component, memory._get_schema()["parts"][memory.examples[position]["target"]])

    def test_opaque_unique_outputs_use_nearest_sources(self):
        memory = ComponentWitnessMemory(lambda prompt: "{}")
        memory.learn_from_batch([result(f"feature {position}", f"opaque{position}") for position in range(8)])
        scores = memory._get_index().scores("feature 2")
        expected = sorted(range(len(scores)), key=lambda position: (-scores[position], position))[:6]
        self.assertEqual(memory._select_witnesses("feature 2"), expected)

    def test_graph_invalidates_after_learning(self):
        memory = self.make_memory()
        memory._get_graph()
        memory.learn_from_batch([result("new red bright", "alpha;gamma")])
        self.assertIsNone(memory._graph)
        self.assertIn(8, memory._get_graph()["alpha"])


class DraftAuditTests(unittest.TestCase):
    def make_memory(self, responses=None):
        from text_classification.agents.draft_audit_memory import DraftAuditMemory

        prompts = []
        replies = iter(responses or ['{"final_answer":"label7"}', '{"final_answer":"verified"}'])

        def llm(prompt):
            prompts.append(prompt)
            return next(replies)

        memory = DraftAuditMemory(llm)
        memory.learn_from_batch([
            result(f"shared red feature {position}", f"label{position}") for position in range(10)
        ])
        return memory, prompts

    def test_draft_is_unverified_and_second_call_can_override_it(self):
        memory, prompts = self.make_memory()
        state = memory.get_state()
        answer, metadata = memory.predict("shared red feature 0")
        self.assertEqual(answer, "verified")
        self.assertEqual(len(prompts), 2)
        self.assertNotIn("Verified case", prompts[0])
        self.assertIn("Unverified draft", prompts[1])
        self.assertEqual(metadata["draft_answer"], "label7")
        self.assertEqual(memory.get_state(), state)
        self.assertEqual(memory.get_last_prompt_info()["prompt_text"], prompts[1])

    def test_wrong_draft_cannot_displace_four_query_neighbors(self):
        memory, _ = self.make_memory()
        query = "shared red feature 0"
        scores = memory._get_index().scores(query)
        nearest = sorted(range(len(scores)), key=lambda position: (-scores[position], position))[:4]
        chosen = memory._select_cases(query, "label7")
        self.assertEqual(chosen[:4], nearest)
        self.assertIn(7, chosen)
        self.assertEqual(len(set(chosen)), 6)

    def test_empty_or_unknown_draft_keeps_query_only_order(self):
        memory, _ = self.make_memory()
        query = "shared red feature 0"
        scores = memory._get_index().scores(query)
        nearest = sorted(range(len(scores)), key=lambda position: (-scores[position], position))[:6]
        for draft in ("", "ZZZZZZ"):
            self.assertEqual(memory._select_cases(query, draft), nearest)

    def test_malformed_draft_is_not_learned_and_still_audited(self):
        memory, prompts = self.make_memory(["not json", '{"final_answer":"verified"}'])
        answer, metadata = memory.predict("shared red feature 0")
        self.assertEqual(answer, "verified")
        self.assertEqual(metadata["draft_answer"], "")
        self.assertEqual(len(prompts), 2)
        self.assertTrue(all(example["target"].startswith("label") for example in memory.examples))

    def test_learning_invalidates_answer_index(self):
        memory, _ = self.make_memory()
        memory._select_cases("shared red", "label7")
        self.assertIsInstance(memory._target_index, SparseIndex)
        memory.learn_from_batch([result("shared red extra", "new output")])
        self.assertIsNone(memory._target_index)
        self.assertEqual(len(memory._get_target_index().counts), 11)

    def test_no_answer_side_evidence_without_input_overlap(self):
        memory, _ = self.make_memory()
        scores = memory._get_index().scores("ZZZZZZ")
        self.assertTrue(all(score == 0 for score in scores))
        self.assertEqual(memory._select_cases("ZZZZZZ", "label7"), list(range(6)))


if __name__ == "__main__":
    unittest.main()
