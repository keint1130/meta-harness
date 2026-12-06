import json
import unittest
from concurrent.futures import ThreadPoolExecutor

from text_classification.agents.compositional_target_memory import CompositionalTargetMemory
from text_classification.agents.contrastive_metric_memory import ContrastiveMetricMemory
from text_classification.agents.source_dictionary_memory import SourceDictionaryMemory
from text_classification.agents.target_blind_query_memory import TargetBlindQueryMemory
from text_classification.inner_loop import load_memory_system
from text_classification.memory_features import example_text, query_text


SYSTEMS = (ContrastiveMetricMemory, SourceDictionaryMemory, TargetBlindQueryMemory)


def row(question, target, prediction=None):
    return {
        "input": f"Instruction prefix\n{question}\nInstruction suffix",
        "ground_truth": target,
        "prediction": target if prediction is None else prediction,
        "was_correct": prediction is None or prediction == target,
        "metadata": {"raw_question": question},
    }


def training_rows(count=8):
    return [
        row(f"{'amber round warm' if position % 2 else 'violet square cold'} object {position}",
            "alpha" if position % 2 else "beta")
        for position in range(count)
    ]


class IterationFiveContractTests(unittest.TestCase):
    def test_cold_start_and_shared_extraction(self):
        for system in SYSTEMS:
            with self.subTest(system=system.__name__):
                calls = []
                memory = system(lambda prompt: calls.append(prompt) or '```json\n{"final_answer":"ok"}\n```')
                before = memory.get_state()
                answer, metadata = memory.predict("unseen problem")
                self.assertEqual(answer, "ok")
                self.assertEqual(len(calls), 1)
                self.assertEqual(metadata["memory_context_chars"], 0)
                self.assertEqual(metadata["num_examples"], 0)
                self.assertEqual(memory.get_state(), before)
                self.assertEqual(memory.get_last_prompt_info()["prompt_text"], calls[0])

    def test_verified_storage_deduplication_and_wrapper_removal(self):
        for system in SYSTEMS:
            with self.subTest(system=system.__name__):
                memory = system(lambda prompt: '{"queries":[]}')
                batch = [row("literal raw facts", "verified", "wrong")]
                memory.learn_from_batch(batch + batch)
                self.assertEqual(len(memory.examples), 1)
                self.assertEqual(memory.examples[0]["target"], "verified")
                self.assertEqual(memory.examples[0]["mistake"], "wrong")
                self.assertEqual(query_text(batch[0]["input"], memory.examples), "literal raw facts")
                self.assertNotIn("Instruction prefix", memory._context("literal raw facts")[0])

    def test_state_round_trip_and_prediction_does_not_learn(self):
        for system in SYSTEMS:
            with self.subTest(system=system.__name__):
                memory = system(lambda prompt: '{"queries":[],"final_answer":"ok"}')
                memory.learn_from_batch(training_rows())
                state = memory.get_state()
                clone = system(lambda prompt: '{"final_answer":"ok"}')
                clone.set_state(state)
                self.assertEqual(clone.get_state(), state)
                self.assertEqual(clone._context("amber warm"), memory._context("amber warm"))
                clone.predict("amber warm")
                self.assertEqual(clone.get_state(), state)

    def test_memory_budget_and_context_length(self):
        for system in SYSTEMS:
            with self.subTest(system=system.__name__):
                memory = system(lambda prompt: '{"queries":[],"final_answer":"ok"}')
                memory.learn_from_batch([row("common " + "x" * 35000, "big"), row("common small", "small")])
                answer, metadata = memory.predict("common")
                self.assertEqual(answer, "ok")
                self.assertLessEqual(metadata["memory_context_chars"], 30000)
                self.assertEqual(memory.get_context_length(), metadata["memory_context_chars"])
                self.assertIn("small", memory.get_last_prompt_info()["prompt_text"])

    def test_parallel_prediction_and_single_model_call(self):
        for system in SYSTEMS:
            with self.subTest(system=system.__name__):
                calls = []
                memory = system(lambda prompt: calls.append(prompt) or '{"queries":[],"final_answer":"ok"}')
                memory.learn_from_batch(training_rows())
                calls.clear()
                with ThreadPoolExecutor(max_workers=4) as executor:
                    results = list(executor.map(memory.predict, ["amber warm", "violet cold"] * 4))
                self.assertEqual(len(calls), 8)
                self.assertTrue(all(answer == "ok" for answer, metadata in results))

    def test_auto_discovery_selects_candidate_class(self):
        for system in SYSTEMS:
            name = {
                ContrastiveMetricMemory: "contrastive_metric_memory",
                SourceDictionaryMemory: "source_dictionary_memory",
                TargetBlindQueryMemory: "target_blind_query_memory",
            }[system]
            self.assertIsInstance(load_memory_system(name, lambda prompt: "{}"), system)


class ContrastiveMetricTests(unittest.TestCase):
    def test_supported_discriminators_not_common_or_singleton_features(self):
        memory = ContrastiveMetricMemory(lambda prompt: "{}")
        memory.learn_from_batch([
            row("common amber uniqueone", "alpha"), row("common amber uniquetwo", "alpha"),
            row("common violet uniquethree", "beta"), row("common violet uniquefour", "beta"),
        ])
        metric = memory._get_metric()
        self.assertEqual(metric["w:amber"], 1.0)
        self.assertEqual(metric["w:violet"], 1.0)
        self.assertNotIn("w:common", metric)
        self.assertNotIn("w:uniqueone", metric)
        vector = memory._metric_vector(memory._get_index().counts[0])
        self.assertIn("w:uniqueone", vector)
        self.assertAlmostEqual(sum(weight * weight for weight in vector.values()), 1.0)

    def test_metric_changes_when_ground_truth_changes(self):
        memory = ContrastiveMetricMemory(lambda prompt: "{}")
        rows = [row("amber one", "alpha"), row("amber two", "alpha"),
                row("violet three", "beta"), row("violet four", "beta")]
        memory.learn_from_batch(rows)
        original = memory._get_metric()
        shuffled = ContrastiveMetricMemory(lambda prompt: "{}")
        rows[1]["ground_truth"], rows[2]["ground_truth"] = rows[2]["ground_truth"], rows[1]["ground_truth"]
        shuffled.learn_from_batch(rows)
        self.assertNotEqual(original, shuffled._get_metric())

    def test_unique_targets_and_single_class_fall_back_to_base(self):
        for targets in (("same",) * 6, tuple(f"unique{position}" for position in range(6))):
            memory = ContrastiveMetricMemory(lambda prompt: "{}")
            base = CompositionalTargetMemory(lambda prompt: "{}")
            rows = [row(f"object hue {position}", target) for position, target in enumerate(targets)]
            memory.learn_from_batch(rows)
            base.learn_from_batch(rows)
            self.assertEqual(memory._get_metric(), {})
            self.assertEqual(memory._context("hue 3"), base._context("hue 3"))

    def test_anchors_zero_overlap_and_cache_invalidation(self):
        memory = ContrastiveMetricMemory(lambda prompt: "{}")
        memory.learn_from_batch(training_rows(12))
        scores = memory._get_index().scores("amber warm")
        ranking = sorted(range(len(scores)), key=lambda position: (-scores[position], position))
        self.assertEqual(memory._rank("amber warm", scores)[:2], ranking[:2])
        zeros = [0.0] * len(memory.examples)
        self.assertEqual(memory._rank("ZZZ9999", zeros), list(range(len(zeros))))
        self.assertIsNotNone(memory._metric_vectors)
        memory.learn_from_batch([row("new object", "gamma")])
        self.assertIsNone(memory._metric)
        self.assertIsNone(memory._metric_vectors)


class SourceDictionaryTests(unittest.TestCase):
    def test_exact_reconstruction_including_unicode_and_placeholder_text(self):
        memory = SourceDictionaryMemory(lambda prompt: "{}")
        shared = 'Shared literal [0] "quoted" text with spaces\n' * 12
        texts = [f"prefix {position} {shared} suffix {position} \u96ea" for position in range(6)]
        dictionary, segments = memory._encode_sources(texts)
        self.assertTrue(dictionary)
        restored = ["".join(dictionary[part] if type(part) is int else part for part in parts) for parts in segments]
        self.assertEqual(restored, texts)

    def test_encoded_cases_preserve_all_sources_targets_and_errors(self):
        memory = SourceDictionaryMemory(lambda prompt: "{}")
        shared = "Repeated source passage with complete qualifications. " * 20
        memory.learn_from_batch([row(f"case {position}: {shared}", f"target_{position}", "old error") for position in range(6)])
        encoded, selected = memory._pack_cases(list(range(6)))
        self.assertTrue(encoded.startswith("Lossless source dictionary:"))
        payload = json.loads(encoded.split("\n", 1)[1])
        for case in payload["cases"]:
            identifier, parts, answer, mistake = case
            source = "".join(payload["dictionary"][part] if type(part) is int else part for part in parts)
            self.assertEqual(source, example_text(memory.examples[identifier]))
            self.assertEqual(answer, memory.examples[identifier]["target"])
            self.assertEqual(mistake, "old error")
        self.assertEqual(selected, list(range(6)))
        plain = "\n\n".join(f"Verified case {position}:\n{memory._case(position)}" for position in selected)
        self.assertLess(len(encoded), len(plain))

    def test_no_savings_uses_exact_original_prompt(self):
        memory = SourceDictionaryMemory(lambda prompt: '{"final_answer":"ok"}')
        base = CompositionalTargetMemory(lambda prompt: '{"final_answer":"ok"}')
        rows = [row("tiny", "alpha"), row("other", "beta")]
        memory.learn_from_batch(rows)
        base.learn_from_batch(rows)
        memory.predict("tiny")
        base.predict("tiny")
        self.assertEqual(memory.get_last_prompt_info()["prompt_text"], base.get_last_prompt_info()["prompt_text"])

    def test_dictionary_contains_no_targets_and_cannot_expand_context(self):
        memory = SourceDictionaryMemory(lambda prompt: "{}")
        memory.learn_from_batch(training_rows(6))
        encoded, selected = memory._pack_cases(list(range(6)))
        plain = "\n\n".join(f"Verified case {position}:\n{memory._case(position)}" for position in selected)
        self.assertLessEqual(len(encoded), len(plain))
        dictionary, segments = memory._encode_sources([example_text(example) for example in memory.examples])
        self.assertNotIn("alpha", json.dumps(dictionary))
        self.assertNotIn("beta", json.dumps(dictionary))


class TargetBlindQueryTests(unittest.TestCase):
    def test_learning_prompt_hides_targets_and_wrapper(self):
        calls = []
        memory = TargetBlindQueryMemory(lambda prompt: calls.append(prompt) or '{"queries":[]}')
        memory.learn_from_batch([row(f"source facts {position}", f"SECRET_TARGET_{position}") for position in range(8)])
        self.assertEqual(len(calls), 1)
        self.assertNotIn("SECRET_TARGET", calls[0])
        self.assertNotIn("Instruction prefix", calls[0])
        self.assertNotIn("ground_truth", calls[0])
        self.assertEqual(memory.next_checkpoint, 16)

    def test_source_grounding_rejects_bad_ids_quotes_and_shapes(self):
        memory = TargetBlindQueryMemory(lambda prompt: "{}")
        memory.learn_from_batch([row("source literal facts", "alpha")])
        valid = {"source_id": 0, "query": "paraphrased facts", "quotes": ["literal"]}
        self.assertIsNotNone(memory._validate_query(valid, {0}))
        for update in ({"source_id": True}, {"source_id": -1}, {"source_id": 1},
                       {"quotes": []}, {"quotes": ["invented"]}, {"quotes": [""]},
                       {"quotes": "literal"}, {"query": ""}, {"query": "x" * 1001}):
            with self.subTest(update=update):
                self.assertIsNone(memory._validate_query(dict(valid, **update), {0}))
        self.assertIsNone(memory._validate_query(valid, set()))
        self.assertIsNone(memory._validate_query(None, {0}))

    def test_learning_accepts_only_sources_in_the_actual_prompt(self):
        supplied = set()

        def fixture(prompt):
            sources = [json.loads(part) for part in prompt.split("Source inputs:\n", 1)[1].split("\n\n")]
            supplied.update(source["source_id"] for source in sources)
            missing = next(position for position in range(20) if position not in supplied)
            valid = {"source_id": sources[0]["source_id"], "query": "accepted alias", "quotes": ["facts"]}
            invalid = {"source_id": missing, "query": "unexposed alias", "quotes": ["facts"]}
            return json.dumps({"queries": [valid, invalid]})

        memory = TargetBlindQueryMemory(fixture)
        memory.learn_from_batch([row(f"source facts {position}", f"SECRET_{position}") for position in range(20)])
        self.assertEqual(len(memory.queries), 1)
        self.assertEqual(memory.queries[0]["query"], "accepted alias")
        self.assertEqual(memory.attempted_sources, supplied)

    def test_query_limits_deduplication_and_state_revalidation(self):
        memory = TargetBlindQueryMemory(lambda prompt: "{}")
        memory.learn_from_batch([row("source literal facts", "alpha")])
        items = [{"source_id": 0, "query": f"query {position}", "quotes": ["literal"]} for position in range(5)]
        memory._merge_queries(items + items, {0})
        self.assertEqual(len(memory.queries), 3)
        state = json.loads(memory.get_state())
        state["queries"].append({"source_id": 999, "query": "poison", "quotes": ["literal"]})
        state["attempted_sources"] = [0, True, -1, 999]
        clone = TargetBlindQueryMemory(lambda prompt: self.fail("restore cannot call model"))
        clone.set_state(json.dumps(state))
        self.assertEqual(clone.queries, memory.queries)
        self.assertEqual(clone.attempted_sources, {0})

    def test_aliases_change_retrieval_but_never_enter_solver_prompt(self):
        memory = TargetBlindQueryMemory(lambda prompt: '{"final_answer":"ok"}')
        memory.learn_from_batch([row(f"raw facts {position}", f"target {position}") for position in range(7)])
        memory._merge_queries([{"source_id": 6, "query": "SPECIAL_ALIAS_UNIQUE", "quotes": ["raw"]}], {6})
        memory.predict("SPECIAL_ALIAS_UNIQUE")
        prompt = memory.get_last_prompt_info()["prompt_text"]
        selected = memory._context("SPECIAL_ALIAS_UNIQUE")[1]
        self.assertEqual(selected[:2], [0, 1])
        self.assertIn(6, selected)
        self.assertEqual(prompt.count("SPECIAL_ALIAS_UNIQUE"), 1)
        self.assertNotIn('"quotes"', prompt)

    def test_duplicate_aliases_cannot_double_vote_for_a_source(self):
        memory = TargetBlindQueryMemory(lambda prompt: "{}")
        memory.learn_from_batch([row(f"facts {position}", str(position)) for position in range(7)])
        item = {"source_id": 6, "query": "same alias", "quotes": ["facts"]}
        memory._merge_queries([item], {6})
        scores = memory._get_index().scores("same alias")
        single = memory._rank("same alias", scores)
        memory._merge_queries([dict(item, query="same alias same"), dict(item, query="same alias same same")], {6})
        self.assertEqual(memory._rank("same alias", scores), single)

    def test_empty_and_malformed_learning_output_keep_exact_episodic_fallback(self):
        for response in ("not json", "[]", "null", '{"queries":{}}', '{"queries":[null,42]}'):
            with self.subTest(response=response):
                memory = TargetBlindQueryMemory(lambda prompt: response)
                base = CompositionalTargetMemory(lambda prompt: "{}")
                rows = training_rows()
                memory.learn_from_batch(rows)
                base.learn_from_batch(rows)
                self.assertEqual(memory.queries, [])
                self.assertEqual(memory._context("amber"), base._context("amber"))

    def test_doubling_schedule_and_duplicate_batches(self):
        calls = []
        memory = TargetBlindQueryMemory(lambda prompt: calls.append(prompt) or '{"queries":[]}')
        rows = training_rows(32)
        for result in rows:
            memory.learn_from_batch([result])
        self.assertEqual(len(calls), 3)
        self.assertEqual(memory.next_checkpoint, 64)
        memory.learn_from_batch(rows)
        self.assertEqual(len(calls), 3)

    def test_oversized_sources_do_not_block_eligible_inputs(self):
        calls = []
        memory = TargetBlindQueryMemory(lambda prompt: calls.append(prompt) or '{"queries":[]}')
        memory.learn_from_batch([row("x" * 21000 + str(position), str(position)) for position in range(16)] + [row("eligible small source", "small")])
        self.assertEqual(len(calls), 1)
        self.assertIn("eligible small source", calls[0])
        self.assertEqual(memory.attempted_sources, {16})


if __name__ == "__main__":
    unittest.main()
