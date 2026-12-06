import json
import re
import unittest
from concurrent.futures import ThreadPoolExecutor

from text_classification.agents.compositional_target_memory import CompositionalTargetMemory
from text_classification.agents.competence_pool_memory import CompetencePoolMemory
from text_classification.agents.crossfit_rule_memory import CrossfitRuleMemory
from text_classification.agents.evidence_window_memory import EvidenceWindowMemory
from text_classification.memory_features import dot, example_text, query_text


SYSTEMS = (CompetencePoolMemory, EvidenceWindowMemory, CrossfitRuleMemory)


def result(question, target, prediction=None):
    return {
        "input": f"Task wrapper\n{question}\nEnd wrapper",
        "metadata": {"raw_question": question},
        "ground_truth": target,
        "prediction": target if prediction is None else prediction,
        "was_correct": prediction is None or prediction == target,
    }


def rule_rows(count=16):
    return [
        result(
            f"{'amber round' if position % 6 < 4 else 'violet square'} "
            f"{'discovery' if position % 2 == 0 else 'audit_secret'}_{position}",
            "alpha" if position % 6 < 4 else "beta",
        )
        for position in range(count)
    ]


def proposal(**updates):
    rule = {"component": "alpha", "all": ["amber"], "none": [], "evidence": [0, 2]}
    rule.update(updates)
    return rule


def memory_with_rule():
    memory = CrossfitRuleMemory(lambda prompt: '{"rules":[]}')
    memory.learn_from_batch(rule_rows())
    checked = memory._validate_rule(proposal())
    assert checked is not None
    memory.rules = [checked]
    return memory


class IterationFourContractTests(unittest.TestCase):
    def test_cold_start_one_call_and_common_extraction(self):
        for system in SYSTEMS:
            with self.subTest(system=system.__name__):
                prompts = []

                def llm(prompt):
                    prompts.append(prompt)
                    return '```json\n{"final_answer":"ok"}\n```'

                memory = system(llm)
                state = memory.get_state()
                answer, metadata = memory.predict("unseen input")
                self.assertEqual(answer, "ok")
                self.assertEqual(len(prompts), 1)
                self.assertEqual(metadata["num_examples"], 0)
                self.assertEqual(metadata["memory_context_chars"], 0)
                self.assertEqual(memory.get_state(), state)
                self.assertEqual(memory.get_last_prompt_info()["prompt_text"], prompts[0])

    def test_deduplication_verified_targets_and_learning_below_checkpoint(self):
        for system in SYSTEMS:
            with self.subTest(system=system.__name__):
                def unexpected(prompt):
                    self.fail("No model call expected below the learning checkpoint")

                memory = system(unexpected)
                batch = [result("red round", "alpha", "wrong"), result("blue square", "beta")]
                memory.learn_from_batch(batch)
                state = memory.get_state()
                memory.learn_from_batch(batch)
                self.assertEqual(memory.get_state(), state)
                self.assertEqual(len(memory.examples), 2)
                self.assertEqual(memory.examples[0]["mistake"], "wrong")
                self.assertEqual(memory.examples[0]["target"], "alpha")

    def test_round_trip_wrapper_removal_and_context_tracking(self):
        for system in SYSTEMS:
            with self.subTest(system=system.__name__):
                memory = system(lambda prompt: '{"final_answer":"ok"}')
                memory.learn_from_batch(rule_rows())
                state = memory.get_state()
                clone = system(lambda prompt: '{"final_answer":"ok"}')
                clone.set_state(state)
                self.assertEqual(memory.predict(rule_rows()[0]["input"]), clone.predict(rule_rows()[0]["input"]))
                self.assertEqual(memory.get_state(), state)
                self.assertEqual(clone.get_state(), state)
                context, _ = memory._context(query_text(rule_rows()[0]["input"], memory.examples))
                self.assertNotIn("Task wrapper", context)
                self.assertEqual(memory.get_context_length(), len(context))

    def test_concurrent_predictions_do_not_learn(self):
        for system in SYSTEMS:
            with self.subTest(system=system.__name__):
                memory = system(lambda prompt: '{"final_answer":"ok"}')
                memory.learn_from_batch(rule_rows())
                before = memory.get_state()
                with ThreadPoolExecutor(max_workers=4) as executor:
                    outputs = list(executor.map(memory.predict, [row["input"] for row in rule_rows()[:8]]))
                self.assertTrue(all(answer == "ok" for answer, _ in outputs))
                self.assertEqual(memory.get_state(), before)

    def test_budget_skips_oversize_answers_without_truncation(self):
        for system in SYSTEMS:
            with self.subTest(system=system.__name__):
                memory = system(lambda prompt: '{"final_answer":"ok"}')
                memory.learn_from_batch([
                    result("red round", "huge" * 10000),
                    result("red round fruit", "alpha"), result("blue square", "beta"),
                ])
                context, selected = memory._context("red round")
                self.assertLessEqual(len(context), 30000)
                self.assertNotIn(0, selected)
                self.assertIn(1, selected)
                self.assertIn("alpha", context)

    def test_loader_discovers_exactly_the_candidate_class(self):
        from text_classification.inner_loop import load_memory_system

        for name, system in zip(
            ("competence_pool_memory", "evidence_window_memory", "crossfit_rule_memory"), SYSTEMS,
        ):
            with self.subTest(name=name):
                self.assertIsInstance(load_memory_system(name, lambda prompt: "{}"), system)


class CompetencePoolTests(unittest.TestCase):
    def test_redundant_interiors_are_not_all_admitted(self):
        memory = CompetencePoolMemory(lambda prompt: "{}")
        memory.learn_from_batch(rule_rows())
        pool = memory._get_pool()
        self.assertLess(len(pool), len(memory.examples))
        self.assertEqual({memory.examples[position]["target"] for position in pool}, {"alpha", "beta"})
        vectors = memory._get_index().vectors
        for position, example in enumerate(memory.examples):
            if position not in pool:
                nearest = max(pool, key=lambda other: (dot(vectors[position], vectors[other]), -other))
                self.assertEqual(memory.examples[nearest]["target"], example["target"])

    def test_unique_answers_and_conflicting_inputs_remain_represented(self):
        memory = CompetencePoolMemory(lambda prompt: "{}")
        memory.learn_from_batch([result("same input", "alpha"), result("same input", "beta"), result("other input", "gamma")])
        self.assertEqual(memory._get_pool(), [0, 1, 2])

    def test_global_two_nearest_are_protected(self):
        memory = CompetencePoolMemory(lambda prompt: "{}")
        memory.learn_from_batch(rule_rows())
        query = "amber round discovery_12"
        scores = memory._get_index().scores(query)
        nearest = sorted(range(len(scores)), key=lambda position: (-scores[position], position))[:2]
        _, selected = memory._context(query)
        self.assertEqual(selected[:2], nearest)
        self.assertEqual(len(set(selected)), len(selected))

    def test_new_feedback_invalidates_admission_and_schema(self):
        memory = CompetencePoolMemory(lambda prompt: "{}")
        memory.learn_from_batch(rule_rows())
        memory._get_pool()
        memory._get_schema()
        memory.learn_from_batch([result("amber edge", "gamma")])
        self.assertIsNone(memory._pool)
        self.assertIsNone(memory._schema)
        self.assertIn(16, memory._get_pool())


class EvidenceWindowTests(unittest.TestCase):
    def test_exact_offsets_unicode_and_long_unbroken_input(self):
        text = "opening.\n" + "\u4e8b\u5b9f\u3002" * 100 + "x" * 1400
        spans = EvidenceWindowMemory._split_spans(text)
        self.assertTrue(spans)
        self.assertTrue(all(0 <= start < end <= len(text) and end - start <= 400 for start, end in spans))
        self.assertTrue(all(left[1] <= right[0] for left, right in zip(spans, spans[1:])))
        self.assertEqual(EvidenceWindowMemory._split_spans(""), [])

    def test_windows_are_exact_merged_and_include_neighboring_context(self):
        text = "filler sentence.\n" * 120 + "not a confirmed event.\nrare evidence trigger.\nqualification remains.\n" + "other material.\n" * 120
        memory = EvidenceWindowMemory(lambda prompt: "{}")
        memory.learn_from_batch([result(text, "alpha;beta")])
        scores = memory._get_passage_index().scores("rare evidence trigger")
        windows = memory._windows(0, scores)
        self.assertLess(sum(end - start for start, end in windows), len(text))
        self.assertTrue(any("not a confirmed event" in text[start:end] for start, end in windows))
        self.assertTrue(all(left[1] < right[0] for left, right in zip(windows, windows[1:])))
        rendered = memory._case(0, scores)
        for start, end in windows:
            self.assertIn(f"Source characters [{start}:{end}]: {text[start:end]}", rendered)
        self.assertIn("Verified answer: alpha;beta", rendered)

    def test_short_sources_and_zero_overlap_are_not_summarized(self):
        memory = EvidenceWindowMemory(lambda prompt: "{}")
        memory.learn_from_batch([result("short input", "alpha"), result("a" * 2000, "beta")])
        scores = memory._get_passage_index().scores("zzzz")
        self.assertEqual(memory._windows(0, scores), [(0, len("short input"))])
        self.assertEqual(memory._windows(1, scores), [(0, 2000)])

    def test_compression_preserves_case_selection(self):
        memory = EvidenceWindowMemory(lambda prompt: "{}")
        base = CompositionalTargetMemory(lambda prompt: "{}")
        rows = [result((f"source {position} filler.\n" * 100) + "rare evidence.\n", f"answer{position}") for position in range(8)]
        memory.learn_from_batch(rows)
        base.learn_from_batch(rows)
        context, selected = memory._context("source 3 rare evidence")
        original, original_selected = base._context("source 3 rare evidence")
        self.assertEqual(selected, original_selected)
        self.assertLess(len(context), len(original))

    def test_passage_cache_is_invalidated_and_restored(self):
        memory = EvidenceWindowMemory(lambda prompt: "{}")
        memory.learn_from_batch([result("first sentence.", "alpha")])
        memory._get_passage_index()
        memory.learn_from_batch([result("second sentence.", "beta")])
        self.assertIsNone(memory._passage_index)
        clone = EvidenceWindowMemory(lambda prompt: "{}")
        clone.set_state(memory.get_state())
        self.assertEqual(memory._context("second"), clone._context("second"))


class CrossfitRuleTests(unittest.TestCase):
    def test_valid_clause_has_disjoint_discovery_and_audit_sources(self):
        memory = memory_with_rule()
        rule = memory.rules[0]
        self.assertGreaterEqual(len(rule["discovery_sources"]), 2)
        self.assertTrue(rule["audit_sources"])
        self.assertTrue(all(position % 2 == 0 for position in rule["discovery_sources"]))
        self.assertTrue(all(position % 2 for position in rule["audit_sources"]))
        self.assertFalse(set(rule["discovery_sources"]) & set(rule["audit_sources"]))

    def test_audit_counterexample_rejects_discovery_consistent_rule(self):
        memory = CrossfitRuleMemory(lambda prompt: "{}")
        memory.learn_from_batch([
            result("amber first", "alpha"), result("amber audit contradiction", "beta"),
            result("amber second", "alpha"), result("violet other", "beta"),
        ])
        self.assertIsNone(memory._validate_rule(proposal()))

    def test_no_audit_support_or_no_negative_cases_rejects_rule(self):
        memory = CrossfitRuleMemory(lambda prompt: "{}")
        memory.learn_from_batch([
            result("amber first", "alpha"), result("violet audit", "beta"),
            result("amber second", "alpha"), result("violet another", "beta"),
        ])
        self.assertIsNone(memory._validate_rule(proposal()))
        memory.set_state(json.dumps({"examples": [
            {"input": f"amber {position}", "target": "alpha"} for position in range(4)
        ]}))
        self.assertIsNone(memory._validate_rule(proposal()))

    def test_malformed_unsupported_and_invented_proposals_are_rejected(self):
        memory = memory_with_rule()
        invalid = [None, [], proposal(component="invented"), proposal(all=[]), proposal(all=[" "]),
                   proposal(evidence=[0, 0]), proposal(evidence=[0, 1]), proposal(evidence=[False, 2]),
                   proposal(evidence=[0, 200]), proposal(evidence=[0, {}]), proposal(none=["unseen exclusion"])]
        for rule in invalid:
            with self.subTest(rule=rule):
                self.assertIsNone(memory._validate_rule(rule))
        self.assertIsNone(memory._validate_rule(proposal(), {0, 4}))

    def test_literal_guards_and_normalization_are_not_executable(self):
        memory = memory_with_rule()
        rule = memory._validate_rule(proposal(all=["AMBER"], none=["violet"]))
        self.assertIsNotNone(rule)
        self.assertTrue(memory._matches(rule, "amber round"))
        self.assertFalse(memory._matches(rule, "amber violet round"))
        self.assertIsNone(memory._validate_rule(proposal(all=[".*"])))

    def test_later_counterexample_revokes_rule_before_next_checkpoint(self):
        memory = memory_with_rule()
        memory.learn_from_batch([result("amber new contradiction", "beta")])
        self.assertEqual(memory.rules, [])
        self.assertEqual(memory.next_checkpoint, 32)

    def test_learning_prompt_never_contains_audit_inputs(self):
        prompts = []

        def llm(prompt):
            prompts.append(prompt)
            ids = [int(value) for value in re.findall(r"^Discovery source (\d+):", prompt, re.MULTILINE)]
            evidence = [position for position in ids if position % 6 < 4][:2]
            return json.dumps({"rules": [proposal(evidence=evidence)]})

        memory = CrossfitRuleMemory(llm)
        memory.learn_from_batch(rule_rows())
        self.assertEqual(len(prompts), 1)
        self.assertNotIn("audit_secret", prompts[0])
        ids = [int(value) for value in re.findall(r"^Discovery source (\d+):", prompts[0], re.MULTILINE)]
        self.assertTrue(ids)
        self.assertTrue(all(position % 2 == 0 for position in ids))
        self.assertEqual(len(memory.rules), 1)

    def test_doubling_checkpoints_and_duplicate_batches_do_not_repeat_calls(self):
        prompts = []

        def llm(prompt):
            prompts.append(prompt)
            return '{"rules":[]}'

        memory = CrossfitRuleMemory(llm)
        rows = rule_rows(32)
        for row in rows:
            memory.learn_from_batch([row])
        self.assertEqual(len(prompts), 2)
        self.assertEqual(memory.next_checkpoint, 64)
        memory.learn_from_batch(rows)
        self.assertEqual(len(prompts), 2)

    def test_empty_discovery_keeps_checkpoint_pending_until_reuse_emerges(self):
        calls = []

        def llm(prompt):
            calls.append(prompt)
            return '{"rules":[]}'

        memory = CrossfitRuleMemory(llm)
        memory.learn_from_batch([result(f"distinct source {position}", f"unique{position}") for position in range(16)])
        self.assertEqual(calls, [])
        self.assertEqual(memory.next_checkpoint, 16)
        clone = CrossfitRuleMemory(llm)
        clone.set_state(memory.get_state())
        self.assertEqual(clone.get_state(), memory.get_state())
        self.assertEqual(calls, [])
        memory.learn_from_batch([
            result("amber repeated one", "shared"), result("amber repeated audit", "shared"),
            result("amber repeated two", "shared"),
        ])
        self.assertEqual(len(calls), 1)
        self.assertEqual(memory.next_checkpoint, 32)

    def test_rules_are_grounded_in_supplied_cases_and_not_mandatory(self):
        memory = memory_with_rule()
        context, selected = memory._context("amber round")
        self.assertIn("Empirically checked, tentative clause", context)
        self.assertIn("independent audit matches", context)
        self.assertTrue(set(selected) & set(memory.rules[0]["discovery_sources"] + memory.rules[0]["audit_sources"]))
        self.assertLessEqual(len(context), 30000)

    def test_round_trip_retains_checked_rules_without_model_calls(self):
        memory = memory_with_rule()
        state = memory.get_state()

        def unexpected(prompt):
            self.fail("Restoring memory must not call the model")

        clone = CrossfitRuleMemory(unexpected)
        clone.set_state(state)
        self.assertEqual(clone.get_state(), state)
        self.assertEqual(clone._context("amber"), memory._context("amber"))

    def test_invalid_learning_responses_preserve_verified_episodes(self):
        for response in ("not json", "[]", '{"rules":{}}', '{"rules":[null,42]}'):
            with self.subTest(response=response):
                memory = CrossfitRuleMemory(lambda prompt: response)
                memory.learn_from_batch(rule_rows())
                self.assertEqual(len(memory.examples), 16)
                self.assertEqual(memory.rules, [])

    def test_prediction_uses_one_call_even_with_rules(self):
        memory = memory_with_rule()
        calls = []

        def llm(prompt):
            calls.append(prompt)
            return '{"final_answer":"alpha"}'

        memory._llm = llm
        self.assertEqual(memory.predict("amber round")[0], "alpha")
        self.assertEqual(len(calls), 1)


if __name__ == "__main__":
    unittest.main()
