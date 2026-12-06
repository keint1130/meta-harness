"""Stub-only contracts for component boundaries, graph paths, and learned lessons."""

import json
import unittest
from concurrent.futures import ThreadPoolExecutor

from text_classification.agents.component_boundary_memory import ComponentBoundaryMemory
from text_classification.agents.source_graph_memory import SourceGraphMemory
from text_classification.agents.grounded_lesson_memory import GroundedLessonMemory, LEARNING_BATCH
from text_classification.agents.answer_factor_memory import _parts
from text_classification.inner_loop import load_memory_system


SYSTEMS = (ComponentBoundaryMemory, SourceGraphMemory, GroundedLessonMemory)


def result(text, target):
    return {"input": f"Instructions\n{text}\nEnd", "raw_question": text,
            "ground_truth": target, "prediction": "untrusted prediction",
            "was_correct": False, "metadata": {}}


def teaching_stub(prompt):
    if "Verified records:\n" in prompt:
        records, _ = json.JSONDecoder().raw_decode(prompt.split("Verified records:\n", 1)[1])
        return json.dumps({"lessons": [{"source": row["source"], "quote": row["quote"],
                                       "condition": "Check the quoted circumstances before applying this answer."}
                                      for row in records]})
    return '```json\n{"final_answer":"ok"}\n```'


class IterationThreeTests(unittest.TestCase):
    def test_cold_start_and_discovery_select_the_candidate(self):
        for cls in SYSTEMS:
            with self.subTest(system=cls.__name__):
                memory = load_memory_system(cls.__module__.rsplit(".", 1)[-1], teaching_stub)
                self.assertIs(type(memory), cls)
                before = memory.get_state()
                answer, metadata = memory.predict("unseen")
                self.assertEqual(answer, "ok")
                self.assertEqual(metadata["llm_calls"], 1)
                self.assertEqual(metadata["memory_context_chars"], 0)
                self.assertEqual(memory.get_context_length(), 0)
                self.assertEqual(memory.get_state(), before)
                self.assertIsNotNone(memory.get_last_prompt_info()["prompt_hash"])

    def test_incremental_learning_dedup_reset_restore_and_concurrent_prediction(self):
        batch = [result("alpha. beta.", "red;blue"), result("alpha. gamma.", "red;green"),
                 result("delta. epsilon.", "blue"), result("zeta.", "round, smooth")]
        for cls in SYSTEMS:
            with self.subTest(system=cls.__name__):
                calls = []
                def stub(prompt):
                    calls.append(prompt)
                    return teaching_stub(prompt)
                memory = cls(stub)
                memory.learn_from_batch(batch[:2])
                memory._ensure_cards()
                memory.learn_from_batch(batch[2:])
                memory.learn_from_batch(batch)
                memory.learn_from_batch([])
                self.assertEqual(calls, [])
                self.assertEqual(len(memory.examples), 4)
                self.assertNotIn("untrusted prediction", memory._context("alpha beta")[0])
                before = memory.get_state()
                clone = cls(stub)
                clone.set_state(before)
                self.assertEqual(memory._context("alpha beta"), clone._context("alpha beta"))
                with ThreadPoolExecutor(max_workers=4) as executor:
                    predictions = list(executor.map(memory.predict, ["alpha beta", "gamma"] * 4))
                self.assertTrue(all(answer == "ok" and meta["llm_calls"] == 1
                                    for answer, meta in predictions))
                self.assertEqual(len(calls), 8)
                self.assertEqual(memory.get_state(), before)
                memory.set_state('{"examples":[]}')
                self.assertEqual(memory._context("alpha beta")[0], "")

    def test_boundary_pairs_have_verified_presence_and_absence(self):
        memory = ComponentBoundaryMemory(teaching_stub)
        memory.learn_from_batch([
            result("signal one matching situation.", "A;B"),
            result("signal two different situation.", "B;C"),
            result("unrelated third case.", "D"),
        ])
        context, labels, pairs = memory._context("signal situation")
        self.assertEqual(set(labels), {"A;B", "B;C", "D"})
        self.assertTrue(pairs)
        self.assertIn("WITHOUT component", context)
        for pair in pairs:
            self.assertIn(pair["component"], _parts(memory.examples[pair["positive"]]["target"], ";"))
            self.assertNotIn(pair["component"], _parts(memory.examples[pair["negative"]]["target"], ";"))
        # A component present in every source has no negative witness.
        memory = ComponentBoundaryMemory(teaching_stub)
        memory.learn_from_batch([result("first supporting situation.", "shared;A"),
                                 result("second supporting situation.", "shared;B")])
        pairs = memory._context("supporting")[2]
        self.assertIsNone(next(pair for pair in pairs if pair["component"] == "shared")["negative"])

    def test_graph_reaches_a_component_with_no_direct_query_overlap(self):
        memory = SourceGraphMemory(teaching_stub)
        memory.learn_from_batch([result("aaaaaa", "shared;anchor"),
                                 result("zzzzzz", "shared;hidden"), result("yyyyyy", "other")])
        cards, index = memory._ensure_cards()
        scores, seed, source = memory._walk("aaaaaa", index)
        self.assertEqual(seed[1], 0)
        self.assertGreater(source[1], 0)
        self.assertGreater(scores[next(i for i, c in enumerate(cards) if c["target"] == "hidden")], 0)
        self.assertAlmostEqual(sum(source), 1)
        paths = memory._context("aaaaaa")[2]
        hidden = next(path for path in paths if path["component"] == "hidden")
        self.assertEqual((hidden["origin"], hidden["shared"], hidden["witness"]), (0, "shared", 1))
        for path in paths:
            self.assertIn(path["shared"], memory._source_parts[path["origin"]])
            self.assertIn(path["shared"], memory._source_parts[path["witness"]])
            self.assertIn(path["component"], memory._source_parts[path["witness"]])

    def test_lesson_trigger_preserves_pending_sources_and_restores_without_calls(self):
        calls = []
        def stub(prompt):
            calls.append(prompt)
            return teaching_stub(prompt)
        batch = [result(f"Distinct verified circumstances for source {i}.", f"answer {i}")
                 for i in range(LEARNING_BATCH + 1)]
        memory = GroundedLessonMemory(stub)
        for row in batch[:LEARNING_BATCH - 1]:
            memory.learn_from_batch([row])
        self.assertEqual(calls, [])
        memory.learn_from_batch(batch[LEARNING_BATCH - 1:])
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(memory.lessons), LEARNING_BATCH)
        self.assertEqual(len(memory.examples) - memory._learn_cursor, 1)
        before = memory.get_state()
        memory.learn_from_batch(batch)
        self.assertEqual(memory.get_state(), before)
        clone = GroundedLessonMemory(stub)
        clone.set_state(before)
        self.assertEqual(clone.get_state(), before)
        self.assertEqual(len(calls), 1)
        self.assertEqual(memory._context("source 0"), clone._context("source 0"))
        self.assertIn("unverified generalization", memory._context("source 0")[0])
        memory.learn_from_batch([result(f"Another verified source {i} with enough text.", f"extra {i}")
                                 for i in range(LEARNING_BATCH - 1)])
        self.assertEqual(len(calls), 2)
        self.assertEqual(len(memory.lessons), 2 * LEARNING_BATCH)

    def test_lesson_schema_rejects_forged_provenance_and_answers(self):
        memory = GroundedLessonMemory(teaching_stub)
        memory.learn_from_batch([result("Verbatim supporting quotation for a correct answer.", "trusted")])
        quote = memory._supplied_quote(0)
        valid = {"source": 0, "quote": quote, "condition": "Check this condition."}
        bad = [dict(valid, source=True), dict(valid, source=1), dict(valid, quote="made up"),
               dict(valid, quote=""), dict(valid, condition="x" * 701),
               dict(valid, target="forged"), dict(valid, condition=[]), None]
        accepted = memory._validate_lessons({"lessons": bad + [valid, valid]}, {0: quote})
        self.assertEqual(accepted, [valid])
        for payload in (None, [], {"lessons": "bad"}):
            self.assertEqual(memory._validate_lessons(payload, {0: quote}), [])

    def test_teaching_failure_keeps_raw_evidence_and_consumes_batch_once(self):
        for failure in ("malformed", "exception", "empty"):
            with self.subTest(failure=failure):
                calls = []
                def stub(prompt):
                    calls.append(prompt)
                    if "Verified records:\n" in prompt:
                        if failure == "exception":
                            raise RuntimeError("provider failed")
                        return "invalid JSON" if failure == "malformed" else '{"lessons":[]}'
                    return teaching_stub(prompt)
                memory = GroundedLessonMemory(stub)
                batch = [result(f"Verified source {i} with enough original evidence.", f"label {i}")
                         for i in range(LEARNING_BATCH)]
                memory.learn_from_batch(batch)
                self.assertEqual(memory._learning_failures, 1)
                self.assertEqual(memory._learn_cursor, LEARNING_BATCH)
                self.assertEqual(len(memory.examples), LEARNING_BATCH)
                memory.learn_from_batch(batch)
                self.assertEqual(len(calls), 1)
                answer, metadata = memory.predict("source 0")
                self.assertEqual(answer, "ok")
                self.assertEqual(metadata["num_learned_lessons"], 0)
                self.assertGreater(metadata["num_evidence_cards"], 0)

    def test_oversized_labels_do_not_displace_all_short_answers(self):
        for cls in SYSTEMS:
            with self.subTest(system=cls.__name__):
                memory = cls(teaching_stub)
                memory.learn_from_batch([result("large source.", "x" * 31000),
                                         result("small source.", "short")])
                answer, metadata = memory.predict("small source")
                self.assertEqual(answer, "ok")
                self.assertLessEqual(metadata["memory_context_chars"], 30000)
                context = memory._context("small source")[0]
                self.assertIn('"short"', context)
                self.assertEqual(memory.get_context_length(), len(context))


if __name__ == "__main__":
    unittest.main()
