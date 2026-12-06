import json
import math
import re
import unittest
from concurrent.futures import ThreadPoolExecutor

from text_classification.agents.boundary_pair_memory import BoundaryPairMemory
from text_classification.agents.label_evidence_cards import LabelEvidenceCards
from text_classification.agents.source_lesson_memory import SourceLessonMemory
from text_classification.memory_features import (
    SparseIndex,
    add_examples,
    feature_counts,
    pack_sections,
    query_text,
)


SYSTEMS = (BoundaryPairMemory, LabelEvidenceCards, SourceLessonMemory)


def batch(count=6, offset=0):
    return [
        {
            "input": f"Task instructions\n\nfeature{position} group{position % 3}\nEnd task",
            "raw_question": f"feature{position} group{position % 3}",
            "prediction": f"answer{position % 3}",
            "ground_truth": f"answer{position % 3}",
            "was_correct": True,
            "metadata": {},
        }
        for position in range(offset, offset + count)
    ]


class LessonStub:
    def __init__(self):
        self.prompts = []
        self.malformed = False

    def __call__(self, prompt):
        self.prompts.append(prompt)
        if "Verified sources:" not in prompt:
            return '{"final_answer": "ok"}'
        if self.malformed:
            return "not JSON"
        source, cue = re.findall(r"Source (\d+):\nInput: ([^\n]+)", prompt)[0]
        return json.dumps(
            {
                "lessons": [
                    {
                        "cue": cue,
                        "rule": f"Use the source-backed distinction for {cue}.",
                        "evidence": [int(source)],
                    }
                ]
            }
        )


class MemoryContractTests(unittest.TestCase):
    def test_cold_start_and_shared_answer_extraction(self):
        for system in SYSTEMS:
            with self.subTest(system=system.__name__):
                memory = system(lambda prompt: '```json\n{"final_answer": "ok"}\n```')
                before = memory.get_state()
                answer, metadata = memory.predict("unseen input")
                self.assertEqual(answer, "ok")
                self.assertEqual(metadata["num_examples"], 0)
                self.assertEqual(memory.get_context_length(), 0)
                self.assertEqual(memory.get_state(), before)

    def test_state_round_trip_and_replayed_training(self):
        for system in SYSTEMS:
            with self.subTest(system=system.__name__):
                memory = system(lambda prompt: '{"final_answer": "ok"}')
                memory.learn_from_batch(batch())
                memory.learn_from_batch(batch())
                memory.learn_from_batch([])
                self.assertEqual(len(memory.examples), 6)
                state = memory.get_state()
                clone = system(lambda prompt: '{"final_answer": "ok"}')
                clone.set_state(state)
                query = "Task instructions\n\nfeature2 group2\nEnd task"
                self.assertEqual(memory.predict(query), clone.predict(query))
                self.assertEqual(memory.get_state(), state)
                self.assertEqual(clone.get_state(), state)
                context, _ = memory._context(query_text(query, memory.examples))
                self.assertEqual(memory.get_context_length(), len(context))
                self.assertLessEqual(len(context), 30000)

    def test_concurrent_prediction_does_not_mutate_learned_state(self):
        for system in SYSTEMS:
            with self.subTest(system=system.__name__):
                memory = system(lambda prompt: '{"final_answer": "ok"}')
                memory.learn_from_batch(batch())
                before = memory.get_state()
                with ThreadPoolExecutor(max_workers=4) as executor:
                    answers = list(executor.map(memory.predict, ["feature1", "group2"] * 4))
                self.assertTrue(all(answer == "ok" for answer, _ in answers))
                self.assertEqual(memory.get_state(), before)

    def test_loader_discovers_the_candidate_class_not_a_base(self):
        from text_classification.inner_loop import load_memory_system

        for name, system in (
            ("boundary_pair_memory", BoundaryPairMemory),
            ("label_evidence_cards", LabelEvidenceCards),
            ("source_lesson_memory", SourceLessonMemory),
        ):
            with self.subTest(name=name):
                self.assertIsInstance(
                    load_memory_system(name, lambda prompt: '{"final_answer": "ok"}'), system
                )

    def test_oversized_references_do_not_hide_small_cases(self):
        state = json.dumps({"examples": [
            {"input": "feature0 " * 5000, "target": "large"},
            {"input": "feature0 small", "target": "small"},
        ]})
        for system in SYSTEMS:
            with self.subTest(system=system.__name__):
                memory = system(lambda prompt: '{"final_answer": "ok"}')
                memory.set_state(state)
                context, _ = memory._context("feature0 small")
                self.assertIn("Verified answer: small", context)
                self.assertLessEqual(len(context), 30000)


class FeatureTests(unittest.TestCase):
    def test_wrapper_removal_uses_observed_layout_only(self):
        examples = []
        add_examples(examples, batch())
        self.assertEqual(
            query_text("Task instructions\n\nnovel question\nEnd task", examples),
            "novel question",
        )
        self.assertEqual(query_text("different task", examples), "different task")

    def test_character_features_handle_unsegmented_text_and_symbols(self):
        self.assertIn("c:甲乙", feature_counts("甲乙丙"))
        self.assertIn("c:=o", feature_counts("C(=O)N"))
        self.assertIn("w:alpha", feature_counts("ＡＬＰＨＡ"))
        index = SparseIndex([{"input": "", "target": "x"}])
        self.assertEqual(index.scores("anything"), [0.0])

    def test_packing_skips_oversized_sections_and_counts_separators(self):
        self.assertEqual(pack_sections(["large" * 100, "small", "next"], 11), "small\n\nnext")
        self.assertEqual(pack_sections(["small", "next"], 10), "small")

    def test_metadata_raw_questions_and_error_feedback_are_preserved(self):
        examples = []
        result = batch(1)[0]
        result["metadata"]["raw_question"] = result.pop("raw_question")
        result["was_correct"] = False
        result["prediction"] = "wrong"
        add_examples(examples, [result])
        self.assertEqual(examples[0]["raw_question"], "feature0 group0")
        self.assertEqual(examples[0]["mistake"], "wrong")


class BoundaryTests(unittest.TestCase):
    def test_pairs_are_distinct_and_have_different_targets(self):
        memory = BoundaryPairMemory(lambda prompt: '{"final_answer": "ok"}')
        memory.learn_from_batch(batch())
        pairs = memory._select_pairs("feature0 group0")
        positions = [position for pair in pairs for position in pair if position is not None]
        self.assertEqual(len(positions), len(set(positions)))
        self.assertEqual(len(positions), 6)
        for anchor, rival in pairs:
            self.assertIsNotNone(rival)
            self.assertNotEqual(memory.examples[anchor]["target"], memory.examples[rival]["target"])

    def test_single_target_falls_back_to_individual_cases(self):
        memory = BoundaryPairMemory(lambda prompt: '{"final_answer": "ok"}')
        results = batch()
        for result in results:
            result["ground_truth"] = "same"
        memory.learn_from_batch(results)
        pairs = memory._select_pairs("feature0")
        self.assertEqual(len(pairs), 6)
        self.assertTrue(all(rival is None for _, rival in pairs))


class CardTests(unittest.TestCase):
    def test_cards_aggregate_targets_and_use_finite_discriminative_weights(self):
        memory = LabelEvidenceCards(lambda prompt: '{"final_answer": "ok"}')
        memory.learn_from_batch(batch())
        _, cards = memory._compile()
        self.assertEqual(len(cards), 3)
        self.assertTrue(all(len(card["positions"]) == 2 for card in cards.values()))
        self.assertTrue(all(math.isfinite(weight) for card in cards.values() for weight in card["weights"].values()))
        context, selected = memory._context("feature0 group0")
        self.assertEqual(selected[0], "answer0")
        self.assertEqual(context.count("Supporting input:"), 3)
        memory.learn_from_batch(batch(1, 6))
        self.assertIsNone(memory._compiled)
        self.assertEqual(len(memory._compile()[1]["answer0"]["positions"]), 3)

    def test_unique_structured_answers_remain_separate(self):
        memory = LabelEvidenceCards(lambda prompt: '{"final_answer": "ok"}')
        results = batch()
        for position, result in enumerate(results):
            result["ground_truth"] = f"structured({position}).output"
        memory.learn_from_batch(results)
        self.assertEqual(len(memory._compile()[1]), 6)


class LessonTests(unittest.TestCase):
    def test_checkpoints_merge_and_resume_without_relearning(self):
        llm = LessonStub()
        memory = SourceLessonMemory(llm)
        for result in batch(8):
            memory.learn_from_batch([result])
        self.assertEqual(len(llm.prompts), 1)
        self.assertEqual(len(memory.lessons), 1)
        old = json.loads(json.dumps(memory.lessons[0]))
        memory.learn_from_batch(batch(8))
        self.assertEqual(len(llm.prompts), 1)
        memory.learn_from_batch(batch(8, 8))
        self.assertEqual(len(llm.prompts), 2)
        self.assertIn(old, memory.lessons)
        self.assertEqual(memory.next_checkpoint, 32)
        clone = SourceLessonMemory(llm)
        clone.set_state(memory.get_state())
        self.assertEqual(clone.get_state(), memory.get_state())
        clone.learn_from_batch(batch(16, 16))
        self.assertEqual(len(llm.prompts), 3)
        self.assertEqual(clone.next_checkpoint, 64)
        self.assertEqual(clone.predict("feature0")[0], "ok")

    def test_malformed_updates_preserve_existing_lessons_and_pending_sources(self):
        llm = LessonStub()
        memory = SourceLessonMemory(llm)
        memory.learn_from_batch(batch(8))
        previous = json.loads(json.dumps(memory.lessons))
        llm.malformed = True
        memory.learn_from_batch(batch(8, 8))
        self.assertEqual(memory.lessons, previous)
        self.assertEqual(memory.consolidated_at, 8)
        self.assertTrue(all(source >= 8 for source in memory._select_sources()))

    def test_rejects_invented_evidence_cues_and_wrong_types(self):
        memory = SourceLessonMemory(LessonStub())
        memory.learn_from_batch(batch())
        valid = {"cue": "feature0", "rule": "Supported conditional lesson.", "evidence": [0]}
        proposals = [
            {**valid, "evidence": [99]},
            {**valid, "evidence": [-1]},
            {**valid, "evidence": [True]},
            {**valid, "evidence": ["0"]},
            {**valid, "cue": "not present anywhere"},
            {**valid, "rule": ""},
            {**valid, "evidence": []},
            None,
            valid,
        ]
        self.assertEqual(memory._merge_lessons(json.dumps({"lessons": proposals}), {0}), 1)
        self.assertEqual(memory.lessons, [valid])
        memory._merge_lessons(json.dumps({"lessons": [valid]}), {0})
        self.assertEqual(memory.lessons, [valid])
        for response in ("{}", "[]", "null", '{"lessons": null}'):
            self.assertEqual(memory._merge_lessons(response, {0}), 0)

    def test_oversized_lesson_does_not_hide_usable_episodic_evidence(self):
        memory = SourceLessonMemory(LessonStub())
        memory.set_state(json.dumps({
            "examples": [
                {"input": "feature0 " * 5000, "target": "large"},
                {"input": "feature0 small", "target": "small"},
            ],
            "lessons": [{"cue": "feature0", "rule": "Compare both sources.", "evidence": [0, 1]}],
        }))
        context, selected = memory._context("feature0 small")
        self.assertIn("Verified answer: small", context)
        self.assertLessEqual(len(context), 30000)
        self.assertEqual(selected, [])


if __name__ == "__main__":
    unittest.main()
