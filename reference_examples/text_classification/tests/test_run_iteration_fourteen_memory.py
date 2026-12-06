"""Isolated mechanism and lifecycle checks; no real model calls or benchmarks."""

import json
import unittest
from concurrent.futures import ThreadPoolExecutor

from text_classification.agents.translation_bridge_memory import (
    TranslationBridgeMemory, _translation_order,
)
from text_classification.agents.intersection_witness_memory import (
    IntersectionWitnessMemory, _witness_pair,
)
from text_classification.agents.induced_rubric_memory import (
    InducedRubricMemory, _parse_rubric, _teaching_cover,
)
from text_classification.inner_loop import load_memory_system
from text_classification.memory_features import example_text


SYSTEMS = (TranslationBridgeMemory, IntersectionWitnessMemory, InducedRubricMemory)


def records():
    return [
        {"input": "Instructions\n" + text + "\nEnd", "prediction": "UNVERIFIED_ONLY",
         "ground_truth": target, "was_correct": False, "metadata": {"raw_question": text}}
        for text, target in [
            ("amber observed evidence. cobalt independent event.", "alpha;beta"),
            ("amber observed evidence. cobalt independent event.", "alpha;gamma"),
            ("amber recurring evidence. different qualification.", "alpha;delta"),
            ("cobalt isolated evidence.", "beta"),
            ("different facts. independent qualification.", "delta"),
        ]
    ]


def growth(start, end):
    return [{"input": f"observed event {i}", "ground_truth": f"target_{i}"}
            for i in range(start, end)]


class RunIterationFourteenTests(unittest.TestCase):
    def test_discovery_cold_start_and_standard_extraction(self):
        for cls in SYSTEMS:
            calls = []
            obj = load_memory_system(cls.__module__.rsplit(".", 1)[-1],
                                     lambda p: calls.append(p) or '```json\n{"final_answer":"ok"}\n```')
            self.assertIs(type(obj), cls)
            before = obj.get_state()
            answer, meta = obj.predict("new problem")
            self.assertEqual(answer, "ok")
            self.assertEqual(meta["llm_calls"], 1)
            self.assertEqual(meta["memory_context_chars"], 0)
            self.assertEqual(len(calls), 1)
            self.assertEqual(obj.get_state(), before)

    def test_verified_learning_dedup_restore_and_invalidation(self):
        for cls in SYSTEMS:
            obj = cls(lambda _: '{"final_answer":"ok"}')
            obj.learn_from_batch(records())
            context = obj._context("amber cobalt")
            before = obj.get_state()
            obj.learn_from_batch(records())
            self.assertEqual(obj.get_state(), before)
            self.assertEqual(len(obj.examples), 5)
            self.assertNotIn("UNVERIFIED_ONLY", context[0])
            restored = cls(lambda _: '{"final_answer":"ok"}')
            restored.set_state(before)
            self.assertEqual(restored._context("amber cobalt"), context)
            restored.learn_from_batch([{"input": "new fact", "ground_truth": "epsilon"}])
            self.assertIn("epsilon", [c["target"] for c in restored._ensure_cards()[0]])
            restored.set_state('{"examples":[]}')
            self.assertEqual(restored.predict("empty")[1]["memory_context_chars"], 0)

    def test_translation_crosses_disjoint_source_answer_wording(self):
        obj = TranslationBridgeMemory(lambda _: '{}')
        obj.learn_from_batch([{"input": "scarlet action", "ground_truth": "azure concept"}])
        obj._context("scarlet action")
        self.assertTrue(obj._translation)
        self.assertIn("c:az", obj._translation["c:sc"])
        self.assertEqual(obj._prompt_local.translation_matches, [0])
        self.assertEqual(_translation_order([2, 0, 1], [0, 0, 0]), [2, 0, 1])
        self.assertCountEqual(_translation_order([2, 0, 1], [.3, .2, .1]), [0, 1, 2])
        obj.set_state('{"examples":[]}')
        self.assertEqual(obj.predict("empty")[1]["translated_match_indices"], [])

    def test_pair_minimizes_shared_components_and_excludes_raw_duplicates(self):
        bundles = [{"a", "b"}, {"a", "b"}, {"a"}, {"a"}]
        pair = _witness_pair([0, 1, 2, 3], [1, .9, .2, .5], bundles,
                             ["same", "other", "same", "independent"])
        self.assertEqual(pair, (0, 3))
        self.assertEqual(_witness_pair([0, 2], [1, 0, .5], bundles,
                                       ["same", "other", "same"]), (0,))

    def test_positive_panel_preserves_provenance_and_shared_intersection(self):
        obj = IntersectionWitnessMemory(lambda _: '{"final_answer":"ok"}')
        obj.learn_from_batch(records())
        context, _, _ = obj._context("amber cobalt")
        self.assertTrue(obj._prompt_local.witness_pairs)
        for pair in obj._prompt_local.witness_pairs:
            a, b = pair["sources"]
            self.assertNotEqual(example_text(obj.examples[a]), example_text(obj.examples[b]))
            self.assertEqual(set(pair["shared"]), obj._source_parts[a] & obj._source_parts[b])
            self.assertIn(obj._cards[pair["card"]]["target"], pair["shared"])
        panel = context.split("\n", 1)[1].split("\n\nObserved COMPLETE", 1)[0]
        for block in panel.split("\n\n"):
            data = json.loads(block)
            for source in data["positive_sources"]:
                ex = obj.examples[source["source"]]
                self.assertIn(source["partial_verbatim_input"], example_text(ex))
                self.assertEqual(source["complete_correct_answer"], ex["target"])

    def test_rubric_schema_rejects_bad_or_unsupported_procedures(self):
        for data in [None, [], {}, {"procedure": "", "source_ids": [0, 1]},
                     {"procedure": "x" * 1601, "source_ids": [0, 1]},
                     {"procedure": "plan", "source_ids": [0, 0]},
                     {"procedure": "plan", "source_ids": [True, 0]},
                     {"procedure": "plan", "source_ids": [0, 9]}]:
            self.assertIsNone(_parse_rubric(json.dumps(data), [0, 1]))
        self.assertIsNone(_parse_rubric('malformed', [0, 1]))
        self.assertEqual(_parse_rubric('```json\n{"procedure":"plan","source_ids":[0,1]}\n```',
                                      [0, 1])["procedure"], "plan")

    def test_teaching_cover_uses_verified_labels_and_separate_exact_fragments(self):
        obj = InducedRubricMemory(lambda _: '{}')
        obj.learn_from_batch(records())
        text, ids = _teaching_cover(obj.examples)
        self.assertLessEqual(len(text), 12000)
        self.assertEqual(len(set(ids)), len(ids))
        self.assertNotIn("UNVERIFIED_ONLY", text)
        for row in text.split("\n\n"):
            data = json.loads(row)
            ex = obj.examples[data["source_id"]]
            self.assertEqual(data["complete_answer"], ex["target"])
            self.assertTrue(all(f in example_text(ex) for f in data["partial_input_fragments"]))

    def test_growth_trigger_checkpoint_and_single_inference_call(self):
        calls = []
        def llm(prompt):
            calls.append(prompt)
            if "Infer a concise reusable SOLVING PROCEDURE" in prompt:
                text = prompt.split("Verified examples:\n", 1)[1].split("\n\nReturn JSON", 1)[0]
                ids = [json.loads(s)["source_id"] for s in text.split("\n\n")][:2]
                return json.dumps({"procedure": "Separate independently required conditions.",
                                   "source_ids": ids})
            return '{"final_answer":"ok"}'
        obj = InducedRubricMemory(llm)
        obj.learn_from_batch(growth(0, 7))
        self.assertFalse(calls)
        obj.learn_from_batch(growth(7, 8))
        self.assertEqual(obj._learning_calls, 1)
        self.assertIsNotNone(obj.rubric)
        obj.learn_from_batch(growth(8, 15))
        self.assertEqual(obj._learning_calls, 1)
        restored = InducedRubricMemory(llm)
        restored.set_state(obj.get_state())
        self.assertEqual(restored._context("new"), obj._context("new"))
        restored.learn_from_batch(growth(15, 16))
        self.assertEqual(restored._learning_calls, 2)
        before = restored.get_state()
        answer, meta = restored.predict("current facts")
        self.assertEqual(answer, "ok")
        self.assertEqual(meta["llm_calls"], 1)
        self.assertTrue(meta["has_learned_rubric"])
        self.assertEqual(restored.get_state(), before)

    def test_teaching_failure_consumes_trigger_and_keeps_verified_memory(self):
        for response in [None, 'malformed', '{"procedure":"bad","source_ids":[900,901]}']:
            calls = []
            def llm(prompt):
                calls.append(prompt)
                if response is None:
                    raise RuntimeError("optional induction failed")
                return response
            obj = InducedRubricMemory(llm)
            obj.learn_from_batch(growth(0, 8))
            self.assertEqual(obj._learning_failures, 1)
            self.assertEqual(len(obj.examples), 8)
            obj.learn_from_batch(growth(0, 8))
            self.assertEqual(len(calls), 1)
            self.assertTrue(obj._context("observed event")[0])

    def test_parallel_predictions_are_read_only_and_respect_budget(self):
        for cls in SYSTEMS:
            obj = cls(lambda _: '{"final_answer":"ok"}')
            obj.learn_from_batch(records())
            before = obj.get_state()
            with ThreadPoolExecutor(max_workers=3) as pool:
                results = list(pool.map(obj.predict, ["amber", "cobalt", "unseen"]))
            self.assertEqual(obj.get_state(), before)
            for answer, meta in results:
                self.assertEqual(answer, "ok")
                self.assertLessEqual(meta["memory_context_chars"], 30000)


if __name__ == "__main__":
    unittest.main()
