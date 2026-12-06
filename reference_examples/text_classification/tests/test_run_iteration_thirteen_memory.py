"""Mechanism and lifecycle validation using scripted model responses only."""

import json
import unittest
from concurrent.futures import ThreadPoolExecutor

from text_classification.agents.fragment_assignment_memory import (
    FragmentAssignmentMemory, _exclusive_score, _fuse_assignment,
)
from text_classification.agents.empirical_recall_memory import (
    EmpiricalRecallMemory, _group_fold, _rank_audits, _recall_quantile,
)
from text_classification.agents.hypothesis_search_memory import (
    HypothesisSearchMemory, _hypothesis_text, _fuse_hypothesis,
)
from text_classification.inner_loop import load_memory_system


SYSTEMS = (FragmentAssignmentMemory, EmpiricalRecallMemory, HypothesisSearchMemory)


def records():
    return [
        {"input": "Instructions\n" + text + "\nEnd", "prediction": "unverified",
         "ground_truth": target, "was_correct": False,
         "metadata": {"raw_question": text}}
        for text, target in [
            ("amber observed evidence. cobalt independent event.", "alpha;beta"),
            ("amber observed evidence. cobalt independent event.", "gamma"),
            ("amber recurring evidence. different qualification.", "alpha;gamma"),
            ("cobalt isolated evidence.", "beta"),
            ("different facts. independent qualification.", "delta"),
        ]
    ]


class RunIterationThirteenTests(unittest.TestCase):
    def test_discovery_cold_start_and_extraction(self):
        for cls in SYSTEMS:
            calls = []
            obj = load_memory_system(cls.__module__.rsplit(".", 1)[-1],
                                     lambda p: calls.append(p) or '```json\n{"final_answer":"ok"}\n```')
            self.assertIs(type(obj), cls)
            before = obj.get_state()
            answer, meta = obj.predict("unknown")
            self.assertEqual(answer, "ok")
            self.assertEqual(meta["llm_calls"], 1)
            self.assertEqual(meta["memory_context_chars"], 0)
            self.assertEqual(len(calls), 1)
            self.assertEqual(obj.get_state(), before)

    def test_verified_learning_dedup_and_checkpoint_rebuild(self):
        for cls in SYSTEMS:
            calls = []
            obj = cls(lambda p: calls.append(p) or '{"final_answer":"ok"}')
            obj.learn_from_batch(records())
            self.assertFalse(calls)
            context = obj._context("amber cobalt")
            before = obj.get_state()
            obj.learn_from_batch(records())
            self.assertEqual(obj.get_state(), before)
            self.assertEqual(len(obj.examples), 5)
            self.assertTrue(all(ex["target"] != "unverified" for ex in obj.examples))
            restored = cls(lambda _: '{}')
            restored.set_state(before)
            self.assertEqual(restored._context("amber cobalt"), context)
            restored.predict("amber cobalt")
            self.assertEqual(restored.get_state(), before)
            restored.learn_from_batch([{"input": "new fact", "ground_truth": "epsilon"}])
            self.assertIn("epsilon", [c["target"] for c in restored._ensure_cards()[0]])

    def test_exclusive_matching_caps_rows_and_columns(self):
        self.assertEqual(_exclusive_score([[1.0], [1.0]]), .5)
        self.assertEqual(_exclusive_score([[1.0, .1], [.1, 1.0]]), 1.0)
        self.assertEqual(_exclusive_score([[], []]), 0)
        self.assertEqual(_exclusive_score([]), 0)
        primary = [2, 0, 1]
        self.assertEqual(_fuse_assignment(primary, [0, 0, 0]), primary)
        self.assertCountEqual(_fuse_assignment(primary, [.1, 1, .2]), primary)

    def test_identical_stored_fragments_do_not_create_capacity(self):
        obj = FragmentAssignmentMemory(lambda _: '{}')
        obj.learn_from_batch([
            {"input": "amber.", "ground_truth": "alpha;beta"},
            {"input": "amber.", "ground_truth": "alpha;gamma"},
        ])
        cards, _ = obj._ensure_cards()
        i = next(i for i, card in enumerate(cards) if card["target"] == "alpha")
        self.assertEqual(len(obj._component_fragments[i]), 1)
        self.assertAlmostEqual(obj._assignment_scores("amber.amber.")[i], .5)

    def test_group_exclusion_and_unknown_components(self):
        examples = [
            {"input": "wrapper one", "raw_question": "shared", "target": "alpha"},
            {"input": "wrapper two", "raw_question": "shared", "target": "omega"},
            {"input": "different", "target": "zeta"},
        ]
        self.assertEqual(_group_fold(examples[0]), _group_fold(examples[1]))
        audits = _rank_audits(examples, None)
        self.assertEqual(len(audits), 3)
        self.assertTrue(all(a["known"] == 0 and a["unknown"] == 1 for a in audits))
        self.assertEqual(_recall_quantile([]), 1)
        self.assertEqual(_recall_quantile([.1, .2, .3]), .3)

    def test_recall_guide_has_closed_references_and_invalidates(self):
        obj = EmpiricalRecallMemory(lambda _: '{"final_answer":"ok"}')
        obj.learn_from_batch(records())
        _, meta = obj.predict("amber cobalt")
        self.assertEqual(meta["recall_audited_sources"], 5)
        self.assertTrue(set(meta["recall_band_card_indices"]) <= set(meta["card_indices"]))
        obj.learn_from_batch([{"input": "new fact", "ground_truth": "epsilon"}])
        self.assertIsNone(obj._audit_records)
        obj._context("new fact")
        self.assertEqual(len(obj._audit_records), 6)
        obj.set_state('{"examples": []}')
        self.assertEqual(obj.predict("empty")[1]["recall_audited_sources"], 0)

    def test_hypothesis_parser_and_fallback_order(self):
        for text in ['oops', '{}', '{"final_answer":null}', '{"final_answer":[]}',
                     '{"final_answer":5}', '{"final_answer":""}',
                     json.dumps({"final_answer": "x" * 2001})]:
            self.assertEqual(_hypothesis_text(text), "")
        self.assertEqual(_hypothesis_text('```json\n{"final_answer":"alpha"}\n```'), "alpha")
        self.assertEqual(_fuse_hypothesis([2, 1, 0], [0, 0, 0]), [2, 1, 0])
        self.assertCountEqual(_fuse_hypothesis([2, 1, 0], [1, 0, 0]), [0, 1, 2])

    def test_generated_hypothesis_is_query_only(self):
        calls = []
        def llm(prompt):
            calls.append(prompt)
            return json.dumps({"final_answer": "alpha HYPOTHESIS_ONLY_MARKER" if len(calls) == 1 else "final"})
        obj = HypothesisSearchMemory(llm)
        obj.learn_from_batch(records())
        answer, meta = obj.predict("amber current facts")
        self.assertEqual(answer, "final")
        self.assertEqual(meta["llm_calls"], 2)
        self.assertTrue(meta["hypothesis_used"])
        self.assertNotIn("Reusable components", calls[0])
        self.assertNotIn("HYPOTHESIS_ONLY_MARKER", calls[1])
        self.assertIn("amber current facts", calls[1])

    def test_optional_hypothesis_failure_runs_independent_solver(self):
        for proposal in [None, 'not json', '{"final_answer":"\u2603\u2603\u2603"}']:
            calls = []
            def llm(prompt):
                calls.append(prompt)
                if len(calls) == 1:
                    if proposal is None:
                        raise RuntimeError("auxiliary failure")
                    return proposal
                return '{"final_answer":"final"}'
            obj = HypothesisSearchMemory(llm)
            obj.learn_from_batch(records())
            expected = obj._context("amber")
            answer, meta = obj.predict("amber")
            self.assertEqual(answer, "final")
            self.assertEqual(meta["llm_calls"], 2)
            self.assertFalse(meta["hypothesis_used"])
            self.assertEqual(meta["card_indices"], expected[2])
            self.assertEqual(meta["hypothesis_error"], "RuntimeError" if proposal is None else "")

    def test_parallel_predictions_preserve_state_and_context_cap(self):
        for cls in SYSTEMS:
            obj = cls(lambda _: '{"final_answer":"alpha"}')
            obj.learn_from_batch(records())
            before = obj.get_state()
            with ThreadPoolExecutor(max_workers=3) as pool:
                results = list(pool.map(obj.predict, ["amber", "cobalt", "unseen"]))
            self.assertEqual(obj.get_state(), before)
            for answer, meta in results:
                self.assertEqual(answer, "alpha")
                self.assertLessEqual(meta["memory_context_chars"], 30000)


if __name__ == "__main__":
    unittest.main()
