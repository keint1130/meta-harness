"""Mechanism and lifecycle checks; solver responses are scripted."""

import json
import re
import unittest
from concurrent.futures import ThreadPoolExecutor

from text_classification.agents.admission_gate_memory import AdmissionGateMemory, _admit_sources
from text_classification.agents.hierarchical_panel_memory import HierarchicalPanelMemory, _panel_tree
from text_classification.agents.semantic_rewrite_memory import SemanticRewriteMemory, _rewrite_text, _fuse_queries
from text_classification.inner_loop import load_memory_system


SYSTEMS = (HierarchicalPanelMemory, AdmissionGateMemory, SemanticRewriteMemory)


def records():
    return [
        {"input": "Instructions\n" + text + "\nEnd", "prediction": "unverified",
         "ground_truth": target, "was_correct": False, "metadata": {"raw_question": text}}
        for text, target in [
            ("amber amber observed evidence.", "alpha;beta"),
            ("amber amber observed evidence with more words.", "alpha;beta"),
            ("cobalt isolated case.", "gamma"),
            ("cobalt isolated case.", "alpha;gamma"),
            ("different important facts.", "delta"),
            ("more independent facts.", "epsilon"),
        ]
    ]


def flatten(tree):
    if not tree or isinstance(tree[0], int):
        return list(tree)
    return flatten(tree[0]) + flatten(tree[1])


class RunIterationTwelveTests(unittest.TestCase):
    def test_discovery_cold_start_and_answer_extraction(self):
        for cls in SYSTEMS:
            prompts = []
            obj = load_memory_system(cls.__module__.rsplit(".", 1)[-1],
                                     lambda p: prompts.append(p) or '```json\n{"final_answer":"ok"}\n```')
            self.assertIs(type(obj), cls)
            before = obj.get_state()
            answer, meta = obj.predict("unseen")
            self.assertEqual(answer, "ok")
            self.assertEqual(meta["memory_context_chars"], 0)
            self.assertEqual(meta["llm_calls"], 1)
            self.assertEqual(len(prompts), 1)
            self.assertEqual(obj.get_state(), before)

    def test_learning_dedup_incremental_restore_and_no_model_calls(self):
        for cls in SYSTEMS:
            calls = []
            obj = cls(lambda p: calls.append(p) or '{"final_answer":"ok"}')
            for row in records():
                obj.learn_from_batch([row])
                obj._context("amber cobalt")
            self.assertEqual(calls, [])
            state = obj.get_state()
            obj.learn_from_batch(records())
            self.assertEqual(obj.get_state(), state)
            restored = cls(lambda _: '{}')
            restored.set_state(state)
            self.assertEqual(restored._context("amber cobalt"), obj._context("amber cobalt"))
            self.assertNotIn("unverified", {e["target"] for e in obj.examples})
            obj.set_state('{"examples":[]}')
            self.assertEqual(obj._context("amber"), ("", [], []))

    def test_panel_tree_separates_modes_preserves_members_and_handles_zero_vectors(self):
        vectors = [{"a": 1}, {"a": .9}, {"b": 1}, {"b": .9}]
        tree = _panel_tree([0, 1, 2, 3], vectors)
        self.assertEqual(sorted(flatten(tree)), [0, 1, 2, 3])
        self.assertEqual({frozenset(x) for x in tree}, {frozenset([0, 1]), frozenset([2, 3])})
        tree = _panel_tree(list(range(12)), [{}] * 12)
        self.assertEqual(sorted(flatten(tree)), list(range(12)))

    def test_panel_references_are_closed_and_evidence_remains_verbatim(self):
        obj = HierarchicalPanelMemory(lambda _: '{"final_answer":"ok"}')
        obj.learn_from_batch(records())
        context, _, selected = obj._context("amber cobalt")
        references = set(flatten(obj._prompt_local.panel_tree))
        self.assertTrue(references)
        self.assertLessEqual(references, set(selected))
        for i in references:
            self.assertIn(f"C{i} Answer component:", context)
        for i in selected:
            self.assertIn(obj._cards[i]["input"], context)
        # Oversized targets exercise packing without leaving dangling identifiers.
        obj.learn_from_batch([{"input": "another", "ground_truth": "z" * 28000}])
        context, _, selected = obj._context("another")
        self.assertLessEqual(len(context), 30000)
        self.assertLessEqual(set(flatten(obj._prompt_local.panel_tree)), set(selected))

    def test_admission_gate_rejects_redundancy_but_preserves_conflicting_sources(self):
        obj = AdmissionGateMemory(lambda _: self.fail("learning called model"))
        obj.learn_from_batch(records())
        self.assertEqual(obj._admitted, [0, 2, 3, 4, 5])
        self.assertEqual(len(obj._archive), 6)
        self.assertEqual(len(obj.examples), 5)
        self.assertEqual({e["target"] for e in obj.examples}, {e["target"] for e in obj._archive})
        self.assertEqual(obj._admitted, _admit_sources(obj._archive))
        clone = AdmissionGateMemory(lambda _: '{}')
        clone.set_state(json.dumps({"examples": obj._archive}))
        self.assertEqual(clone._admitted, obj._admitted)
        self.assertEqual(clone._context("cobalt"), obj._context("cobalt"))

    def test_rewrite_parser_rejects_wrong_types_and_preserves_full_rank_tail(self):
        self.assertEqual(_rewrite_text('```json\n{"retrieval_query":" relational search "}\n```'), "relational search")
        for raw in ['{}', 'oops', 'null', '{"retrieval_query":null}',
                    '{"retrieval_query":[]}', '{"retrieval_query":42}',
                    json.dumps({"retrieval_query": "x" * 2001})]:
            self.assertEqual(_rewrite_text(raw), "")
        self.assertEqual(_fuse_queries([0, 1, 2], [2, 1, 0]), [0, 2, 1])

    def test_rewrite_uses_two_calls_and_generated_text_is_never_solver_evidence(self):
        prompts = []

        def llm(prompt):
            prompts.append(prompt)
            if prompt.startswith("Prepare a search"):
                return '{"retrieval_query":"cobalt invented_auxiliary_marker"}'
            return '{"final_answer":"actual answer"}'

        obj = SemanticRewriteMemory(llm)
        obj.learn_from_batch(records())
        before = obj.get_state()
        answer, meta = obj.predict("amber original current facts")
        self.assertEqual(answer, "actual answer")
        self.assertEqual(len(prompts), 2)
        self.assertEqual(meta["llm_calls"], 2)
        self.assertTrue(meta["rewrite_used"])
        self.assertNotIn("invented_auxiliary_marker", prompts[-1])
        self.assertIn("amber original current facts", prompts[-1])
        self.assertEqual(obj.get_state(), before)

    def test_rewrite_malformed_unmatched_and_exception_fall_back(self):
        for auxiliary in ['bad json', '{"retrieval_query":"!!!"}', RuntimeError("unavailable")]:
            def llm(prompt):
                if prompt.startswith("Prepare a search"):
                    if isinstance(auxiliary, Exception):
                        raise auxiliary
                    return auxiliary
                return '{"final_answer":"ok"}'

            obj = SemanticRewriteMemory(llm)
            obj.learn_from_batch(records())
            answer, meta = obj.predict("amber")
            self.assertEqual(answer, "ok")
            self.assertFalse(meta["rewrite_used"])
            self.assertEqual(meta["llm_calls"], 2)
            self.assertEqual(obj._context("amber", "!!!"), obj._context("amber"))

    def test_concurrent_predictions_are_read_only_and_metadata_is_thread_local(self):
        for cls in SYSTEMS:
            def llm(prompt):
                return ('{"retrieval_query":"cobalt"}' if prompt.startswith("Prepare a search")
                        else '{"final_answer":"ok"}')

            obj = cls(llm)
            obj.learn_from_batch(records())
            before = obj.get_state()

            def run(query):
                answer, meta = obj.predict(query)
                self.assertEqual(obj.get_context_length(), meta["memory_context_chars"])
                self.assertIn(query, obj.get_last_prompt_info()["prompt_text"])
                self.assertLessEqual(meta["memory_context_chars"], 30000)
                return answer

            with ThreadPoolExecutor(max_workers=4) as pool:
                self.assertEqual(list(pool.map(run, ["amber", "cobalt", "!!!", "different"])), ["ok"] * 4)
            self.assertEqual(obj.get_state(), before)


if __name__ == "__main__":
    unittest.main()
