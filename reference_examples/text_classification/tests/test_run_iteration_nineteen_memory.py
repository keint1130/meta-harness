import importlib
import inspect
import json
import unittest
from concurrent.futures import ThreadPoolExecutor

from text_classification.agents.local_simplex_memory import (
    LocalSimplexMemory, _project_simplex, _reconstruction_weights,
)
from text_classification.agents.bundle_lattice_memory import BundleLatticeMemory, _cover_edges
from text_classification.agents.order_consensus_memory import OrderConsensusMemory
from text_classification.memory_system import MemorySystem


CLASSES = (LocalSimplexMemory, BundleLatticeMemory, OrderConsensusMemory)
EXAMPLES = [
    {'input': 'amber small engine facts', 'target': 'alpha'},
    {'input': 'cobalt large pump facts', 'target': 'beta'},
    {'input': 'amber cobalt shared equipment facts', 'target': 'alpha;beta'},
    {'input': 'amber cobalt violet combined equipment facts', 'target': 'alpha;beta;gamma'},
    {'input': 'violet isolated equipment facts', 'target': 'gamma'},
]


def restore(cls, llm=lambda _: '{"final_answer":"alpha"}', examples=EXAMPLES):
    memory = cls(llm)
    memory.set_state(json.dumps({'examples': examples}))
    return memory


class InterfaceTests(unittest.TestCase):
    def test_discovery_cold_start_and_tracked_calls(self):
        for cls in CLASSES:
            with self.subTest(cls=cls.__name__):
                calls = []
                memory = cls(lambda prompt: calls.append(prompt) or '```json\n{"final_answer":"alpha"}\n```')
                answer, metadata = memory.predict('new facts')
                self.assertEqual(answer, 'alpha')
                self.assertEqual(metadata['llm_calls'], 1)
                self.assertEqual(len(calls), 1)
                self.assertEqual(memory.get_last_prompt_info()['prompt_text'], calls[0])
                module = importlib.import_module(cls.__module__)
                discovered = [obj for _, obj in inspect.getmembers(module, inspect.isclass)
                              if issubclass(obj, MemorySystem) and obj is not MemorySystem]
                self.assertEqual(discovered, [cls])

    def test_verified_learning_dedup_checkpoint_and_invalidation(self):
        batch = [{'input': e['input'], 'ground_truth': e['target'], 'prediction': 'mistake',
                  'was_correct': False} for e in EXAMPLES]
        for cls in CLASSES:
            memory = cls(lambda _: '{"final_answer":"alpha"}')
            memory.learn_from_batch(batch[:2])
            memory._context('amber engine')
            memory.learn_from_batch(batch)
            memory.learn_from_batch(batch)
            self.assertEqual(len(memory.examples), len(EXAMPLES))
            self.assertNotIn('mistake', {e['target'] for e in memory.examples})
            original = memory._context('amber cobalt equipment')
            clone = cls(lambda _: '{"final_answer":"alpha"}')
            clone.set_state(memory.get_state())
            self.assertEqual(clone._context('amber cobalt equipment'), original)
            memory.set_state('{"examples":[]}')
            answer, metadata = memory.predict('empty reset')
            self.assertEqual(metadata['memory_context_chars'], 0)
            self.assertEqual(metadata.get('local_source_weights', []), [])
            self.assertEqual(metadata.get('subset_cover_links', []), [])

    def test_parallel_prediction_preserves_memory(self):
        for cls in CLASSES:
            memory = restore(cls)
            before = memory.get_state()
            with ThreadPoolExecutor(max_workers=4) as pool:
                answers = list(pool.map(memory.predict, ['amber', 'cobalt', 'violet', 'equipment'] * 2))
            self.assertTrue(all(answer == 'alpha' for answer, _ in answers))
            self.assertEqual(before, memory.get_state())


class ReconstructionTests(unittest.TestCase):
    def test_simplex_constraints_and_joint_redundancy(self):
        projected = _project_simplex([-2.0, 0.5, 2.0])
        self.assertAlmostEqual(sum(projected), 1.0)
        self.assertTrue(all(v >= 0 for v in projected))
        # Two identical sources jointly compete with one independent direction.
        weights = _reconstruction_weights([[1, 1, 0], [1, 1, 0], [0, 0, 1]], [.7, .7, .7])
        for got, expected in zip(weights, [.25, .25, .5]):
            self.assertAlmostEqual(got, expected, places=5)
        self.assertEqual(_reconstruction_weights([], []), [])

    def test_unique_raw_source_votes_and_no_match_fallback(self):
        examples = [
            {'input': 'wrapper amber engine', 'raw_question': 'amber engine', 'target': 'alpha'},
            {'input': 'wrapper amber engine', 'raw_question': 'amber engine', 'target': 'beta'},
            {'input': 'wrapper cobalt pump', 'raw_question': 'cobalt pump', 'target': 'gamma'},
        ]
        memory = restore(LocalSimplexMemory, examples=examples)
        memory._context('amber engine')
        weights = memory._prompt_local.local_weights
        self.assertEqual(len(weights), 1)
        self.assertAlmostEqual(sum(w for _, w in weights), 1.0)
        context, _, selected = memory._context('zzzzzzzzzzzz')
        self.assertEqual(memory._prompt_local.local_weights, [])
        self.assertEqual(len(selected), 3)


class LatticeTests(unittest.TestCase):
    def test_cover_reduction_and_all_parent_alternatives(self):
        bundles = {'a': ['a'], 'b': ['b'], 'ab': ['a', 'b'], 'abc': ['a', 'b', 'c']}
        edges = _cover_edges(bundles)
        self.assertEqual(edges['abc'], ['ab'])
        self.assertEqual(set(edges['ab']), {'a', 'b'})
        self.assertEqual(edges['a'], [])
        self.assertEqual(edges['b'], [])

    def test_packed_links_reference_admitted_complete_nodes(self):
        memory = restore(BundleLatticeMemory)
        context, labels, _ = memory._context('equipment')
        for parent, child in memory._prompt_local.subset_links:
            self.assertIn(parent, labels)
            self.assertIn(child, labels)
            self.assertTrue(set(memory._bundles[child]) < set(memory._bundles[parent]))
        self.assertLessEqual(len(context), 30000)
        self.assertIn('added components', context)


class ConsensusTests(unittest.TestCase):
    def scripted(self, responses):
        values = iter(responses)
        prompts = []
        def llm(prompt):
            prompts.append(prompt)
            response = next(values)
            if isinstance(response, Exception):
                raise response
            return json.dumps({'final_answer': response})
        return restore(OrderConsensusMemory, llm), prompts

    def test_same_evidence_different_order_and_exact_gate(self):
        memory, prompts = self.scripted(['alpha', 'alpha'])
        answer, meta = memory.predict('equipment')
        self.assertEqual(answer, 'alpha')
        self.assertEqual(meta['llm_calls'], 2)
        self.assertEqual(meta['consensus_status'], 'exact_agreement')
        self.assertEqual(len(prompts[0]), len(prompts[1]))
        self.assertNotEqual(prompts[0], prompts[1])
        self.assertNotIn('Untrusted proposed answers', prompts[1])
        divider = '\n\nReusable components and the complete answers witnessing them:\n'
        first = prompts[0].split(divider, 1)[1].split('\n\nProblem:', 1)[0]
        second = prompts[1].split(divider, 1)[1].split('\n\nProblem:', 1)[0]
        self.assertEqual(first.split('\n\n')[::-1], second.split('\n\n'))

    def test_disagreement_and_empty_outputs_use_arbitration(self):
        for drafts in [('alpha', 'beta'), ('', ''), ('alpha;beta', 'beta;alpha')]:
            memory, prompts = self.scripted([*drafts, 'gamma'])
            answer, meta = memory.predict('equipment')
            self.assertEqual(answer, 'gamma')
            self.assertEqual(meta['llm_calls'], 3)
            self.assertEqual(meta['consensus_status'], 'arbitrated')
            self.assertIn('Untrusted proposed answers', prompts[2])
            self.assertEqual(len(meta['memory_context_chars_per_call']), 3)

    def test_failed_optional_calls_and_empty_arbitration_fallback(self):
        cases = [(['alpha', RuntimeError('second')], 'alpha', 'second_call_failed', 2),
                 (['alpha', 'beta', RuntimeError('arb')], 'alpha', 'arbitration_failed', 3),
                 (['', 'beta', ''], 'beta', 'empty_arbitration_fallback', 3)]
        for responses, expected, status, calls in cases:
            memory, prompts = self.scripted(responses)
            answer, meta = memory.predict('equipment')
            self.assertEqual((answer, meta['consensus_status'], meta['llm_calls']), (expected, status, calls))
            self.assertEqual(len(prompts), calls)
            self.assertEqual(memory.get_last_prompt_info()['prompt_text'], prompts[-1])

    def test_malformed_drafts_force_arbitration(self):
        responses = iter(['{"reasoning":"missing answer"}', 'not JSON', '{"final_answer":"gamma"}'])
        memory = restore(OrderConsensusMemory, lambda _: next(responses))
        answer, metadata = memory.predict('equipment')
        self.assertEqual(answer, 'gamma')
        self.assertEqual(metadata['draft_answers'], ['', ''])
        self.assertEqual(metadata['llm_calls'], 3)


if __name__ == '__main__':
    unittest.main()
