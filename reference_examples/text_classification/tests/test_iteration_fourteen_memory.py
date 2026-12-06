import importlib
import inspect
import json
import math
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from text_classification.agents.component_ballot_memory import ComponentBallotMemory
from text_classification.agents.determinant_memory import DeterminantMemory
from text_classification.agents.output_contract_memory import OutputContractMemory
from text_classification.agents.worked_trace_memory import WorkedTraceMemory
from text_classification.memory_system import MemorySystem


SYSTEMS = (DeterminantMemory, WorkedTraceMemory, ComponentBallotMemory)


def examples(n=24):
    return [dict(input=f'Independent source {i:03}: evidence signal {i % 4}.',
                 target='alpha' if i % 2 else 'beta') for i in range(n)]


def stub(_):
    return '{"final_answer":"alpha"}'


def step_for(memory, i=0):
    return dict(source_quote=memory.examples[i]['input'][:24],
                target_quote=memory.examples[i]['target'],
                explanation='The case facts support this verified answer.')


class InterfaceTests(unittest.TestCase):
    def test_cold_start_and_single_discoverable_class(self):
        for cls in SYSTEMS:
            calls = []
            memory = cls(lambda p: calls.append(p) or stub(p))
            answer, meta = memory.predict('new problem')
            self.assertEqual(answer, 'alpha')
            self.assertEqual(meta['retrieved_examples'], [])
            self.assertEqual(len(calls), 1)
            self.assertEqual(memory.get_last_prompt_info()['prompt_text'], calls[0])
            discovered = [obj for _, obj in inspect.getmembers(
                importlib.import_module(cls.__module__), inspect.isclass)
                if issubclass(obj, MemorySystem) and obj is not MemorySystem]
            self.assertEqual(discovered, [cls])

    def test_restore_cache_invalidation_and_read_only_predictions(self):
        for cls in SYSTEMS:
            memory = cls(stub)
            memory.set_state(json.dumps({'examples': examples()}))
            context = memory._context('evidence signal 1')
            state = memory.get_state()
            with ThreadPoolExecutor(max_workers=3) as pool:
                list(pool.map(memory.predict, ['evidence signal 1'] * 3))
            self.assertEqual(memory.get_state(), state)
            clone = cls(stub)
            clone.set_state(state)
            self.assertEqual(clone._context('evidence signal 1'), context)
            clone.set_state('{"examples":[]}')
            self.assertEqual(clone._context('unseen'), ('', []))

    def test_learn_verified_answers_and_retain_base_contract_repair(self):
        for cls in SYSTEMS:
            calls = []
            replies = iter(['{"final_answer":"two words"}', '{"final_answer":"alpha"}'])
            memory = cls(lambda p: calls.append(p) or next(replies))
            memory.learn_from_batch([dict(input='isolated example', prediction='wrong',
                                           ground_truth='alpha', was_correct=False)])
            self.assertEqual(memory.examples[0]['target'], 'alpha')
            with patch.object(memory, '_get_contract', return_value={
                    'kind': 'single_token', 'description': 'one token'}):
                answer, meta = memory.predict('new query')
            self.assertEqual(answer, 'alpha')
            self.assertTrue(meta['repair_accepted'])
            self.assertEqual(len(calls), 2)


class DeterminantTests(unittest.TestCase):
    def test_conditioning_penalizes_redundant_vectors(self):
        memory = DeterminantMemory(stub)
        memory.set_state(json.dumps({'examples': examples(7)}))
        root = math.sqrt(0.5)
        # First two anchors span x. A highly relevant duplicate must lose to z/y.
        vectors = [{'x': 1.0}, {'x': 1.0}, {'x': 1.0},
                   {'x': root, 'y': root}, {'x': root, 'z': root},
                   {'x': root, 'w': root}, {'x': root, 'v': root}]
        memory._metric_vectors = vectors
        with patch.object(memory, '_metric_vector', return_value={'x': 1.0}):
            rank = memory._rank('query', [1.0, 0.99, 0.98, 0.7, 0.6, 0.5, 0.4])
        self.assertEqual(rank[:2], [0, 1])
        self.assertEqual(set(rank[2:6]), {3, 4, 5, 6})
        self.assertEqual(rank[-1], 2)
        self.assertEqual(sorted(rank), list(range(7)))

    def test_zero_vector_and_degenerate_gram_fallbacks(self):
        memory = DeterminantMemory(stub)
        memory.set_state(json.dumps({'examples': examples(8)}))
        scores = [1 - i / 10 for i in range(8)]
        with patch.object(memory, '_metric_vector', return_value={}):
            self.assertEqual(memory._rank('absent', scores), list(range(8)))
        memory._metric_vectors = [{'x': 1.0} for _ in range(8)]
        with patch.object(memory, '_metric_vector', return_value={'x': 1.0}):
            self.assertEqual(memory._rank('same', scores), list(range(8)))


class WorkedTraceTests(unittest.TestCase):
    def setUp(self):
        self.memory = WorkedTraceMemory(stub)
        self.memory.set_state(json.dumps({'examples': examples(8)}))

    def test_all_steps_require_source_and_target_links(self):
        valid = step_for(self.memory)
        record = {'case_id': 0, 'steps': [valid]}
        self.assertIsNotNone(self.memory._validate_trace(record))
        for bad in [dict(valid, source_quote='invented source'),
                    dict(valid, target_quote='invented target'),
                    dict(valid, explanation=''), dict(valid, source_quote='x')]:
            self.assertIsNone(self.memory._validate_trace(
                {'case_id': 0, 'steps': [valid, bad]}))
        self.assertIsNone(self.memory._validate_trace({'case_id': True, 'steps': [valid]}))

    def test_learning_checkpoint_admission_and_restore(self):
        calls = []
        def learner(prompt):
            calls.append(prompt)
            return json.dumps({'worked_traces': [{'case_id': 0, 'steps': [step_for(self.memory)]}]})
        self.memory._llm = learner
        self.memory._consolidate_traces()
        self.assertIn(0, self.memory._traces)
        self.memory._consolidate_traces()
        self.assertEqual(len(calls), 1)
        clone = WorkedTraceMemory(stub)
        clone.set_state(self.memory.get_state())
        self.assertEqual(clone.get_state(), self.memory.get_state())
        self.assertEqual(clone._worked_context('base', [0]), self.memory._worked_context('base', [0]))

    def test_unsupplied_and_duplicate_case_ids_rejected(self):
        valid = {'case_id': 0, 'steps': [step_for(self.memory)]}
        self.memory._llm = lambda _: json.dumps({'worked_traces': [valid, valid]})
        self.memory._consolidate_traces()
        self.assertFalse(self.memory._traces)
        self.memory._trace_checkpoint = 0
        self.memory._llm = lambda _: json.dumps({'worked_traces': [valid]})
        with patch.object(self.memory, '_trace_sources', return_value=[1, 2]):
            self.memory._consolidate_traces()
        self.assertFalse(self.memory._traces)

    def test_failed_learning_preserves_verified_memory(self):
        self.memory._traces[0] = [step_for(self.memory)]
        before = self.memory.examples[:]
        self.memory._llm = lambda _: (_ for _ in ()).throw(RuntimeError('unavailable'))
        self.memory._consolidate_traces()
        self.assertEqual(self.memory.examples, before)
        self.assertIn(0, self.memory._traces)
        self.assertEqual(self.memory._trace_history[-1]['error_type'], 'RuntimeError')

    def test_trace_context_is_atomic_and_only_for_supplied_cases(self):
        self.memory._traces[0] = [step_for(self.memory)]
        context, ids = self.memory._worked_context('base', [0])
        self.assertEqual(ids, [0])
        self.assertTrue(context.startswith('base\n\n'))
        self.assertIn('source_offsets', context)
        self.assertIn('unverified', context)
        self.assertEqual(self.memory._worked_context('base', [1]), ('base', []))
        full = 'x' * 29999
        self.assertEqual(self.memory._worked_context(full, [0]), (full, []))

    def test_empty_traces_preserve_exact_base_prompt(self):
        calls_a, calls_b = [], []
        base = OutputContractMemory(lambda p: calls_a.append(p) or stub(p))
        memory = WorkedTraceMemory(lambda p: calls_b.append(p) or stub(p))
        state = json.dumps({'examples': examples()})
        base.set_state(state)
        memory.set_state(state)
        base.predict('evidence signal 1')
        memory.predict('evidence signal 1')
        self.assertEqual(calls_a, calls_b)


class ComponentBallotTests(unittest.TestCase):
    def test_complete_coverage_open_values_and_row_order(self):
        decode = ComponentBallotMemory._decode_ballots
        rows = [{'component': 'beta', 'include': False},
                {'component': 'novel', 'include': True},
                {'component': 'alpha', 'include': True}]
        self.assertEqual(decode(rows, ['alpha', 'beta'], ';'), 'novel;alpha')
        self.assertIsNone(decode(rows[1:], ['alpha', 'beta'], ';'))
        self.assertIsNone(decode(rows + rows[:1], ['alpha', 'beta'], ';'))
        for invalid in ['true', 1, None]:
            self.assertIsNone(decode([{'component': 'alpha', 'include': invalid}], ['alpha'], ';'))
        self.assertIsNone(decode([{'component': 'alpha;beta', 'include': True}], [], ';'))

    def test_ballot_assembly_and_fallback(self):
        plan = (';', ['alpha', 'beta'])
        valid = {'final_answer': 'fallback', 'use_component_ballot': True,
                 'component_decisions': [{'component': 'alpha', 'include': True},
                                         {'component': 'beta', 'include': False}]}
        for response, expected, accepted in [
                (valid, 'alpha', True),
                (dict(valid, component_decisions=valid['component_decisions'][:1]), 'fallback', False),
                (dict(valid, use_component_ballot=False), 'fallback', False)]:
            memory = ComponentBallotMemory(lambda _: json.dumps(response))
            with patch.object(memory, '_ballot_plan', return_value=plan):
                answer, meta = memory.predict('problem')
            self.assertEqual(answer, expected)
            self.assertEqual(meta['component_ballot_accepted'], accepted)

    def test_shape_and_budget_gates(self):
        memory = ComponentBallotMemory(stub)
        schema = {'separator': ';', 'parts': {'alpha; beta': ('alpha', 'beta')},
                  'support': {'alpha': 2, 'beta': 2}}
        with patch.object(memory, '_get_schema', return_value=schema):
            self.assertIsNone(memory._ballot_plan())
        schema['parts'] = {'alpha;beta': ('alpha', 'beta')}
        with patch.object(memory, '_get_schema', return_value=schema):
            self.assertEqual(memory._ballot_plan(), (';', ['alpha', 'beta']))
            full = 'x' * 29999
            self.assertEqual(memory._ballot_context(full), (full, None))
            context, plan = memory._ballot_context('base')
            self.assertTrue(context.startswith('base\n\n'))
            self.assertIsNotNone(plan)
        schema['parts'] = {'alpha;alpha': ('alpha', 'alpha')}
        with patch.object(memory, '_get_schema', return_value=schema):
            self.assertIsNone(memory._ballot_plan())

    def test_noncompositional_prompt_is_exact_base(self):
        calls_a, calls_b = [], []
        base = OutputContractMemory(lambda p: calls_a.append(p) or stub(p))
        memory = ComponentBallotMemory(lambda p: calls_b.append(p) or stub(p))
        state = json.dumps({'examples': examples()})
        base.set_state(state)
        memory.set_state(state)
        base.predict('evidence signal 1')
        memory.predict('evidence signal 1')
        self.assertEqual(calls_a, calls_b)


if __name__ == '__main__':
    unittest.main()
