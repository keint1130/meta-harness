import hashlib
import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from text_classification.agents.decision_span_memory import DecisionSpanMemory
from text_classification.agents.local_innovation_memory import LocalInnovationMemory
from text_classification.agents.output_contract_memory import OutputContractMemory
from text_classification.agents.metric_window_memory import MetricWindowMemory
from text_classification.inner_loop import load_memory_system
from text_classification.memory_features import example_text


SYSTEMS = (DecisionSpanMemory, LocalInnovationMemory, OutputContractMemory)
NAMES = ('decision_span_memory', 'local_innovation_memory', 'output_contract_memory')


def row(source, target, wrong=None):
    return {'input': 'Instructions\n' + source + '\nEnd instructions',
            'ground_truth': target, 'prediction': wrong or '',
            'was_correct': wrong is None, 'metadata': {'raw_question': source}}


def examples():
    return [row(f'amber warm device serial {i}', 'warm') for i in range(8)] + [
        row(f'cyan cold device serial {i}', 'cool') for i in range(8)]


def stub(_):
    return '```json\n{"reasoning":"stub", "final_answer":"ok"}\n```'


def long_examples():
    source = ('Routine boilerplate archive statement. ' * 60
              + 'Amber beacon activation signature. ')
    return [row(source, 'warm'), row('Amber beacon activation confirmed.', 'warm'),
            row('Amber beacon activation independently observed.', 'warm'),
            row('Routine boilerplate archive statement. Cyan inactive signature.', 'cool')]


class Contracts(unittest.TestCase):
    def test_discovery_cold_start_and_tracked_extraction(self):
        for name, cls in zip(NAMES, SYSTEMS):
            calls = []
            memory = load_memory_system(name, lambda p: calls.append(p) or stub(p))
            self.assertIsInstance(memory, cls)
            state = memory.get_state()
            answer, metadata = memory.predict('new complete problem')
            self.assertEqual(answer, 'ok')
            self.assertEqual(len(calls), 1)
            self.assertEqual(metadata['retrieved_examples'], [])
            self.assertEqual(metadata['memory_context_chars'], 0)
            self.assertEqual(state, memory.get_state())
            self.assertEqual(memory.get_last_prompt_info()['prompt_text'], calls[-1])

    def test_verified_learning_roundtrip_and_cache_invalidation(self):
        for cls in SYSTEMS:
            calls = []
            memory = cls(lambda p: calls.append(p) or stub(p))
            memory.learn_from_batch(examples())
            memory.predict('amber warm')
            calls.clear()
            memory.learn_from_batch([row('new amber source', 'truth', 'false')] * 2)
            self.assertEqual(calls, [])
            self.assertEqual(len(memory.examples), 17)
            self.assertEqual(memory.examples[-1]['target'], 'truth')
            self.assertEqual(memory.examples[-1]['mistake'], 'false')
            if cls is DecisionSpanMemory:
                self.assertIsNone(memory._decision_spans)
            if cls is LocalInnovationMemory:
                self.assertIsNone(memory._local_vectors)
            if cls is OutputContractMemory:
                self.assertFalse(memory._contract_built)
            clone = cls(stub)
            clone.set_state(memory.get_state())
            self.assertEqual(memory._context('amber warm'), clone._context('amber warm'))
            clone.set_state('{"examples": []}')
            self.assertEqual(clone._context('amber'), ('', []))
            if cls is DecisionSpanMemory:
                self.assertEqual(clone._get_decision_spans(), {})
            if cls is LocalInnovationMemory:
                self.assertEqual(clone._rank('amber', []), [])
            if cls is OutputContractMemory:
                self.assertIsNone(clone._get_contract())

    def test_concurrent_prediction_preserves_state_and_full_input(self):
        for cls in SYSTEMS:
            calls = []
            memory = cls(lambda p: calls.append(p) or stub(p))
            memory.learn_from_batch(examples())
            state = memory.get_state()
            queries = ['Instructions\namber warm\nEnd instructions',
                       'Instructions\ncyan cold\nEnd instructions'] * 3
            with ThreadPoolExecutor(max_workers=3) as pool:
                outputs = list(pool.map(memory.predict, queries))
            self.assertEqual(memory.get_state(), state)
            self.assertEqual(len(calls), len(queries))
            for answer, metadata in outputs:
                self.assertEqual(answer, 'ok')
                self.assertLessEqual(metadata['memory_context_chars'], 30000)
                self.assertLessEqual(len(metadata['retrieved_examples']), 6)
            for query in set(queries):
                self.assertTrue(any('Problem:\n' + query in prompt for prompt in calls))

    def test_large_sources_keep_complete_targets_and_budget(self):
        for cls in SYSTEMS:
            memory = cls(stub)
            memory.learn_from_batch([row('amber evidence. ' * 1800, 'complete target a'),
                                     row('cyan evidence. ' * 1800, 'complete target b')])
            _, metadata = memory.predict('amber evidence')
            context, selected = memory._context('amber evidence')
            self.assertLessEqual(metadata['memory_context_chars'], 30000)
            for i in selected:
                self.assertIn('Verified answer: ' + memory.examples[i]['target'], context)


class DecisionSpans(unittest.TestCase):
    def test_independent_margin_preserves_a_query_distant_decisive_passage(self):
        memory = DecisionSpanMemory(stub)
        memory.learn_from_batch(long_examples())
        span = memory._get_decision_spans()[0]
        source = example_text(memory.examples[0])
        self.assertIn('Amber beacon', source[slice(*span)])
        scores = memory._get_passage_index().scores('routine boilerplate archive statement')
        original = memory._query_windows(0, scores)
        retained = memory._windows(0, scores)
        self.assertFalse(any(a <= span[0] and span[1] <= b for a, b in original))
        self.assertTrue(any(a <= span[0] and span[1] <= b for a, b in retained))
        for a, b in original:
            self.assertTrue(any(c <= a and b <= d for c, d in retained))
        rendered = memory._case(0, scores)
        self.assertIn('Amber beacon', rendered)
        self.assertIn('Verified answer: warm', rendered)
        for a, b in retained:
            self.assertIn(source[a:b], rendered)

    def test_same_source_cannot_corroborate_or_contradict_itself(self):
        memory = DecisionSpanMemory(stub)
        rows = long_examples()
        memory.learn_from_batch([rows[0], rows[1], rows[1], rows[-1]])
        self.assertEqual(memory._get_decision_spans(), {})
        memory.learn_from_batch([row(example_text(memory.examples[0]), 'cool')])
        self.assertNotIn(0, memory._get_decision_spans())

    def test_short_and_unsupported_sources_use_exact_base_context(self):
        for batch in (examples(), [row('unique narrative. ' * 200, 'only one')]):
            memory = DecisionSpanMemory(stub)
            memory.learn_from_batch(batch)
            base = MetricWindowMemory(stub)
            base.set_state(memory.get_state())
            self.assertEqual(memory._get_decision_spans(), {})
            self.assertEqual(memory._context('unique amber'), base._context('unique amber'))

    def test_learning_and_restoration_rebuild_decision_spans(self):
        memory = DecisionSpanMemory(stub)
        memory.learn_from_batch(long_examples())
        self.assertIn(0, memory._get_decision_spans())
        memory.learn_from_batch([row('additional evidence', 'new')])
        self.assertIsNone(memory._decision_spans)
        clone = DecisionSpanMemory(stub)
        clone.set_state(memory.get_state())
        self.assertEqual(memory._get_decision_spans(), clone._get_decision_spans())
        clone.set_state('{"examples": []}')
        self.assertEqual(clone._get_decision_spans(), {})


class LocalInnovations(unittest.TestCase):
    def test_neighborhood_shared_cues_do_not_hide_a_distinctive_witness(self):
        memory = LocalInnovationMemory(stub)
        memory.learn_from_batch([row(f'source {i}', str(i)) for i in range(5)])
        memory._local_vectors = [
            {'common': 1, 'anchor': 1}, {'common': 1, 'anchor': 1},
            {'common': 1, 'wrong': 1}, {'common': 1, 'needle': 1},
            {'common': 1, 'other': 1}]
        with (patch.object(memory, '_base_rank', return_value=list(range(5))),
              patch.object(memory, '_metric_vector', return_value={'common': 1, 'needle': 1})):
            self.assertEqual(memory._rank('needle', [1] * 5), [0, 1, 3, 2, 4])
        memory.examples.append(dict(memory.examples[2], target='conflicting'))
        memory._local_vectors.append(memory._local_vectors[2])
        with (patch.object(memory, '_base_rank', return_value=list(range(6))),
              patch.object(memory, '_metric_vector', return_value={'common': 1, 'needle': 1})):
            order = memory._rank('needle', [1] * 6)
            self.assertEqual([i for i in order if i != 5], [0, 1, 3, 2, 4])

    def test_raw_anchors_full_permutation_and_unknown_query_backoff(self):
        memory = LocalInnovationMemory(stub)
        memory.learn_from_batch(examples())
        for query in ('amber warm', 'cyan cold', '!!!!'):
            scores = memory._get_index().scores(query)
            raw = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
            order = memory._rank(query, scores)
            self.assertEqual(order[:2], raw[:2])
            self.assertEqual(sorted(order), list(range(16)))
        self.assertEqual(memory._rank('!!!!', [0] * 16), memory._base_rank('!!!!', [0] * 16))

    def test_all_shared_or_insufficient_independent_sources_restore_base(self):
        memory = LocalInnovationMemory(stub)
        memory.learn_from_batch([row('same source', str(i)) for i in range(5)])
        scores = memory._get_index().scores('same source')
        self.assertEqual(memory._rank('same source', scores), memory._base_rank('same source', scores))
        memory.learn_from_batch(examples())
        memory._local_vectors = [{'common': 1}] * len(memory.examples)
        with patch.object(memory, '_metric_vector', return_value={'common': 1}):
            scores = memory._get_index().scores('amber warm')
            self.assertEqual(memory._rank('amber warm', scores), memory._base_rank('amber warm', scores))

    def test_local_cache_is_invalidated_by_learning_and_restore(self):
        memory = LocalInnovationMemory(stub)
        memory.learn_from_batch(examples())
        memory._context('amber warm')
        self.assertIsNotNone(memory._local_vectors)
        memory.learn_from_batch([row('new independent source', 'new')])
        self.assertIsNone(memory._local_vectors)
        memory._context('amber warm')
        memory.set_state('{"examples": []}')
        self.assertIsNone(memory._local_vectors)


class OutputContracts(unittest.TestCase):
    def test_shapes_are_open_and_types_are_distinguished(self):
        valid = {'json_object': '{"unseen": 2}', 'json_array': '["novel"]',
                 'integer': '-17', 'number': '-2.5e+3',
                 'single_token': 'entirely_unseen_value', 'single_line': 'novel answer here'}
        invalid = {'json_object': '[]', 'json_array': '{}', 'integer': '2.5',
                   'number': 'twenty', 'single_token': 'two words', 'single_line': 'two\nlines'}
        for kind in valid:
            self.assertTrue(OutputContractMemory._accepts(kind, valid[kind]))
            self.assertFalse(OutputContractMemory._accepts(kind, invalid[kind]))
            self.assertFalse(OutputContractMemory._accepts(kind, ''))

    def test_contract_requires_independent_sources_in_both_partitions(self):
        memory = OutputContractMemory(stub)
        memory.learn_from_batch([row('identical', str(i)) for i in range(20)])
        self.assertIsNone(memory._get_contract())
        # Many target variants from one source in each partition are still just two sources.
        opposite = next(f'candidate {i}' for i in range(100)
                        if int(hashlib.sha256(f'candidate {i}'.encode()).hexdigest(), 16) % 2
                        != int(hashlib.sha256(b'identical').hexdigest(), 16) % 2)
        memory.learn_from_batch([row(opposite, str(i)) for i in range(20)])
        self.assertIsNone(memory._get_contract())
        memory.learn_from_batch(examples())
        self.assertEqual(memory._get_contract()['kind'], 'single_token')

    def test_valid_novel_answer_needs_no_repair_and_base_prompt_is_exact(self):
        calls = []
        memory = OutputContractMemory(lambda p: calls.append(p) or '{"final_answer":"unseen"}')
        memory.learn_from_batch(examples())
        base_calls = []
        base = MetricWindowMemory(lambda p: base_calls.append(p) or stub(p))
        base.set_state(memory.get_state())
        answer, metadata = memory.predict('amber')
        base.predict('amber')
        self.assertEqual(answer, 'unseen')
        self.assertEqual(calls, base_calls)
        self.assertFalse(metadata['repair_attempted'])

    def test_invalid_shape_requests_one_tracked_repair_with_complete_problem(self):
        calls = []
        responses = iter(['{"final_answer":"bad answer"}', '{"final_answer":"new_answer"}'])
        memory = OutputContractMemory(lambda p: calls.append(p) or next(responses))
        memory.learn_from_batch(examples())
        problem = 'Instructions\namber warm\nEnd instructions'
        state = memory.get_state()
        answer, metadata = memory.predict(problem)
        self.assertEqual(answer, 'new_answer')
        self.assertEqual(len(calls), 2)
        self.assertTrue(metadata['repair_attempted'])
        self.assertTrue(metadata['repair_accepted'])
        self.assertIn('Problem:\n' + problem, calls[1])
        self.assertIn('explicit answer instructions take precedence', calls[1])
        self.assertNotIn('Reference memory:', calls[1])
        self.assertEqual(memory.get_last_prompt_info()['prompt_text'], calls[1])
        self.assertEqual(memory.get_state(), state)

    def test_malformed_or_still_invalid_repair_retains_original_without_retry(self):
        for repair in ('not JSON', '{"final_answer":"still invalid"}'):
            responses = iter(['{"final_answer":"original answer"}', repair])
            calls = []
            memory = OutputContractMemory(lambda p: calls.append(p) or next(responses))
            memory.learn_from_batch(examples())
            answer, metadata = memory.predict('amber')
            self.assertEqual(answer, 'original answer')
            self.assertEqual(len(calls), 2)
            self.assertFalse(metadata['repair_accepted'])
            self.assertEqual(metadata['full_response'], metadata['initial_full_response'])

    def test_contract_broadens_and_revokes_after_new_verified_shapes(self):
        memory = OutputContractMemory(stub)
        memory.learn_from_batch([row(f'input {i}', str(i)) for i in range(20)])
        self.assertEqual(memory._get_contract()['kind'], 'integer')
        memory.learn_from_batch([row('more input', 'two words')])
        self.assertFalse(memory._contract_built)
        self.assertEqual(memory._get_contract()['kind'], 'single_line')
        memory.learn_from_batch([row('another input', 'two\nlines')])
        self.assertIsNone(memory._get_contract())
        clone = OutputContractMemory(stub)
        clone.set_state(memory.get_state())
        self.assertIsNone(clone._get_contract())


if __name__ == '__main__':
    unittest.main()
