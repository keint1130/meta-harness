import hashlib
import importlib
import inspect
import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from text_classification.agents.deferred_binding_memory import DeferredBindingMemory
from text_classification.agents.determinant_memory import DeterminantMemory
from text_classification.agents.exclusion_review_memory import ExclusionReviewMemory
from text_classification.agents.syntax_path_memory import SyntaxPathMemory
from text_classification.memory_features import example_text
from text_classification.memory_system import MemorySystem


SYSTEMS = (DeferredBindingMemory, SyntaxPathMemory, ExclusionReviewMemory)


def stub(_):
    return '{"final_answer":"alpha"}'


def independent_examples():
    result = []
    for target in ('alpha', 'beta'):
        counts = [0, 0]
        i = 0
        while min(counts) < 3:
            source = f'Source {target} {i}: shared signal with a separate qualifying fact.'
            part = int(hashlib.sha256(source.encode()).hexdigest(), 16) % 2
            i += 1
            if counts[part] >= 3:
                continue
            counts[part] += 1
            result.append({'input': source, 'target': target})
    return result


def state(memory, examples=None):
    memory.set_state(json.dumps({'examples': independent_examples() if examples is None else examples}))


class InterfaceTests(unittest.TestCase):
    def test_cold_start_import_discovery_and_tracked_call(self):
        for cls in SYSTEMS:
            calls = []
            memory = cls(lambda p: calls.append(p) or stub(p))
            answer, metadata = memory.predict('new facts')
            self.assertEqual(answer, 'alpha')
            self.assertEqual(len(calls), 1)
            self.assertEqual(metadata['retrieved_examples'], [])
            self.assertEqual(memory.get_last_prompt_info()['prompt_text'], calls[-1])
            found = [obj for _, obj in inspect.getmembers(importlib.import_module(cls.__module__), inspect.isclass)
                     if issubclass(obj, MemorySystem) and obj is not MemorySystem]
            self.assertEqual(found, [cls])

    def test_verified_learning_roundtrip_and_concurrent_read_only_prediction(self):
        for cls in SYSTEMS:
            memory = cls(stub)
            batch = [{'input': ex['input'], 'ground_truth': ex['target'],
                      'prediction': 'wrong', 'was_correct': False} for ex in independent_examples()]
            memory.learn_from_batch(batch)
            memory.learn_from_batch(batch)
            self.assertEqual(len(memory.examples), len(batch))
            before = memory.get_state()
            expected = memory._context('shared signal')
            with ThreadPoolExecutor(max_workers=3) as pool:
                list(pool.map(memory.predict, ['shared signal'] * 3))
            self.assertEqual(memory.get_state(), before)
            clone = cls(stub)
            clone.set_state(before)
            self.assertEqual(clone._context('shared signal'), expected)
            clone.set_state('{"examples":[]}')
            self.assertEqual(clone._context('shared signal'), ('', []))


class BindingTests(unittest.TestCase):
    def test_exact_quote_offsets_and_atomic_rejection(self):
        memory = DeferredBindingMemory(stub)
        state(memory, [{'input': 'prefix visible facts tail', 'target': 'SECRET'}])
        row = {'case_id': 0, 'links': [{'source_quote': 'visible facts',
                'query_quote': 'current facts', 'relation': 'different'}]}
        response = json.dumps({'comparisons': [row]})
        admitted = memory._admit_comparisons(response, {0: [(7, 20)]}, 'the current facts')
        self.assertEqual(admitted[0]['links'][0]['source_span'], [7, 20])
        self.assertEqual(admitted[0]['links'][0]['query_span'], [4, 17])
        for field, value in [('source_quote', 'prefix visible'), ('query_quote', 'not present'),
                             ('relation', 'proves_answer')]:
            corrupt = json.loads(json.dumps(row)); corrupt['links'][0][field] = value
            self.assertEqual(memory._admit_comparisons(
                json.dumps({'comparisons': [row, corrupt]}), {0: [(7, 20)]}, 'the current facts'), [])
        row['case_id'] = False
        self.assertEqual(memory._admit_comparisons(json.dumps({'comparisons': [row]}),
                                                  {0: [(7, 20)]}, 'the current facts'), [])

    def test_omitted_gap_is_not_a_visible_quote(self):
        memory = DeferredBindingMemory(stub)
        state(memory, [{'input': 'first facts GAP last facts', 'target': 'alpha'}])
        row = {'case_id': 0, 'links': [{'source_quote': 'facts GAP last',
                'query_quote': 'current facts', 'relation': 'shared'}]}
        self.assertEqual(memory._admit_comparisons(json.dumps({'comparisons': [row]}),
                         {0: [(0, 11), (16, 26)]}, 'current facts'), [])

    def test_blind_first_call_revealed_second_call_and_cumulative_accounting(self):
        calls = []
        row = {'case_id': 0, 'links': [{'source_quote': 'shared facts',
                'query_quote': 'shared facts', 'relation': 'shared'}]}
        def llm(prompt):
            calls.append(prompt)
            return json.dumps({'comparisons': [row]}) if len(calls) == 1 else '{"final_answer":"SECRET"}'
        memory = DeferredBindingMemory(llm)
        state(memory, [{'input': 'shared facts source', 'target': 'SECRET'}])
        answer, meta = memory.predict('shared facts current')
        self.assertEqual(answer, 'SECRET')
        self.assertEqual(len(calls), 2)
        self.assertNotIn('SECRET', calls[0])
        self.assertIn('SECRET', calls[1])
        self.assertIn('Answer-blind fact comparisons', calls[1])
        self.assertTrue(meta['comparisons'])
        self.assertEqual(memory.get_context_length(), meta['cumulative_memory_context_chars'])
        self.assertLessEqual(meta['memory_context_chars'], 30000)
        self.assertLessEqual(meta['comparison_memory_chars'], 30000)

    def test_malformed_plan_exact_base_solver_fallback(self):
        calls, base_calls = [], []
        memory = DeferredBindingMemory(lambda p: calls.append(p) or stub(p))
        base = DeterminantMemory(lambda p: base_calls.append(p) or stub(p))
        state(memory); state(base)
        self.assertEqual(memory.predict('shared signal')[0], base.predict('shared signal')[0])
        self.assertEqual(calls[-1], base_calls[-1])
        self.assertEqual(len(calls), 2)


class SyntaxTests(unittest.TestCase):
    def test_typed_path_support_and_no_value_memorization(self):
        memory = SyntaxPathMemory(stub)
        examples = independent_examples()
        for i, ex in enumerate(examples):
            ex['target'] = f'UniqueValue{i}({i})'
        state(memory, examples)
        edges = memory._get_syntax_edges()
        self.assertIn(('<text>', '<number>'), edges)
        self.assertIn(('(', '<number>'), edges)
        note, supplied = memory._syntax_note(list(range(6)), 3000)
        self.assertTrue(supplied)
        self.assertNotIn('UniqueValue', note)
        self.assertIn('Unlisted paths and new values remain valid', note)
        self.assertLessEqual(len(note), 3000)
        self.assertEqual(memory._syntax_note([], 10), ('', []))

    def test_source_deduplication_and_plain_label_backoff(self):
        memory = SyntaxPathMemory(stub)
        state(memory, [{'input': 'one source', 'target': f'a({i})'} for i in range(30)])
        self.assertEqual(memory._get_syntax_edges(), {})
        state(memory)
        self.assertEqual(memory._get_syntax_edges(), {})

    def test_cache_invalidation_and_context_cap(self):
        memory = SyntaxPathMemory(stub)
        state(memory, [{'input': ex['input'], 'target': f'value({i})'}
                       for i, ex in enumerate(independent_examples())])
        memory._get_syntax_edges()
        memory.learn_from_batch([{'input': 'fresh source', 'ground_truth': 'new(value)'}])
        self.assertIsNone(memory._syntax_edges)
        context, _ = memory._context('shared qualifying fact')
        self.assertIn('Observed output syntax paths', context)
        self.assertLessEqual(len(context), 30000)
        clone = SyntaxPathMemory(stub); clone.set_state(memory.get_state())
        self.assertEqual(clone._get_syntax_edges(), memory._get_syntax_edges())


class ExclusionTests(unittest.TestCase):
    def memory(self, llm=stub):
        memory = ExclusionReviewMemory(llm)
        state(memory)
        schema = {'separator': ';', 'parts': {'alpha': ('alpha',), 'beta': ('beta',)},
                  'support': {'alpha': 6, 'beta': 6}, 'description_chars': 10}
        return memory, schema

    def test_partition_confirmed_pairs_lossless_gate_and_open_values(self):
        memory, schema = self.memory()
        with patch.object(memory, '_get_schema', return_value=schema):
            self.assertEqual(memory._get_exclusions(), {('alpha', 'beta')})
            self.assertEqual(memory._joint_anomalies('alpha;beta'), [('alpha', 'beta')])
            for answer in ['alpha', 'alpha;new', 'alpha; beta', 'alpha;alpha', ';beta']:
                self.assertEqual(memory._joint_anomalies(answer), [])

    def test_review_needs_both_supplied_distinct_witnesses(self):
        memory, schema = self.memory()
        ps = memory._get_passage_index().scores('shared signal')
        with patch.object(memory, '_get_schema', return_value=schema):
            self.assertEqual(memory._review_evidence([('alpha','beta')], [0, 1], ps), ('', []))
            context, pairs = memory._review_evidence([('alpha','beta')], [0, 6], ps)
        self.assertEqual(pairs, [('alpha','beta')])
        self.assertIn('Verified case 0', context)
        self.assertIn('Verified case 6', context)
        self.assertLessEqual(len(context), 30000)

    def test_review_allows_justified_new_combination_and_limits_calls(self):
        calls = []
        memory, schema = self.memory(lambda p: calls.append(p) or '{"final_answer":"alpha;beta"}')
        with (patch.object(memory, '_get_schema', return_value=schema),
              patch.object(memory, '_context', return_value=('preserved context', [0, 6]))):
            answer, meta = memory.predict('both independent current facts apply')
        self.assertEqual(answer, 'alpha;beta')
        self.assertTrue(meta['semantic_review_attempted'])
        self.assertTrue(meta['repair_accepted'])
        self.assertEqual(len(calls), 2)
        self.assertIn('KEEP a new combination', calls[-1])
        self.assertEqual(memory.get_context_length(), meta['cumulative_memory_context_chars'])

    def test_empty_review_preserves_original_and_joint_observation_revokes_pair(self):
        replies = iter(['{"final_answer":"alpha;beta"}', '{}'])
        memory, schema = self.memory(lambda _: next(replies))
        with (patch.object(memory, '_get_schema', return_value=schema),
              patch.object(memory, '_context', return_value=('context', [0, 6]))):
            answer, meta = memory.predict('current facts')
        self.assertEqual(answer, 'alpha;beta')
        self.assertFalse(meta['repair_accepted'])
        memory.learn_from_batch([{'input': 'joint witness', 'ground_truth': 'alpha;beta'}])
        self.assertIsNone(memory._exclusions)
        schema['parts']['alpha;beta'] = ('alpha', 'beta')
        with patch.object(memory, '_get_schema', return_value=schema):
            self.assertNotIn(('alpha','beta'), memory._get_exclusions())

    def test_shape_only_repair_exact_base_prompt(self):
        calls, base_calls = [], []
        def make_llm(sink):
            replies = iter(['{"final_answer":"two words"}', '{"final_answer":"alpha"}'])
            return lambda p: sink.append(p) or next(replies)
        memory = ExclusionReviewMemory(make_llm(calls))
        base = DeterminantMemory(make_llm(base_calls))
        state(memory); state(base)
        self.assertEqual(memory.predict('shared signal')[0], base.predict('shared signal')[0])
        self.assertEqual(calls, base_calls)


if __name__ == '__main__':
    unittest.main()
