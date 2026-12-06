import importlib
import inspect
import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from text_classification.agents.confusion_cluster_memory import ConfusionClusterMemory
from text_classification.agents.determinant_memory import DeterminantMemory
from text_classification.agents.determinant_panel_memory import DeterminantPanelMemory
from text_classification.agents.surface_form_memory import SurfaceFormMemory
from text_classification.memory_features import example_text
from text_classification.memory_system import MemorySystem


SYSTEMS = (ConfusionClusterMemory, DeterminantPanelMemory, SurfaceFormMemory)


def stub(_):
    return '{"final_answer":"alpha"}'


def restore(memory, examples):
    memory.set_state(json.dumps({'examples': examples}))
    return memory


def sources():
    return [{'input': f'{word}ish independent source {i}', 'target': word}
            for word in ('amber', 'cobalt') for i in range(12)]


class InterfaceTests(unittest.TestCase):
    def test_cold_start_discovery_and_tracked_llm(self):
        for cls in SYSTEMS:
            calls = []
            memory = cls(lambda p: calls.append(p) or stub(p))
            answer, metadata = memory.predict('new current facts')
            self.assertEqual(answer, 'alpha')
            self.assertEqual(len(calls), 1)
            self.assertEqual(metadata['retrieved_examples'], [])
            self.assertEqual(memory.get_last_prompt_info()['prompt_text'], calls[-1])
            found = [obj for _, obj in inspect.getmembers(importlib.import_module(cls.__module__), inspect.isclass)
                     if issubclass(obj, MemorySystem) and obj is not MemorySystem]
            self.assertEqual(found, [cls])

    def test_verified_only_learning_roundtrip_and_concurrent_state_stability(self):
        batch = [{'input': e['input'], 'ground_truth': e['target'], 'prediction': 'wrong',
                  'was_correct': False} for e in sources()]
        for cls in SYSTEMS:
            memory = cls(stub)
            memory.learn_from_batch(batch)
            memory.learn_from_batch(batch)
            self.assertEqual(len(memory.examples), len(batch))
            self.assertNotIn('wrong', {e['target'] for e in memory.examples})
            state = memory.get_state()
            expected = memory._context('amberish independent source')
            clone = cls(stub)
            clone.set_state(state)
            self.assertEqual(clone._context('amberish independent source'), expected)
            with ThreadPoolExecutor(max_workers=3) as pool:
                results = list(pool.map(memory.predict, ['amberish', 'cobaltish', 'unrelated']))
            self.assertTrue(all(answer == 'alpha' for answer, _ in results))
            self.assertEqual(memory.get_state(), state)
            clone.set_state('{"examples":[]}')
            self.assertEqual(clone.get_context_length(), 0)

    def test_per_query_context_accounting(self):
        for cls in SYSTEMS:
            memory = restore(cls(stub), sources())

            def run(query):
                _, metadata = memory.predict(query)
                return memory.get_context_length(), metadata['memory_context_chars']

            with ThreadPoolExecutor(max_workers=3) as pool:
                results = list(pool.map(run, ['amber', 'cobalt', 'independent source']))
            self.assertTrue(all(actual == reported for actual, reported in results))


class ConfusionTests(unittest.TestCase):
    def test_global_matching_avoids_greedy_trap_and_preserves_singletons(self):
        memory = restore(ConfusionClusterMemory(stub),
                         [{'input': str(i), 'target': label} for i, label in enumerate('abcde')])
        memory._confusions = {('a', 'b'): 6, ('a', 'c'): 5, ('b', 'd'): 5}
        self.assertEqual(memory._confusion_groups([0, 1, 2, 3, 4]), [(0, 2), (1, 3), (4,)])

    def test_conflicting_and_duplicate_sources_do_not_create_confusions(self):
        memory = restore(ConfusionClusterMemory(stub), [
            {'input': 'identical', 'target': 'a'}, {'input': 'identical', 'target': 'b'},
            {'input': 'separate', 'target': 'c'}, {'input': 'separate', 'target': 'c'}])
        self.assertEqual(memory._get_confusions(), {})
        memory.learn_from_batch([{'input': 'new source', 'ground_truth': 'd'}])
        self.assertIsNone(memory._confusions)
        memory._get_confusions()
        memory.set_state('{"examples":[]}')
        self.assertIsNone(memory._confusions)

    def test_grouping_preserves_every_case_and_global_inventory(self):
        examples = [{'input': f'common input evidence {i}', 'target': label}
                    for i, label in enumerate(['a', 'b', 'c', 'a', 'b', 'c'])]
        memory = restore(ConfusionClusterMemory(stub), examples)
        base = restore(DeterminantMemory(stub), examples)
        memory._confusions = {('a', 'b'): 1, ('b', 'c'): 1, ('c', 'a'): 1}
        context, selected = memory._context('common evidence')
        old, original_ids = base._context('common evidence')
        self.assertEqual(selected, original_ids)
        self.assertIn('Retrieval-confusion pair', context)
        scores = memory._get_passage_index().scores('common evidence')
        for i in selected:
            row = f'Verified case {i}:\n{memory._case(i, scores)}'
            self.assertEqual(context.count(row), 1)
        inventory = old.split('\n\nObserved output component:', 1)[-1]
        self.assertTrue(context.endswith(inventory))
        self.assertLessEqual(len(context), 30000)

    def test_zero_confusions_preserve_exact_base_prompt(self):
        calls_a, calls_b = [], []
        a = restore(ConfusionClusterMemory(lambda p: calls_a.append(p) or stub(p)), sources())
        b = restore(DeterminantMemory(lambda p: calls_b.append(p) or stub(p)), sources())
        a._confusions = {}
        a.predict('amber'); b.predict('amber')
        self.assertEqual(calls_a, calls_b)

    def test_group_headers_cannot_exceed_context_budget(self):
        memory = restore(ConfusionClusterMemory(stub), [
            {'input': 'first source', 'target': 'alpha'},
            {'input': 'second source', 'target': 'beta'}])
        memory._confusions = {('alpha', 'beta'): 1}
        with patch.object(memory, '_case', return_value='X' * 14900):
            original = memory._base_context('source')
            actual = memory._context('source')
        self.assertEqual(actual, original)
        self.assertEqual(memory._prompt_local.confusion_groups, [])
        self.assertLessEqual(len(actual[0]), 30000)


class PanelTests(unittest.TestCase):
    def scripted(self, replies):
        calls = []
        replies = iter(replies)

        def llm(prompt):
            calls.append(prompt)
            reply = next(replies)
            if isinstance(reply, Exception):
                raise reply
            return json.dumps({'final_answer': reply})

        memory = restore(DeterminantPanelMemory(llm), [
            {'input': f'common source {i}', 'target': label}
            for i, label in enumerate(('alpha', 'beta', 'alpha', 'beta'))])
        memory._contract = {'kind': 'single_token', 'description': 'one nonempty token'}
        memory._contract_built = True
        return memory, calls

    def test_determinant_primary_and_alternate_source_independence(self):
        m = restore(DeterminantPanelMemory(stub), sources())
        base = restore(DeterminantMemory(stub), sources())
        query = 'amber cobalt independent source'
        context, primary = m._context(query)
        self.assertEqual((context, primary), base._context(query))
        alternate, _ = m._panel(query, primary)
        self.assertFalse({example_text(m.examples[i]) for i in primary}
                         & {example_text(m.examples[i]) for i in alternate})
        scores = m._get_index().scores(query)
        raw = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
        self.assertEqual(m._rank(query, scores)[:2], raw[:2])

    def test_shared_shape_repair_and_open_adjudication_call_ceiling(self):
        m, calls = self.scripted(['bad shape', 'alpha', 'beta', 'novel'])
        with (patch.object(m, '_context', return_value=('primary memory', [0, 1])),
              patch.object(m, '_panel', return_value=([2, 3], True)),
              patch.object(m, '_panel_context', return_value=('alternate memory', [2, 3]))):
            answer, metadata = m.predict('new complete problem')
        self.assertEqual(answer, 'novel')
        self.assertEqual(len(calls), 4)
        self.assertEqual(metadata['prediction_calls'], 4)
        self.assertEqual(len(metadata['shape_repairs']), 1)
        self.assertEqual(metadata['arbitration_decision'], 'adjudicated')
        self.assertEqual(m.get_context_length(), metadata['memory_context_chars'])
        self.assertIn('Panel A verified case', calls[-1])
        self.assertIn('Panel B verified case', calls[-1])

    def test_failed_alternate_preserves_primary(self):
        m, calls = self.scripted(['alpha', RuntimeError('optional unavailable'), ''])
        with (patch.object(m, '_context', return_value=('primary', [0, 1])),
              patch.object(m, '_panel', return_value=([2, 3], True)),
              patch.object(m, '_panel_context', return_value=('alternate', [2, 3]))):
            answer, metadata = m.predict('new facts')
        self.assertEqual(answer, 'alpha')
        self.assertLessEqual(len(calls), 4)
        self.assertEqual(metadata['arbitration_decision'], 'inadmissible_alternate_retained_primary')


class SurfaceTests(unittest.TestCase):
    def test_learned_affix_and_two_literal_witnesses(self):
        m = restore(SurfaceFormMemory(stub), sources())
        record = m._get_surface_forms()['amberish']
        self.assertEqual(record['target'], 'amber')
        self.assertEqual(record['affix'], 'ish')
        self.assertGreaterEqual(min(record['partition_counts']), 2)
        context, matches = m._surface_context('amberish')
        self.assertEqual(len(matches), 1)
        self.assertEqual(len(set(matches[0]['sources'])), 2)
        self.assertIn('Complete verified answer: amber', context)
        for i in matches[0]['sources']:
            self.assertIn('amberish', example_text(m.examples[i]))
        self.assertEqual(m._surface_context('unseen answer'), ('', []))

    def test_duplicates_and_verified_values_never_become_aliases(self):
        m = restore(SurfaceFormMemory(stub), [sources()[0]] * 20)
        self.assertEqual(m._get_surface_forms(), {})
        restore(m, sources())
        self.assertIn('amberish', m._get_surface_forms())
        m.learn_from_batch([{'input': 'contradicting output evidence', 'ground_truth': 'amberish'}])
        self.assertIsNone(m._surface_forms)
        self.assertNotIn('amberish', m._get_surface_forms())
        m.set_state('{"examples":[]}')
        self.assertIsNone(m._surface_forms)

    def test_review_is_open_and_fails_back_without_automatic_rewrite(self):
        for followup in ('amber', 'novel', '', RuntimeError('optional failure')):
            replies = iter(['amberish', followup])
            calls = []

            def llm(prompt):
                calls.append(prompt)
                value = next(replies)
                if isinstance(value, Exception):
                    raise value
                return json.dumps({'final_answer': value})

            m = restore(SurfaceFormMemory(llm), sources())
            answer, metadata = m.predict('current complete facts')
            expected = followup if isinstance(followup, str) and followup else 'amberish'
            self.assertEqual(answer, expected)
            self.assertEqual(len(calls), 2)
            self.assertEqual(metadata['prediction_calls'], 2)
            self.assertTrue(metadata['surface_review_attempted'])
            self.assertIn('incidental', calls[-1])
            primary_chars = len(m._context('current complete facts')[0])
            self.assertEqual(metadata['memory_context_chars'], primary_chars + metadata['surface_review_context_chars'])

    def test_shared_review_and_shape_allowance(self):
        m = restore(SurfaceFormMemory(stub), sources())
        context, _ = m._surface_context('amberish')
        with (patch.object(m, '_surface_context', return_value=(context, [{'surface': 'bad shape'}])),
              patch.object(m, 'call_llm', side_effect=['{"final_answer":"bad shape"}', '{"final_answer":"amber"}']) as call):
            answer, metadata = m.predict('current facts')
        self.assertEqual(answer, 'amber')
        self.assertEqual(call.call_count, 2)
        self.assertTrue(metadata['repair_attempted'])
        self.assertTrue(metadata['repair_accepted'])

    def test_no_surface_matches_preserve_exact_base_prompt(self):
        calls_a, calls_b = [], []
        a = restore(SurfaceFormMemory(lambda p: calls_a.append(p) or stub(p)), sources())
        b = restore(DeterminantMemory(lambda p: calls_b.append(p) or stub(p)), sources())
        a.predict('amber facts'); b.predict('amber facts')
        self.assertEqual(calls_a, calls_b)

    def test_oversize_witnesses_disable_review_atomically(self):
        target = 'amber' + 'a' * 16000
        alias = target + 'ish'
        m = restore(SurfaceFormMemory(stub), [
            {'input': f'{alias} source {i}', 'target': target} for i in (0, 1)])
        m._surface_forms = {alias: {'target': target, 'sources': [0, 1],
                                    'side': 'suffix', 'affix': 'ish'}}
        self.assertEqual(m._surface_context(alias), ('', []))


if __name__ == '__main__':
    unittest.main()
