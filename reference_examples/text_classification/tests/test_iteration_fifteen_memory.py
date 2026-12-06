import importlib
import inspect
import json
import math
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from text_classification.agents.determinant_memory import DeterminantMemory
from text_classification.agents.evidence_key_memory import EvidenceKeyMemory
from text_classification.agents.facility_cover_memory import FacilityCoverMemory
from text_classification.agents.interval_focus_memory import IntervalFocusMemory
from text_classification.memory_system import MemorySystem


SYSTEMS = (FacilityCoverMemory, IntervalFocusMemory, EvidenceKeyMemory)


def examples(n=16):
    return [{'input': f'Independent record {i}: signal {i % 4} with qualifier {i % 3}.',
             'target': 'alpha' if i % 2 else 'beta'} for i in range(n)]


def stub(_):
    return '{"final_answer":"alpha"}'


class InterfaceTests(unittest.TestCase):
    def test_cold_start_discovery_and_tracked_calls(self):
        for cls in SYSTEMS:
            calls = []
            m = cls(lambda p: calls.append(p) or stub(p))
            answer, meta = m.predict('new input')
            self.assertEqual(answer, 'alpha')
            self.assertEqual(meta['retrieved_examples'], [])
            self.assertEqual(len(calls), 1)
            self.assertEqual(m.get_last_prompt_info()['prompt_text'], calls[0])
            discovered = [obj for _, obj in inspect.getmembers(
                importlib.import_module(cls.__module__), inspect.isclass)
                if issubclass(obj, MemorySystem) and obj is not MemorySystem]
            self.assertEqual(discovered, [cls])

    def test_state_roundtrip_cache_reset_and_concurrent_prediction(self):
        for cls in SYSTEMS:
            m = cls(stub)
            m.set_state(json.dumps({'examples': examples()}))
            context = m._context('signal 1 qualifier 2')
            state = m.get_state()
            with ThreadPoolExecutor(max_workers=3) as pool:
                list(pool.map(m.predict, ['signal 1 qualifier 2'] * 3))
            self.assertEqual(m.get_state(), state)
            clone = cls(stub)
            clone.set_state(state)
            self.assertEqual(clone._context('signal 1 qualifier 2'), context)
            clone.set_state('{"examples":[]}')
            self.assertEqual(clone._context('signal 1'), ('', []))
            self.assertLessEqual(m.get_context_length(), 30000)

    def test_verified_learning_deduplication_and_shape_repair(self):
        for cls in SYSTEMS:
            replies = iter(['{"final_answer":"two words"}', '{"final_answer":"alpha"}'])
            m = cls(lambda _: next(replies))
            batch = [dict(input='a source', prediction='wrong', ground_truth='alpha', was_correct=False)]
            m.learn_from_batch(batch)
            m.learn_from_batch(batch)
            self.assertEqual(len(m.examples), 1)
            self.assertEqual(m.examples[0]['target'], 'alpha')
            with patch.object(m, '_get_contract', return_value={
                    'kind': 'single_token', 'description': 'one token'}):
                answer, meta = m.predict('new problem')
            self.assertEqual(answer, 'alpha')
            self.assertTrue(meta['repair_accepted'])


class FacilityTests(unittest.TestCase):
    def test_dense_neighborhood_representative_beats_an_isolated_direction(self):
        m = FacilityCoverMemory(stub)
        m.set_state(json.dumps({'examples': examples(9)}))
        root = math.sqrt(0.5)
        # Four coherent y witnesses compete with a unique, lower-relevance z source.
        vectors = [{'x': 1.0}, {'x': 1.0}, {'x': root, 'z': root}]
        vectors += [{'x': 0.8, 'y': 0.6} for _ in range(6)]
        m._metric_vectors = vectors
        with patch.object(m, '_metric_vector', return_value={'x': 1.0}):
            rank = m._rank('query', [1.0, .99, .98, .8, .7, .6, .5, .4, .3])
        self.assertEqual(rank[:2], [0, 1])
        self.assertEqual(rank[2], 3)
        self.assertEqual(sorted(rank), list(range(9)))

    def test_zero_overlap_and_duplicate_source_do_not_break_selection(self):
        m = FacilityCoverMemory(stub)
        data = examples(8)
        data[4]['input'] = data[3]['input']
        m.set_state(json.dumps({'examples': data}))
        scores = [1 - i / 10 for i in range(8)]
        with patch.object(m, '_metric_vector', return_value={}):
            self.assertEqual(m._rank('absent', scores), list(range(8)))
        m._metric_vectors = None
        m._context('signal 1')
        self.assertIsNotNone(m._source_gram)
        m.learn_from_batch([dict(input='fresh record', ground_truth='gamma')])
        self.assertIsNone(m._source_gram)


class IntervalTests(unittest.TestCase):
    def test_connected_interval_retains_original_evidence_and_intervening_facts(self):
        source = ''.join(f'Passage {i:02} ' + chr(65 + i) * 90 + '. ' for i in range(14))
        state = json.dumps({'examples': [{'input': source, 'target': 'alpha'}]})
        base, m = DeterminantMemory(stub), IntervalFocusMemory(stub)
        base.set_state(state); m.set_state(state)
        m._get_passage_index(); base._get_passage_index()
        scores = [0.0] * len(m._spans)
        scores[3], scores[10] = 1.0, .9
        old, new = base._windows(0, scores), m._windows(0, scores)
        self.assertEqual(len(old), 2)
        self.assertEqual(new, [(old[0][0], old[-1][1])])
        self.assertIn('Passage 07', m._case(0, scores))
        self.assertNotIn('Passage 07', base._case(0, scores))
        for a, b in old:
            self.assertTrue(new[0][0] <= a < b <= new[0][1])

    def test_short_sources_and_zero_query_match_retain_full_source(self):
        m = IntervalFocusMemory(stub)
        source = 'Full source. ' * 100
        m.set_state(json.dumps({'examples': [{'input': source, 'target': 'alpha'}]}))
        index = m._get_passage_index()
        self.assertEqual(m._windows(0, [0] * len(index.counts)), [(0, len(source))])
        self.assertEqual(m._case(0, [0] * len(index.counts)), m._case(0))


class EvidenceKeyTests(unittest.TestCase):
    def setUp(self):
        self.m = EvidenceKeyMemory(stub)
        self.m.set_state(json.dumps({'examples': examples()}))

    def record(self, i=0):
        return {'case_id': i, 'quotes': [self.m.examples[i]['input'][:30]]}

    def test_literal_validation_is_atomic_and_merges_overlaps(self):
        source = self.m.examples[0]['input']
        valid = self.record()
        self.assertIsNotNone(self.m._literal_spans(valid, source))
        for quotes in [[], ['x'], [source[:20], 'invented unsupported source span'], [123]]:
            self.assertIsNone(self.m._literal_spans({'quotes': quotes}, source))
        self.assertEqual(self.m._literal_spans({'quotes': [source[:25], source[10:35]]}, source), [(0, 35)])

    def test_learning_schedule_acceptance_fenced_json_and_roundtrip(self):
        calls = []
        self.m._llm = lambda p: calls.append(p) or '```json\n' + json.dumps({'evidence_keys': [self.record()]}) + '\n```'
        self.m._consolidate_keys()
        self.m._consolidate_keys()
        self.assertEqual(len(calls), 1)
        self.assertIn(0, self.m._evidence_spans)
        clone = EvidenceKeyMemory(stub)
        clone.set_state(self.m.get_state())
        self.assertEqual(clone.get_state(), self.m.get_state())
        self.assertEqual(clone._context('signal 1'), self.m._context('signal 1'))

    def test_unsupplied_duplicate_and_boolean_ids_are_rejected(self):
        for records in [[self.record(), self.record()], [dict(self.record(), case_id=True)],
                        [dict(self.record(), case_id=999)]]:
            self.m._evidence_checkpoint = 0
            self.m._llm = lambda _, records=records: json.dumps({'evidence_keys': records})
            self.m._consolidate_keys()
            self.assertFalse(self.m._evidence_spans)
        self.m._evidence_checkpoint = 0
        self.m._llm = lambda _: json.dumps({'evidence_keys': [self.record()]})
        with patch.object(self.m, '_key_sources', return_value=[1, 2]):
            self.m._consolidate_keys()
        self.assertFalse(self.m._evidence_spans)

    def test_learning_failure_preserves_old_keys_and_verified_examples(self):
        self.m._evidence_spans = {0: [(0, 20)]}
        before = self.m.examples[:]
        self.m._llm = lambda _: (_ for _ in ()).throw(RuntimeError('unavailable'))
        self.m._consolidate_keys()
        self.assertEqual(self.m.examples, before)
        self.assertEqual(self.m._evidence_spans, {0: [(0, 20)]})
        self.assertEqual(self.m._evidence_history[-1]['error_type'], 'RuntimeError')

    def test_sparse_keys_fuse_without_losing_anchors_or_unindexed_cases(self):
        self.m._evidence_spans = {9: [(0, len(self.m.examples[9]['input']))]}
        rank = self.m._fuse_keys('signal 1', list(range(16)))
        self.assertEqual(rank[:2], [0, 1])
        # One indexed source gets a bounded promotion, preserving the stronger raw witnesses.
        self.assertEqual(rank.index(9), 6)
        self.assertEqual(sorted(rank), list(range(16)))
        self.assertEqual(self.m._fuse_keys('zzzzzzzzzz', list(range(16))), list(range(16)))

    def test_empty_keys_preserve_base_prompt_and_learning_never_runs_in_prediction(self):
        a, b = [], []
        base = DeterminantMemory(lambda p: a.append(p) or stub(p))
        self.m._llm = lambda p: b.append(p) or stub(p)
        base.set_state(json.dumps({'examples': examples()}))
        base.predict('signal 1')
        self.m.predict('signal 1')
        self.assertEqual(a, b)
        self.assertFalse(self.m._evidence_history)

    def test_generated_prose_is_never_solver_evidence(self):
        self.m._llm = lambda _: json.dumps({'evidence_keys': [dict(self.record(), explanation='GENERATED_SECRET')]})
        self.m._consolidate_keys()
        calls = []
        self.m._llm = lambda p: calls.append(p) or stub(p)
        self.m.predict('signal 1')
        self.assertTrue(self.m._evidence_spans)
        self.assertTrue(all('GENERATED_SECRET' not in p for p in calls))
        self.assertNotIn('GENERATED_SECRET', self.m.get_state())


if __name__ == '__main__':
    unittest.main()
