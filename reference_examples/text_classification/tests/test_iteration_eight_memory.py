import itertools
import json
import random
import unittest
from concurrent.futures import ThreadPoolExecutor

from text_classification.agents.alignment_gap_memory import AlignmentGapMemory
from text_classification.agents.facet_assignment_memory import FacetAssignmentMemory
from text_classification.agents.mdl_hierarchy_memory import MdlHierarchyMemory
from text_classification.agents.metric_window_memory import MetricWindowMemory
from text_classification.inner_loop import load_memory_system
from text_classification.memory_features import example_text, query_text


SYSTEMS = (AlignmentGapMemory, FacetAssignmentMemory, MdlHierarchyMemory)
NAMES = ('alignment_gap_memory', 'facet_assignment_memory', 'mdl_hierarchy_memory')


def row(source, target, mistake=None):
    return {'input': f'Instructions\n{source}\nEnd instructions', 'ground_truth': target,
            'prediction': mistake or '', 'was_correct': mistake is None,
            'metadata': {'raw_question': source}}


def examples():
    return [row(f'The amber device has warm bright light. Serial {i}.', 'warm') for i in range(16)] + [
        row(f'The cyan device has cold dim light. Serial {i}.', 'cool') for i in range(16)]


class Contracts(unittest.TestCase):
    def test_discovery_cold_start_and_tracked_json_extraction(self):
        for name, cls in zip(NAMES, SYSTEMS):
            with self.subTest(name=name):
                calls = []
                memory = load_memory_system(name, lambda prompt: calls.append(prompt) or
                                            '```json\n{"final_answer":"ok"}\n```')
                self.assertIsInstance(memory, cls)
                state = memory.get_state()
                answer, metadata = memory.predict('new problem')
                self.assertEqual(answer, 'ok')
                self.assertEqual(len(calls), 1)
                self.assertEqual(memory.get_last_prompt_info()['prompt_text'], calls[0])
                self.assertEqual(metadata['retrieved_examples'], [])
                self.assertEqual(metadata['memory_context_chars'], 0)
                self.assertEqual(memory.get_state(), state)

    def test_verified_storage_deduplication_and_cache_invalidation(self):
        for cls in SYSTEMS:
            with self.subTest(cls=cls.__name__):
                calls = []
                memory = cls(lambda prompt: calls.append(prompt) or '{}')
                memory.learn_from_batch(examples())
                memory._context('amber device. light.')
                memory.learn_from_batch([row('different facts', 'truth', 'wrong')] * 2)
                self.assertEqual(len(memory.examples), 33)
                self.assertEqual(memory.examples[-1]['target'], 'truth')
                self.assertEqual(memory.examples[-1]['mistake'], 'wrong')
                self.assertEqual(calls, [])
                clone = cls(lambda _: '{}')
                clone.set_state(memory.get_state())
                self.assertEqual(memory._context('different facts'), clone._context('different facts'))
                memory.set_state('{"examples":[]}')
                self.assertEqual(memory._context('amber'), ('', []))

    def test_roundtrip_read_only_predictions_and_wrapper_removal(self):
        for cls in SYSTEMS:
            with self.subTest(cls=cls.__name__):
                memory = cls(lambda _: '{"final_answer":"ok"}')
                memory.learn_from_batch(examples())
                state = memory.get_state()
                clone = cls(lambda _: '{"final_answer":"ok"}')
                clone.set_state(state)
                self.assertEqual(clone._context('amber warm'), memory._context('amber warm'))
                full = 'Instructions\namber warm\nEnd instructions'
                self.assertEqual(query_text(full, memory.examples), 'amber warm')
                clone.predict(full)
                self.assertEqual(clone.get_state(), state)
                self.assertEqual(set(json.loads(state)), {'examples'})
                context, _ = clone._context('amber warm')
                self.assertNotIn('Instructions', context)

    def test_complete_permutation_and_raw_anchors(self):
        for cls in SYSTEMS:
            memory = cls(lambda _: '{}')
            memory.learn_from_batch(examples())
            query = 'The amber device has cold dim light. Serial 8.'
            scores = memory._get_index().scores(query)
            raw = sorted(range(len(scores)), key=lambda p: (-scores[p], p))
            ranking = memory._rank(query, scores)
            self.assertEqual(ranking[:2], raw[:2])
            self.assertEqual(sorted(ranking), list(range(32)))

    def test_budget_and_complete_selected_sources_and_answers(self):
        for cls in SYSTEMS:
            memory = cls(lambda _: '{"final_answer":"ok"}')
            memory.learn_from_batch([row('common ' + 'x' * 35000, 'large'), row('common small', 'small')])
            _, metadata = memory.predict('common')
            self.assertLessEqual(metadata['memory_context_chars'], 30000)
            self.assertEqual(memory.get_context_length(), metadata['memory_context_chars'])
            prompt = memory.get_last_prompt_info()['prompt_text']
            self.assertIn('Verified answer: small', prompt)
            passage_scores = memory._get_passage_index().scores('common')
            for p in metadata['retrieved_examples']:
                self.assertIn(memory._case(p, passage_scores), prompt)

    def test_parallel_predictions_keep_individual_problem_and_state(self):
        for cls in SYSTEMS:
            memory = cls(lambda _: '{"final_answer":"ok"}')
            memory.learn_from_batch(examples())
            state = memory.get_state()

            def predict(query):
                answer, metadata = memory.predict(query)
                return answer, metadata, memory.get_last_prompt_info()['prompt_text']

            queries = ['amber warm. light.', 'cyan cold. serial.', 'unknown', 'amber cyan']
            with ThreadPoolExecutor(max_workers=4) as pool:
                results = list(pool.map(predict, queries))
            for query, (answer, metadata, prompt) in zip(queries, results):
                self.assertEqual(answer, 'ok')
                self.assertIn(f'Problem:\n{query}\n', prompt)
                self.assertLessEqual(metadata['memory_context_chars'], 30000)
            self.assertEqual(memory.get_state(), state)


class AlignmentTests(unittest.TestCase):
    def test_changes_have_exact_offsets_and_shared_literal_anchor(self):
        source = 'The device is amber and has warm light.'
        query = 'The device is cyan and has cold light.'
        records = AlignmentGapMemory._alignment_records(query, source)
        self.assertTrue(records)
        self.assertTrue(any(r['source_quote'] == 'amber' and r['query_quote'] == 'cyan' for r in records))
        for record in records:
            a, b = record['source_span']; c, d = record['query_span']
            self.assertEqual(record['source_quote'], source[a:b])
            self.assertEqual(record['query_quote'], query[c:d])
            self.assertIn(record['shared_anchor'], source)
            self.assertIn(record['shared_anchor'], query)

    def test_whitespace_cannot_create_a_fabricated_shared_quote(self):
        source = 'one two three old'
        query = 'one\ttwo three new'
        self.assertEqual(AlignmentGapMemory._alignment_records(query, source), [])

    def test_insertions_and_unicode_retain_both_sides(self):
        for source, query in [('one two three tail', 'one two three inserted tail'),
                              ('甲乙丙丁红光', '甲乙丙丁蓝光')]:
            records = AlignmentGapMemory._alignment_records(query, source)
            self.assertTrue(records)
            for record in records:
                a, b = record['source_span']; c, d = record['query_span']
                self.assertEqual(record['source_quote'], source[a:b])
                self.assertEqual(record['query_quote'], query[c:d])

    def test_identity_has_exact_base_prompt_and_active_ledger_is_conditional(self):
        memory = AlignmentGapMemory(lambda _: '{"final_answer":"ok"}')
        base = MetricWindowMemory(lambda _: '{"final_answer":"ok"}')
        batch = [row('The device is amber and has warm light.', 'warm')]
        memory.learn_from_batch(batch); base.learn_from_batch(batch)
        query = example_text(memory.examples[0])
        memory.predict(query); base.predict(query)
        self.assertEqual(memory.get_last_prompt_info()['prompt_text'], base.get_last_prompt_info()['prompt_text'])
        _, metadata = memory.predict('The device is cyan and has cold light.')
        self.assertEqual(metadata['alignment_cases'], [0])
        self.assertIn('not a claim that a fact is absent', memory.get_last_prompt_info()['prompt_text'])
        self.assertEqual(memory._alignment_ledger(query + ' new', [0], 0), ('', []))


class FacetTests(unittest.TestCase):
    def test_global_assignment_resolves_competing_witnesses(self):
        self.assertEqual(FacetAssignmentMemory._assignment([[.9, .8], [.85, .01]]), [(0, 1), (1, 0)])
        self.assertEqual(FacetAssignmentMemory._assignment([[0, 0], [0, 0]]), [])
        self.assertEqual(FacetAssignmentMemory._assignment([[], []]), [])

    def test_assignment_matches_brute_force_optimum(self):
        rng = random.Random(8)
        for _ in range(12):
            weights = [[rng.random() for _ in range(5)] for _ in range(3)]
            optimum = max(sum(weights[i][p] for i, p in enumerate(cols))
                          for cols in itertools.permutations(range(5), 3))
            pairs = FacetAssignmentMemory._assignment(weights)
            self.assertAlmostEqual(sum(weights[i][p] for i, p in pairs), optimum)
            self.assertEqual(len({p for _, p in pairs}), len(pairs))

    def test_single_facet_duplicates_and_unknown_query_back_off_exactly(self):
        memory = FacetAssignmentMemory(lambda _: '{}')
        memory.learn_from_batch(examples())
        for query in ['amber warm', 'amber warm. amber warm.', '987654321']:
            scores = memory._get_index().scores(query)
            self.assertEqual(memory._rank(query, scores), memory._metric_rank(query, scores))

    def test_matching_changes_multi_facet_retrieval_without_derived_solver_evidence(self):
        memory = FacetAssignmentMemory(lambda _: '{"final_answer":"ok"}')
        memory.learn_from_batch(examples())
        query = 'The amber device has warm bright light. The cyan device has cold dim light.'
        base = memory._metric_rank(query, memory._get_index().scores(query))
        weights, candidates = memory._facet_weights(query, base)
        self.assertEqual(len(weights), 2)
        self.assertEqual(len(candidates), 30)
        pairs = memory._assignment(weights)
        self.assertEqual(len(pairs), 2)
        memory.predict(query)
        prompt = memory.get_last_prompt_info()['prompt_text']
        self.assertNotIn('assignment', prompt)
        self.assertNotIn('facet', prompt)


class HierarchyTests(unittest.TestCase):
    def test_splits_pay_the_description_cost_and_leave_independent_sources(self):
        memory = MdlHierarchyMemory(lambda _: '{}')
        memory.learn_from_batch(examples())
        tree = memory._get_tree()
        self.assertIn('term', tree)

        def check(node):
            if 'term' in node:
                self.assertGreater(node['gain'], node['penalty'])
                return check(node['yes']) + check(node['no'])
            self.assertGreaterEqual(len({example_text(memory.examples[p]) for p in node['positions']}), 2)
            return node['positions']

        self.assertEqual(sorted(check(tree)), list(range(32)))

    def test_duplicate_sources_cannot_manufacture_split_evidence(self):
        memory = MdlHierarchyMemory(lambda _: '{}')
        memory.learn_from_batch([row('amber one', 'warm'), row('cyan two', 'cool')])
        originals = memory.examples
        memory.set_state(json.dumps({'examples': originals * 20}))
        self.assertNotIn('term', memory._get_tree())

    def test_all_absence_path_does_not_promote_a_leaf(self):
        memory = MdlHierarchyMemory(lambda _: '{}')
        memory.learn_from_batch(examples())
        positions, path = memory._route('987654321')
        self.assertTrue(path)
        self.assertFalse(any(present for _, present in path))
        self.assertEqual(positions, [])
        scores = memory._get_index().scores('987654321')
        self.assertEqual(memory._rank('987654321', scores), memory._metric_rank('987654321', scores))

    def test_hierarchy_is_rebuilt_after_learning_and_never_becomes_solver_evidence(self):
        memory = MdlHierarchyMemory(lambda _: '{"final_answer":"ok"}')
        memory.learn_from_batch(examples())
        before = memory._get_tree()
        memory.learn_from_batch([row('novel independent source', 'novel')])
        self.assertIsNone(memory._tree)
        self.assertIsNot(memory._get_tree(), before)
        memory.predict('amber warm light')
        prompt = memory.get_last_prompt_info()['prompt_text']
        self.assertNotIn('hierarchy', prompt)
        self.assertNotIn('penalty', prompt)


if __name__ == '__main__':
    unittest.main()
