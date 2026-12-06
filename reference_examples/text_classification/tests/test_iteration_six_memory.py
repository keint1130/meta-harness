import json
import unittest
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from text_classification.agents.contrastive_metric_memory import ContrastiveMetricMemory
from text_classification.agents.metric_window_memory import MetricWindowMemory
from text_classification.agents.role_structure_memory import RoleStructureMemory
from text_classification.agents.trust_region_memory import TrustRegionMemory
from text_classification.inner_loop import load_memory_system
from text_classification.memory_features import dot, example_text, query_text


SYSTEMS = (MetricWindowMemory, TrustRegionMemory, RoleStructureMemory)
NAMES = ('metric_window_memory', 'trust_region_memory', 'role_structure_memory')


def row(source, target, mistake=None):
    return {
        'input': f'Instruction prefix\n{source}\nInstruction suffix',
        'ground_truth': target,
        'prediction': mistake or '',
        'was_correct': mistake is None,
        'metadata': {'raw_question': source},
    }


def examples():
    return [
        row('amber warm amber', 'alpha'), row('amber hot amber', 'alpha'),
        row('violet cold violet', 'beta'), row('violet cool violet', 'beta'),
        row('green mild green', 'gamma'), row('green calm green', 'gamma'),
        row('amber shared warm', 'alpha'), row('violet shared cool', 'beta'),
    ]


class CandidateContractTests(unittest.TestCase):
    def test_cold_start_single_tracked_call_and_no_state_change(self):
        for system in SYSTEMS:
            with self.subTest(system=system.__name__):
                calls = []
                memory = system(lambda prompt: calls.append(prompt) or '```json\n{"final_answer":"ok"}\n```')
                before = memory.get_state()
                answer, metadata = memory.predict('unseen question')
                self.assertEqual(answer, 'ok')
                self.assertEqual(len(calls), 1)
                self.assertEqual(metadata['memory_context_chars'], 0)
                self.assertEqual(metadata['num_examples'], 0)
                self.assertEqual(memory.get_state(), before)
                self.assertEqual(memory.get_last_prompt_info()['prompt_text'], calls[0])

    def test_verified_storage_deduplication_and_wrapper_removal(self):
        for system in SYSTEMS:
            with self.subTest(system=system.__name__):
                calls = []
                memory = system(lambda prompt: calls.append(prompt) or '{}')
                batch = [row('literal raw facts', 'verified', 'wrong')]
                memory.learn_from_batch(batch + batch)
                self.assertEqual(calls, [])
                self.assertEqual(len(memory.examples), 1)
                self.assertEqual(memory.examples[0]['target'], 'verified')
                self.assertEqual(memory.examples[0]['mistake'], 'wrong')
                self.assertEqual(query_text(batch[0]['input'], memory.examples), 'literal raw facts')
                context, selected = memory._context('literal raw facts')
                self.assertEqual(selected, [0])
                self.assertNotIn('Instruction prefix', context)

    def test_json_round_trip_and_prediction_is_read_only(self):
        for system in SYSTEMS:
            with self.subTest(system=system.__name__):
                memory = system(lambda prompt: '{"final_answer":"ok"}')
                memory.learn_from_batch(examples())
                state = memory.get_state()
                clone = system(lambda prompt: '{"final_answer":"ok"}')
                clone.set_state(state)
                self.assertEqual(clone.get_state(), state)
                self.assertEqual(clone._context('amber warm amber'), memory._context('amber warm amber'))
                clone.predict('amber warm amber')
                self.assertEqual(clone.get_state(), state)
                self.assertEqual(set(json.loads(state)), {'examples'})

    def test_new_evidence_invalidates_all_derived_caches(self):
        for system in SYSTEMS:
            with self.subTest(system=system.__name__):
                memory = system(lambda prompt: '{}')
                memory.learn_from_batch(examples())
                memory._context('amber warm amber')
                memory.learn_from_batch([row('new new evidence', 'delta')])
                fresh = system(lambda prompt: '{}')
                fresh.set_state(memory.get_state())
                self.assertEqual(memory._context('new new evidence'), fresh._context('new new evidence'))
                memory.set_state(json.dumps({'examples': []}))
                self.assertEqual(memory._context('new new evidence'), ('', []))

    def test_context_budget_skips_oversized_sources_and_keeps_small_cases(self):
        for system in SYSTEMS:
            with self.subTest(system=system.__name__):
                memory = system(lambda prompt: '{"final_answer":"ok"}')
                memory.learn_from_batch([row('common ' + 'x' * 35000, 'big'), row('common small', 'small')])
                answer, metadata = memory.predict('common')
                self.assertEqual(answer, 'ok')
                self.assertLessEqual(metadata['memory_context_chars'], 30000)
                self.assertEqual(memory.get_context_length(), metadata['memory_context_chars'])
                self.assertIn('Verified answer: small', memory.get_last_prompt_info()['prompt_text'])

    def test_two_raw_anchors_and_unique_ranking_survive(self):
        for system in SYSTEMS:
            with self.subTest(system=system.__name__):
                memory = system(lambda prompt: '{}')
                memory.learn_from_batch(examples())
                scores = memory._get_index().scores('amber warm amber')
                raw = sorted(range(len(scores)), key=lambda position: (-scores[position], position))
                ranked = memory._rank('amber warm amber', scores)
                self.assertEqual(ranked[:2], raw[:2])
                self.assertEqual(set(ranked), set(raw))
                self.assertEqual(len(ranked), len(set(ranked)))

    def test_parallel_predictions_and_thread_local_prompt_tracking(self):
        for system in SYSTEMS:
            with self.subTest(system=system.__name__):
                calls = []
                memory = system(lambda prompt: calls.append(prompt) or '{"final_answer":"ok"}')
                memory.learn_from_batch(examples())

                def predict(query):
                    answer, metadata = memory.predict(query)
                    return answer, metadata, memory.get_last_prompt_info()['prompt_text']

                queries = ['amber warm amber', 'violet cold violet'] * 4
                with ThreadPoolExecutor(max_workers=4) as executor:
                    results = list(executor.map(predict, queries))
                self.assertEqual(len(calls), len(queries))
                for query, (answer, metadata, prompt) in zip(queries, results):
                    self.assertEqual(answer, 'ok')
                    self.assertIn(f'Problem:\n{query}\n', prompt)
                    self.assertLessEqual(metadata['memory_context_chars'], 30000)

    def test_auto_discovery_returns_the_candidate_not_an_imported_base(self):
        for name, system in zip(NAMES, SYSTEMS):
            with self.subTest(system=name):
                self.assertIsInstance(load_memory_system(name, lambda prompt: '{}'), system)


class MetricWindowTests(unittest.TestCase):
    def test_short_input_prompt_is_identical_to_metric_base(self):
        memory = MetricWindowMemory(lambda prompt: '{"final_answer":"ok"}')
        base = ContrastiveMetricMemory(lambda prompt: '{"final_answer":"ok"}')
        memory.learn_from_batch(examples())
        base.set_state(memory.get_state())
        query = 'amber warm amber'
        self.assertEqual(memory._context(query), base._context(query))
        memory.predict(query)
        answer, metadata = memory.predict(query)
        base.predict(query)
        self.assertEqual(answer, 'ok')
        self.assertEqual(metadata['excerpted_examples'], [])
        self.assertEqual(memory.get_last_prompt_info()['prompt_text'], base.get_last_prompt_info()['prompt_text'])

    def test_long_input_excerpts_have_exact_offsets_and_complete_answers(self):
        source = ''.join(f'Background segment {position}: ' + 'ordinary surrounding details ' * 6 + '.\n'
                         for position in range(16))
        source += 'Distinctive amber anchor.\n' + 'Closing contextual details.\n' * 20
        memory = MetricWindowMemory(lambda prompt: '{"final_answer":"ok"}')
        memory.learn_from_batch([row(source, 'alpha;beta', 'wrong')])
        scores = memory._get_passage_index().scores('Distinctive amber anchor')
        rendered = memory._case(0, scores)
        self.assertLess(len(rendered), len(memory._case(0)))
        for start, end in memory._windows(0, scores):
            self.assertIn(f'Source characters [{start}:{end}]: {source[start:end]}', rendered)
        self.assertIn('Verified answer: alpha;beta', rendered)
        self.assertIn('Previously incorrect answer: wrong', rendered)
        answer, metadata = memory.predict('Distinctive amber anchor')
        self.assertEqual(answer, 'ok')
        self.assertEqual(metadata['excerpted_examples'], [0])
        self.assertIn('Omitted spans are unknown', memory.get_last_prompt_info()['prompt_text'])

    def test_zero_overlap_preserves_the_entire_source(self):
        memory = MetricWindowMemory(lambda prompt: '{}')
        memory.learn_from_batch([row('ordinary text.\n' * 150, 'alpha')])
        scores = memory._get_passage_index().scores('ΩЖ')
        self.assertFalse(any(scores))
        self.assertEqual(memory._case(0, scores), memory._case(0))

    def test_offset_overhead_cannot_expand_a_case(self):
        memory = MetricWindowMemory(lambda prompt: '{}')
        memory.learn_from_batch([row('source ' * 200, 'alpha')])
        source = example_text(memory.examples[0])
        memory._windows = lambda position, scores: [(0, len(source) - 1)]
        self.assertEqual(memory._case(0, [1.0]), memory._case(0))

    def test_unicode_spans_are_valid_python_character_offsets(self):
        source = '起点。' + '語句' * 250 + '！\n' + 'end.'
        spans = MetricWindowMemory._split_spans(source)
        self.assertTrue(spans)
        self.assertTrue(all(0 <= start < end <= len(source) for start, end in spans))
        self.assertTrue(all(end - start <= 400 for start, end in spans))
        self.assertTrue(all(left[1] <= right[0] for left, right in zip(spans, spans[1:])))


class TrustRegionTests(unittest.TestCase):
    def test_leave_one_out_radii_match_independent_computation(self):
        memory = TrustRegionMemory(lambda prompt: '{}')
        memory.learn_from_batch(examples())
        regions = memory._get_regions()
        self.assertTrue(regions)
        vectors = [memory._metric_vector(counts) for counts in memory._get_index().counts]
        schema = memory._get_schema()
        components = [set(schema['parts'][example['target']]) for example in memory.examples]
        for position, radius in regions.items():
            positive = [dot(vectors[position], stored) for other, stored in enumerate(vectors)
                        if other != position and components[position] & components[other]]
            negative = [dot(vectors[position], stored) for other, stored in enumerate(vectors)
                        if not components[position] & components[other]]
            self.assertGreater(max(positive), max(negative))
            self.assertAlmostEqual(radius, 1 - (max(positive) + max(negative)) / 2)

    def test_no_positive_witnesses_or_no_counterclass_means_backoff(self):
        for batch in ([row('amber warm', 'alpha'), row('violet cold', 'beta')],
                      [row('amber warm', 'alpha'), row('amber hot', 'alpha')]):
            memory = TrustRegionMemory(lambda prompt: '{}')
            memory.learn_from_batch(batch)
            self.assertEqual(memory._get_regions(), {})
            scores = memory._get_index().scores('amber')
            self.assertEqual(memory._rank('amber', scores), memory._base_rank('amber', scores))

    def test_literal_contradiction_blocks_a_region(self):
        memory = TrustRegionMemory(lambda prompt: '{}')
        memory.learn_from_batch([row('same literal', 'alpha'), row('same literal', 'beta'),
                                 row('same literal related', 'alpha')])
        self.assertNotIn(0, memory._get_regions())
        self.assertNotIn(1, memory._get_regions())

    def test_query_admission_requires_two_distinct_source_witnesses(self):
        memory = TrustRegionMemory(lambda prompt: '{}')
        memory.learn_from_batch([row('first source', 'alpha'), row('second source', 'beta'),
                                 row('third source', 'alpha')])
        memory._metric_vector = lambda counts: {'axis': 1.0}
        memory._metric_vectors = [{'axis': 1.0}] * 3
        memory._regions = {0: 0.2, 1: 0.2, 2: 0.2}
        self.assertEqual(memory._admitted('query', [0, 1, 2]), [0, 2])
        memory.examples[2]['input'] = memory.examples[0]['input']
        memory.examples[2]['raw_question'] = memory.examples[0]['raw_question']
        self.assertEqual(memory._admitted('query', [0, 1, 2]), [])

    def test_uncorroborated_or_outside_queries_do_not_drop_cases(self):
        memory = TrustRegionMemory(lambda prompt: '{}')
        memory.learn_from_batch(examples())
        scores = memory._get_index().scores('ΩЖ')
        self.assertEqual(memory._admitted('ΩЖ', list(range(len(memory.examples)))), [])
        self.assertEqual(memory._rank('ΩЖ', scores), memory._base_rank('ΩЖ', scores))


class RoleStructureTests(unittest.TestCase):
    def test_alpha_equivalence_preserves_repetition_not_symbol_spelling(self):
        counts = RoleStructureMemory._structure_counts
        self.assertTrue(counts('oak + oak'))
        self.assertEqual(counts('oak + oak'), counts('pine + pine'))
        self.assertNotEqual(counts('oak + oak'), counts('oak + birch'))
        self.assertEqual(counts('12 + 12'), counts('83 + 83'))
        self.assertNotIn('opaqueidentifier', str(counts('opaqueidentifier + opaqueidentifier')))

    def test_punctuation_case_and_unicode_normalization(self):
        counts = RoleStructureMemory._structure_counts
        self.assertNotEqual(counts('oak + oak'), counts('oak * oak'))
        self.assertNotEqual(counts('A + A'), counts('a + a'))
        self.assertEqual(counts('Ａ + Ａ'), counts('A + A'))
        self.assertEqual(counts('甲 + 甲'), counts('乙 + 乙'))

    def test_absent_recurrence_or_unseen_shapes_back_off_exactly(self):
        memory = RoleStructureMemory(lambda prompt: '{}')
        memory.learn_from_batch(examples())
        for query in ('plain different words', 'Ж†Ж'):
            scores = memory._get_index().scores(query)
            self.assertEqual(memory._rank(query, scores), memory._base_rank(query, scores))
        self.assertEqual(memory._structure_counts('plain different words'), Counter())

    def test_structure_index_depends_only_on_sources(self):
        first = RoleStructureMemory(lambda prompt: '{}')
        second = RoleStructureMemory(lambda prompt: '{}')
        first.learn_from_batch([row('oak + oak', 'alpha'), row('oak * oak', 'beta')])
        second.learn_from_batch([row('oak + oak', 'other'), row('oak * oak', 'answers')])
        self.assertEqual(first._get_structure_index(), second._get_structure_index())

    def test_fusion_requires_both_channels_and_keeps_raw_anchors(self):
        memory = RoleStructureMemory(lambda prompt: '{}')
        memory.learn_from_batch(examples())
        memory._metric = {}
        memory._metric_vector = lambda counts: {'axis': 1.0}
        memory._metric_vectors = [{'axis': 1.0}, {'axis': 1.0}, {}, {'axis': 0.5},
                                  {'axis': 0.9}, {}, {}, {}]
        memory._structure_counts = lambda text: Counter({'repeat': 1})
        memory._structure_index = ({'repeat': 1.0}, [{'repeat': 0.1}, {'repeat': 0.1},
                                  {'repeat': 1.0}, {'repeat': 0.8}, {'repeat': 0.9}, {}, {}, {}])
        ranking = memory._rank('query', [8, 7, 6, 5, 4, 3, 2, 1])
        self.assertEqual(ranking[:4], [0, 1, 4, 3])
        self.assertGreater(ranking.index(2), ranking.index(3))

    def test_solver_sees_exact_sources_not_structural_aliases(self):
        memory = RoleStructureMemory(lambda prompt: '{"final_answer":"ok"}')
        memory.learn_from_batch([row('oak + oak', 'complete verified answer')])
        memory.predict('pine + pine')
        prompt = memory.get_last_prompt_info()['prompt_text']
        self.assertIn('Input: oak + oak', prompt)
        self.assertIn('Verified answer: complete verified answer', prompt)
        self.assertNotIn('literal', prompt)


if __name__ == '__main__':
    unittest.main()
