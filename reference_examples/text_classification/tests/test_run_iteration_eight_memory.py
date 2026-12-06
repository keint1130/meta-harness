"""Offline invariants for supervised retrieval, allocation, and listwise ranking."""

import itertools
import json
import math
import unittest
from concurrent.futures import ThreadPoolExecutor

from text_classification.agents.ridge_factor_memory import RidgeFactorMemory
from text_classification.agents.resolution_knapsack_memory import ResolutionKnapsackMemory, _allocate, UNIT
from text_classification.agents.semantic_rank_memory import SemanticRankMemory, _permutation
from text_classification.inner_loop import load_memory_system
from text_classification.memory_features import dot, example_text, feature_counts


SYSTEMS = (RidgeFactorMemory, ResolutionKnapsackMemory, SemanticRankMemory)


def record(text, target):
    return {'input': 'Instructions\n' + text + '\nEnd', 'ground_truth': target,
            'prediction': 'untrusted_prediction', 'was_correct': False,
            'metadata': {'raw_question': text}}


def training():
    return [record('orchard apple ripe. ' + 'orchard qualifying details. ' * 20, 'red;blue'),
            record('orchard apple green. orchard other details.', 'red;blue'),
            record('ocean wave current. ' + 'ocean qualifying conditions. ' * 20, 'red'),
            record('ocean wave tide. ocean other conditions.', 'red;green'),
            record('meadow grass growing. meadow conditions.', 'green')]


def panel_ids(prompt):
    panel = prompt.split('Memory panel:\n', 1)[1].split('\n\nCurrent problem:', 1)[0]
    return [json.loads(item)['id'] for item in panel.split('\n\n')]


def stub(prompt):
    if 'This is retrieval only:' in prompt:
        return json.dumps({'ranked_ids': panel_ids(prompt)[::-1]})
    return '```json\n{"final_answer":"ok"}\n```'


class IterationEightTests(unittest.TestCase):
    def test_discovery_cold_start_and_extraction(self):
        for cls in SYSTEMS:
            calls = []
            memory = load_memory_system(cls.__module__.rsplit('.', 1)[-1],
                                        lambda prompt: calls.append(prompt) or stub(prompt))
            self.assertIs(type(memory), cls)
            state = memory.get_state()
            answer, meta = memory.predict('unseen complete input')
            self.assertEqual(answer, 'ok')
            self.assertEqual(meta['llm_calls'], 1)
            self.assertEqual(len(calls), 1)
            self.assertEqual(memory.get_context_length(), 0)
            self.assertEqual(memory.get_state(), state)

    def test_incremental_learning_restore_dedup_and_thread_local_tracking(self):
        queries = ['orchard apple ripe', 'ocean wave current', 'meadow grass growing']
        for cls in SYSTEMS:
            with self.subTest(system=cls.__name__):
                calls = []
                memory = cls(lambda prompt: calls.append(prompt) or stub(prompt))
                for row in training():
                    memory.learn_from_batch([row])
                    memory._context('orchard apple')
                self.assertEqual(calls, [])
                state = memory.get_state()
                memory.learn_from_batch(training())
                self.assertEqual(memory.get_state(), state)
                clone = cls(stub)
                clone.set_state(state)
                self.assertEqual(memory._context(queries[0]), clone._context(queries[0]))
                def predict(query):
                    answer, meta = clone.predict(query)
                    return answer, meta, clone.get_context_length(), clone.get_last_prompt_info()
                with ThreadPoolExecutor(max_workers=3) as pool:
                    results = list(pool.map(predict, queries))
                for query, (answer, meta, length, info) in zip(queries, results):
                    self.assertEqual(answer, 'ok')
                    self.assertEqual(length, meta['memory_context_chars'])
                    self.assertLessEqual(length, 30000)
                    self.assertIn('Problem:\n' + query, info['prompt_text'])
                    self.assertNotIn('untrusted_prediction', info['prompt_text'])
                    if cls is SemanticRankMemory:
                        self.assertEqual(meta['ranking_status'], 'accepted')
                        self.assertEqual(meta['llm_calls'], 2)
                self.assertEqual(clone.get_state(), state)
                clone.set_state('{"examples":[]}')
                self.assertEqual(clone._context('orchard')[0], '')

    def test_ridge_satisfies_supervised_normal_equations_with_duplicate_sources(self):
        memory = RidgeFactorMemory(stub)
        memory.learn_from_batch(training() + [record(training()[0]['metadata']['raw_question'], 'blue')])
        cards, index = memory._ensure_cards()
        for i, source in enumerate(memory.examples):
            for c, card in enumerate(cards):
                reconstructed = sum((dot(index.vectors[i], index.vectors[j]) + float(i == j)) * row[c]
                                    for j, row in enumerate(memory._dual))
                expected = float(card['target'] in memory._bundles[source['target']])
                self.assertAlmostEqual(reconstructed, expected, places=9)
        q = index.vector(feature_counts('orchard apple ripe'))
        self.assertTrue(all(math.isfinite(x) for x in memory._scores(q, index)))
        prior = memory._dual
        memory.learn_from_batch([record('novel meadow setting', 'yellow')])
        memory._ensure_cards()
        self.assertIsNot(prior, memory._dual)
        self.assertEqual(len(memory._dual), 7)

    def test_allocator_matches_exhaustive_quantized_optimum(self):
        options = [[('short0', 64, 10.0), ('long0', 96, 11.0)],
                   [('short1', 64, 10.0), ('long1', 128, 13.0)],
                   [('small2', 35, 3.0), ('large2', 100, 8.0)]]
        for budget in (0, 31, 96, 128, 200, 320):
            selected, utility = _allocate(options, budget)
            best = 0.0
            for choices in itertools.product((-1, 0, 1), repeat=3):
                weight = sum(math.ceil(options[s][c][1] / UNIT) for s, c in enumerate(choices) if c >= 0)
                if weight <= budget // UNIT:
                    best = max(best, sum(options[s][c][2] for s, c in enumerate(choices) if c >= 0))
            self.assertAlmostEqual(utility, best)
            self.assertLessEqual(sum(options[s][c][1] for s, c in selected), budget)
            self.assertEqual(len({s for s, _ in selected}), len(selected))
        self.assertEqual(_allocate(options[:2], 128)[0], [(0, 0), (1, 0)])

    def test_allocation_quotes_are_contiguous_and_bound_to_complete_targets(self):
        memory = ResolutionKnapsackMemory(stub)
        memory.learn_from_batch(training())
        cards, index = memory._ensure_cards()
        ranked = list(range(len(cards)))
        options = memory._options(cards, index, ranked, index.vector(feature_counts('orchard details')))
        for i, choices in enumerate(options):
            card = cards[i]
            source = example_text(memory.examples[card['source']])
            for rendered, cost, utility in choices:
                quote = rendered.split('Verbatim source quotation: ', 1)[1]
                self.assertIn(quote, source)
                self.assertIn(json.dumps(memory.examples[card['source']]['target']), rendered)
                self.assertIn(card['target'], memory._bundles[card['source_bundle']])
                self.assertEqual(cost, len(rendered) + 2)
        context, _, selected, allocations = memory._context('orchard details')
        self.assertTrue(selected)
        self.assertEqual(selected, [a['card'] for a in allocations])
        self.assertLessEqual(len(context), 30000)

    def test_permutation_rejects_omission_duplicate_boolean_and_unknown_ids(self):
        self.assertEqual(_permutation('```json\n{"ranked_ids":[2,0,1]}\n```', [0, 1, 2]), [2, 0, 1])
        for ids in ([0, 1], [0, 1, 1], [0, 1, 9], [False, 1, 2], ['0', 1, 2], None):
            self.assertIsNone(_permutation(json.dumps({'ranked_ids': ids}), [0, 1, 2]))
        self.assertIsNone(_permutation('malformed', [0, 1, 2]))

    def test_reranking_changes_order_without_dropping_candidates_or_drafting_answer(self):
        calls = []
        memory = SemanticRankMemory(lambda prompt: calls.append(prompt) or stub(prompt))
        memory.learn_from_batch(training())
        _, ids, original = memory._panel('orchard')
        answer, meta = memory.predict('orchard')
        self.assertEqual(answer, 'ok')
        self.assertEqual(meta['card_indices'], ids[::-1] + [i for i in original if i not in ids])
        self.assertIn('do not draft the task answer', calls[0])
        self.assertNotIn('final_answer', calls[0])
        self.assertEqual(meta['total_prompt_chars'], sum(map(len, calls)))
        self.assertLessEqual(meta['ranking_context_chars'], 12000)

    def test_reranker_failure_and_invalid_response_fall_back_to_full_original_order(self):
        for mode in ('invalid', 'exception'):
            calls = []
            def responder(prompt):
                calls.append(prompt)
                if 'This is retrieval only:' in prompt:
                    if mode == 'exception':
                        raise RuntimeError('optional ranker failed')
                    return '{"ranked_ids":[0]}'
                return stub(prompt)
            memory = SemanticRankMemory(responder)
            memory.learn_from_batch(training())
            original = memory._context('orchard')[2]
            answer, meta = memory.predict('orchard')
            self.assertEqual(answer, 'ok')
            self.assertEqual(meta['card_indices'], original)
            self.assertNotEqual(meta['ranking_status'], 'accepted')
            self.assertEqual(len(calls), 2)

    def test_memory_caps_and_oversized_targets(self):
        for cls in SYSTEMS:
            memory = cls(stub)
            memory.learn_from_batch(training() + [record('extended source. ' * 1000, 'z' * 40000)])
            answer, meta = memory.predict('extended source. orchard apple.')
            self.assertEqual(answer, 'ok')
            self.assertLessEqual(meta['memory_context_chars'], 30000)
            self.assertNotIn('z' * 40000, memory.get_last_prompt_info()['prompt_text'])


if __name__ == '__main__':
    unittest.main()
