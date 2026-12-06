import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from text_classification.agents.answer_bundle_memory import AnswerBundleMemory
from text_classification.agents.associative_bridge_memory import AssociativeBridgeMemory
from text_classification.agents.crossfit_router_memory import CrossfitRouterMemory
from text_classification.agents.metric_window_memory import MetricWindowMemory
from text_classification.inner_loop import load_memory_system
from text_classification.memory_features import example_text, query_text


SYSTEMS = (AnswerBundleMemory, CrossfitRouterMemory, AssociativeBridgeMemory)
NAMES = ('answer_bundle_memory', 'crossfit_router_memory', 'associative_bridge_memory')


def row(source, target, mistake=None):
    return {'input': f'Instructions\n{source}\nEnd instructions', 'ground_truth': target,
            'prediction': mistake or '', 'was_correct': mistake is None,
            'metadata': {'raw_question': source}}


def examples():
    return [row('scarlet fire', 'warm'), row('scarlet heat', 'warm'),
            row('crimson fire', 'warm'), row('crimson heat', 'warm'),
            row('azure ice', 'cool'), row('azure snow', 'cool'),
            row('cyan ice', 'cool'), row('cyan snow', 'cool')]


class CandidateContracts(unittest.TestCase):
    def test_discovery_cold_start_and_tracked_extraction(self):
        for name, cls in zip(NAMES, SYSTEMS):
            with self.subTest(name=name):
                calls = []
                memory = load_memory_system(name, lambda prompt: calls.append(prompt) or
                                            '```json\n{"final_answer":"answer"}\n```')
                self.assertIsInstance(memory, cls)
                state = memory.get_state()
                answer, meta = memory.predict('cold start problem')
                self.assertEqual(answer, 'answer')
                self.assertEqual(meta['memory_context_chars'], 0)
                self.assertEqual(meta['retrieved_examples'], [])
                self.assertEqual(len(calls), 1)
                self.assertEqual(memory.get_last_prompt_info()['prompt_text'], calls[0])
                self.assertEqual(memory.get_state(), state)

    def test_verified_only_learning_and_cache_invalidation(self):
        for cls in SYSTEMS:
            with self.subTest(cls=cls.__name__):
                calls = []
                memory = cls(lambda prompt: calls.append(prompt) or '{}')
                memory.learn_from_batch(examples() + [row('actual source', 'truth', 'wrong')])
                memory._context('scarlet')
                self.assertEqual(calls, [])
                memory.learn_from_batch([row('actual source', 'truth', 'wrong')])
                self.assertEqual(len(memory.examples), 9)
                self.assertEqual(memory.examples[-1]['target'], 'truth')
                self.assertEqual(memory.examples[-1]['mistake'], 'wrong')
                memory.learn_from_batch([row('new evidence', 'novel')])
                clone = cls(lambda _: '{}')
                clone.set_state(memory.get_state())
                self.assertEqual(memory._context('new evidence'), clone._context('new evidence'))
                memory.set_state('{"examples":[]}')
                self.assertEqual(memory._context('scarlet'), ('', []))

    def test_state_roundtrip_is_reproducible_and_predict_is_read_only(self):
        for cls in SYSTEMS:
            with self.subTest(cls=cls.__name__):
                memory = cls(lambda _: '{"final_answer":"ok"}')
                memory.learn_from_batch(examples())
                state = memory.get_state()
                clone = cls(lambda _: '{"final_answer":"ok"}')
                clone.set_state(state)
                self.assertEqual(clone._context('scarlet'), memory._context('scarlet'))
                clone.predict('scarlet')
                self.assertEqual(clone.get_state(), state)
                self.assertEqual(set(json.loads(state)), {'examples'})

    def test_complete_ranking_raw_anchors_and_wrapper_removal(self):
        for cls in SYSTEMS:
            with self.subTest(cls=cls.__name__):
                memory = cls(lambda _: '{}')
                memory.learn_from_batch(examples())
                self.assertEqual(query_text('Instructions\nscarlet\nEnd instructions', memory.examples), 'scarlet')
                scores = memory._get_index().scores('scarlet')
                raw = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
                ranked = memory._rank('scarlet', scores)
                self.assertEqual(ranked[:2], raw[:2])
                self.assertEqual(sorted(ranked), list(range(len(memory.examples))))
                context, _ = memory._context('scarlet')
                self.assertNotIn('Instructions', context)

    def test_budget_skips_oversized_sources_without_losing_small_source(self):
        for cls in SYSTEMS:
            with self.subTest(cls=cls.__name__):
                memory = cls(lambda _: '{"final_answer":"ok"}')
                memory.learn_from_batch([row('common ' + 'x' * 35000, 'huge'), row('common small', 'small')])
                _, meta = memory.predict('common')
                self.assertLessEqual(meta['memory_context_chars'], 30000)
                self.assertEqual(memory.get_context_length(), meta['memory_context_chars'])
                self.assertIn('Verified answer: small', memory.get_last_prompt_info()['prompt_text'])

    def test_parallel_predictions_preserve_prompt_and_state(self):
        for cls in SYSTEMS:
            with self.subTest(cls=cls.__name__):
                memory = cls(lambda _: '{"final_answer":"ok"}')
                memory.learn_from_batch(examples())
                state = memory.get_state()

                def predict(query):
                    answer, meta = memory.predict(query)
                    return answer, meta, memory.get_last_prompt_info()['prompt_text']

                queries = ['scarlet', 'azure', 'cyan', 'crimson']
                with ThreadPoolExecutor(max_workers=4) as pool:
                    results = list(pool.map(predict, queries))
                for query, (answer, meta, prompt) in zip(queries, results):
                    self.assertEqual(answer, 'ok')
                    self.assertIn(f'Problem:\n{query}\n', prompt)
                    self.assertLessEqual(meta['memory_context_chars'], 30000)
                self.assertEqual(state, memory.get_state())


class AnswerBundleTests(unittest.TestCase):
    def test_shared_answer_has_all_exact_sources_and_mistakes_once(self):
        memory = AnswerBundleMemory(lambda _: '{}')
        memory.learn_from_batch([row('one exact source', 'complete target', 'bad answer'),
                                 row('two exact source', 'complete target')])
        passages = memory._get_passage_index().scores('exact source')
        context, bundles = memory._bundle_cases([0, 1], passages)
        self.assertEqual(bundles, [[0, 1]])
        self.assertEqual(context.count('complete target'), 1)
        self.assertEqual(context.count('bad answer'), 1)
        self.assertIn('Input: one exact source', context)
        self.assertIn('Input: two exact source', context)

    def test_source_that_contains_answer_marker_is_not_truncated(self):
        memory = AnswerBundleMemory(lambda _: '{}')
        source = 'literal\nVerified answer: target\nend of source'
        memory.learn_from_batch([row(source, 'target'), row('second source', 'target')])
        passages = memory._get_passage_index().scores('source')
        context, _ = memory._bundle_cases([0, 1], passages)
        self.assertIn(source, context)

    def test_unique_answers_keep_exact_base_prompt(self):
        memory = AnswerBundleMemory(lambda _: '{}')
        base = MetricWindowMemory(lambda _: '{}')
        memory.learn_from_batch([row('one', 'first'), row('two', 'second')])
        base.set_state(memory.get_state())
        memory.predict('one')
        base.predict('one')
        self.assertEqual(memory.get_last_prompt_info()['prompt_text'], base.get_last_prompt_info()['prompt_text'])

    def test_compound_targets_are_grouped_only_when_completely_equal(self):
        memory = AnswerBundleMemory(lambda _: '{}')
        memory.learn_from_batch([row('one', 'a;b'), row('two', 'a;c'), row('three', 'a;b')])
        passages = memory._get_passage_index().scores('one')
        context, bundles = memory._bundle_cases([0, 1, 2], passages)
        self.assertEqual(bundles, [[0, 2]])
        self.assertIn('Verified answer: a;c', context)
        self.assertIn('Verified answer for cases [0, 2]: a;b', context)


class CrossfitRouterTests(unittest.TestCase):
    def test_all_copies_are_hidden_from_their_audit_fit(self):
        memory = CrossfitRouterMemory(lambda _: '{}')
        memory.learn_from_batch(examples() + [row('scarlet fire', 'conflicting truth')])
        original = CrossfitRouterMemory._metric_rank
        calls = []

        def checked(audit, query, scores):
            fit = [example_text(e) for e in audit.examples]
            self.assertNotIn(query, fit)
            self.assertTrue(all(memory._fold(text) != memory._fold(query) for text in fit))
            calls.append(query)
            return original(audit, query, scores)

        with patch.object(CrossfitRouterMemory, '_metric_rank', checked):
            records = memory._get_calibration()
        self.assertEqual(len(calls), 9)
        self.assertEqual(len(records), 8)
        self.assertEqual(len({example_text(memory.examples[i]) for i, _ in records}), 8)

    def test_local_signed_regret_requires_two_distinct_positive_sources(self):
        memory = CrossfitRouterMemory(lambda _: '{}')
        memory.learn_from_batch(examples())
        memory._calibration = [(0, 1.0)]
        self.assertFalse(memory._prefer_raw([1] * 8))
        memory._calibration = [(0, 1.0), (1, 0.5), (2, -2.0)]
        self.assertFalse(memory._prefer_raw([1] * 8))
        self.assertTrue(memory._prefer_raw([1, 1, 0.1, 0, 0, 0, 0, 0]))
        self.assertFalse(memory._prefer_raw([0] * 8))

    def test_audit_utility_uses_rank_and_available_components_only(self):
        memory = CrossfitRouterMemory(lambda _: '{}')
        memory.learn_from_batch([row('one', 'a'), row('two', 'b')])
        self.assertEqual(memory._utility([0, 1], 'a'), 1.0)
        self.assertEqual(memory._utility([1, 0], 'a'), 0.5)
        self.assertEqual(memory._utility([0, 1], 'unseen'), 0.0)

    def test_neutral_calibration_preserves_exact_metric_prompt(self):
        memory = CrossfitRouterMemory(lambda _: '{}')
        base = MetricWindowMemory(lambda _: '{}')
        memory.learn_from_batch(examples())
        memory._calibration = []
        base.set_state(memory.get_state())
        memory.predict('scarlet')
        base.predict('scarlet')
        self.assertEqual(memory.get_last_prompt_info()['prompt_text'], base.get_last_prompt_info()['prompt_text'])


class AssociativeBridgeTests(unittest.TestCase):
    def test_bridge_can_reach_a_case_without_query_overlap(self):
        memory = AssociativeBridgeMemory(lambda _: '{}')
        memory.learn_from_batch(examples())
        direct, bridge = memory._bridge_scores('scarlet')
        self.assertEqual(direct[2], 0)
        self.assertGreater(bridge[2], 0)
        self.assertEqual(bridge[0], 0)
        self.assertEqual(bridge[1], 0)
        self.assertEqual(bridge[4:], [0] * 4)

    def test_duplicate_donors_cannot_supply_two_independent_witnesses(self):
        memory = AssociativeBridgeMemory(lambda _: '{}')
        memory.learn_from_batch([row('scarlet fire', 'warm'), row('crimson heat', 'warm'),
                                 row('azure ice', 'cool'), row('cyan snow', 'cool')])
        memory.set_state(json.dumps({'examples': memory.examples + [memory.examples[0].copy()]}))
        _, bridge = memory._bridge_scores('scarlet')
        self.assertEqual(bridge[1], 0)

    def test_unseen_query_has_exact_metric_backoff(self):
        memory = AssociativeBridgeMemory(lambda _: '{}')
        memory.learn_from_batch(examples())
        scores = memory._get_index().scores('987654321')
        self.assertEqual(memory._rank('987654321', scores), memory._metric_rank('987654321', scores))

    def test_derived_associations_never_become_solver_evidence(self):
        memory = AssociativeBridgeMemory(lambda _: '{"final_answer":"ok"}')
        memory.learn_from_batch(examples())
        memory.predict('scarlet')
        prompt = memory.get_last_prompt_info()['prompt_text']
        self.assertIn('Verified answer: warm', prompt)
        self.assertIn('Input: scarlet fire', prompt)
        self.assertNotIn('bridge', prompt)
        self.assertNotIn('profile', prompt)


if __name__ == '__main__':
    unittest.main()
