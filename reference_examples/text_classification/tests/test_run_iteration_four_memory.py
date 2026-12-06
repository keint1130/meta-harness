"""Offline contracts for source allocation, decision programs, and fact planning."""

import copy
import json
import unittest
from concurrent.futures import ThreadPoolExecutor

from text_classification.agents.witness_cover_memory import WitnessCoverMemory
from text_classification.agents.quoted_decision_memory import QuotedDecisionMemory
from text_classification.agents.facet_plan_memory import FacetPlanMemory
from text_classification.inner_loop import load_memory_system


SYSTEMS = (WitnessCoverMemory, QuotedDecisionMemory, FacetPlanMemory)


def result(text, target):
    return {'input': f'Instructions\n{text}\nEnd', 'raw_question': text,
            'ground_truth': target, 'prediction': 'untrusted answer',
            'was_correct': False, 'metadata': {}}


def stub(prompt):
    return '```json\n{"final_answer":"fallback"}\n```'


def learned(cls, llm=stub):
    memory = cls(llm)
    memory.learn_from_batch([result('alpha matching signal. Full original circumstances.', 'red;blue'),
                             result('alpha other signal. Complete qualifications.', 'red;green'),
                             result('delta signal. Different complete circumstances.', 'blue')])
    return memory


def program(memory, current, included):
    cards, _ = memory._ensure_cards()
    panel = memory._context(current)[2]['panel']
    return {'complete': True, 'final_answer': 'fallback', 'decisions': [
        {'component_id': i, 'include': cards[i]['target'] in included,
         'quote': current[:25] if cards[i]['target'] in included else ''} for i in panel]}


class IterationFourTests(unittest.TestCase):
    def test_discovery_cold_start_and_prompt_tracking(self):
        for cls in SYSTEMS:
            with self.subTest(system=cls.__name__):
                memory = load_memory_system(cls.__module__.rsplit('.', 1)[-1], stub)
                self.assertIs(type(memory), cls)
                before = memory.get_state()
                answer, metadata = memory.predict('unseen problem')
                self.assertEqual(answer, 'fallback')
                self.assertEqual(metadata['llm_calls'], 1)
                self.assertEqual(metadata['memory_context_chars'], 0)
                self.assertEqual(memory.get_context_length(), 0)
                self.assertEqual(memory.get_state(), before)
                self.assertIsNotNone(memory.get_last_prompt_info()['prompt_hash'])

    def test_incremental_learning_deduplication_restoration_and_concurrency(self):
        for cls in SYSTEMS:
            with self.subTest(system=cls.__name__):
                calls = []
                def recording(prompt):
                    calls.append(prompt)
                    return stub(prompt)
                memory = learned(cls, recording)
                memory._ensure_cards()
                extra = result('gamma novel complete situation.', 'round, smooth')
                memory.learn_from_batch([extra, extra])
                memory.learn_from_batch([])
                self.assertEqual(len(memory.examples), 4)
                self.assertEqual(calls, [])
                context = memory._context('alpha signal')[0]
                self.assertNotIn('untrusted answer', context)
                before = memory.get_state()
                clone = cls(recording)
                clone.set_state(before)
                self.assertEqual(memory._context('alpha signal'), clone._context('alpha signal'))
                with ThreadPoolExecutor(max_workers=4) as executor:
                    predictions = list(executor.map(memory.predict, ['alpha signal', 'gamma'] * 3))
                expected_calls = 2 if cls is FacetPlanMemory else 1
                self.assertTrue(all(a == 'fallback' and meta['llm_calls'] == expected_calls
                                    for a, meta in predictions))
                self.assertEqual(len(calls), 6 * expected_calls)
                self.assertEqual(memory.get_state(), before)
                memory.set_state('{"examples": []}')
                self.assertEqual(memory._context('alpha signal')[0], '')

    def test_portfolio_buys_new_component_coverage_and_preserves_whole_sources(self):
        memory = WitnessCoverMemory(stub)
        memory.learn_from_batch([result('matching signal aaaa', 'A;B'),
                                 result('matching signal bbbb', 'A;B'),
                                 result('matching signal cccc', 'C;D')])
        memory._ensure_cards()
        cost = len(memory._source_item(0))
        self.assertTrue(all(len(memory._source_item(i)) == cost for i in range(3)))
        selected = memory._select_sources('matching signal', 2 * cost + 2)
        self.assertEqual(len(selected), 2)
        self.assertIn(2, selected)
        self.assertEqual(memory._select_sources('matching signal', cost - 1), [])
        context, _, sources = memory._context('matching signal')
        for i in sources:
            self.assertIn(memory._source_item(i), context)
            self.assertIn(memory.examples[i]['raw_question'], context)
        self.assertLessEqual(len(context), 30000)

    def test_program_assembly_canonicalizes_observed_and_new_bundles(self):
        current = 'alpha matching signal supports two independent components.'
        memory = learned(QuotedDecisionMemory)
        payload = program(memory, current, {'red', 'blue'})
        memory._llm = lambda prompt: json.dumps(payload)
        answer, meta = memory.predict(current)
        self.assertEqual(answer, 'red;blue')
        self.assertTrue(meta['used_decision_program'])
        self.assertEqual(meta['decision_status'], 'assembled_observed_bundle')
        payload = program(memory, current, {'blue', 'green'})
        memory._llm = lambda prompt: json.dumps(payload)
        answer, meta = memory.predict(current)
        self.assertEqual(set(answer.split(';')), {'blue', 'green'})
        self.assertEqual(meta['decision_status'], 'assembled_new_bundle')
        self.assertEqual(meta['llm_calls'], 1)

    def test_bad_programs_use_freeform_answer_without_accepting_unverified_inclusions(self):
        current = 'alpha matching signal supports the specified result.'
        memory = learned(QuotedDecisionMemory)
        good = program(memory, current, {'red'})
        included = next(i for i, d in enumerate(good['decisions']) if d['include'])
        bad = []
        for key, value in [('quote', 'made up evidence'), ('quote', 'Instructions'),
                           ('include', 'true'), ('component_id', True), ('component_id', 99999)]:
            payload = copy.deepcopy(good)
            payload['decisions'][included][key] = value
            bad.append(payload)
        payload = copy.deepcopy(good)
        payload['decisions'].append(payload['decisions'][0].copy())
        bad.append(payload)
        payload = copy.deepcopy(good)
        payload['decisions'].pop()
        bad.append(payload)
        bad.extend([dict(good, complete=False), dict(good, decisions='invalid'),
                    dict(good, decisions=[None]), {'final_answer': 'fallback'}])
        for payload in bad:
            with self.subTest(payload=payload):
                memory._llm = lambda prompt: json.dumps(payload)
                answer, meta = memory.predict(f'Instructions\n{current}\nEnd')
                self.assertEqual(answer, 'fallback')
                self.assertFalse(meta['used_decision_program'])

    def test_atomic_answer_format_rejects_multiple_component_assembly(self):
        memory = QuotedDecisionMemory(stub)
        memory.learn_from_batch([result('alpha.', 'one'), result('beta.', 'two')])
        payload = program(memory, 'alpha beta', {'one', 'two'})
        memory._llm = lambda prompt: json.dumps(payload)
        answer, meta = memory.predict('alpha beta')
        self.assertEqual(answer, 'fallback')
        self.assertEqual(meta['decision_status'], 'ambiguous_answer_format')

    def test_planner_accepts_only_bounded_exact_deduplicated_current_quotes(self):
        current = 'alpha. beta. gamma. delta. epsilon. ' + 'x' * 421
        response = json.dumps({'quotes': ['invented', 3, True, '', ' ', 'x' * 421,
                                           'alpha.', 'alpha.', 'beta.', 'gamma.', 'delta.', 'epsilon.']})
        self.assertEqual(FacetPlanMemory._validate_quotes(response, current),
                         ['alpha.', 'beta.', 'gamma.', 'delta.'])
        for response in ('bad json', '[]', '{"quotes":"alpha"}', '{"quotes":[null]}'):
            self.assertEqual(FacetPlanMemory._validate_quotes(response, current), [])

    def test_planned_facet_reserves_source_before_full_query_and_tracks_calls(self):
        calls = []
        def planning_stub(prompt):
            calls.append(prompt)
            if 'retrieval planning:' in prompt:
                return '```json\n{"quotes":["delta signal"]}\n```'
            return stub(prompt)
        memory = learned(FacetPlanMemory, planning_stub)
        current = 'alpha matching signal. ' * 15 + 'delta signal'
        self.assertNotEqual(memory._source_order(current, [])[0], 2)
        self.assertEqual(memory._source_order(current, ['delta signal'])[0], 2)
        answer, meta = memory.predict(current)
        self.assertEqual(answer, 'fallback')
        self.assertEqual(meta['planned_quotes'], ['delta signal'])
        self.assertEqual(meta['source_indices'][0], 2)
        self.assertEqual(meta['planner_status'], 'valid')
        self.assertEqual(meta['llm_calls'], 2)
        self.assertEqual(len(calls), 2)
        self.assertIn('COMPLETE source problem:', calls[-1])
        self.assertEqual(memory.get_last_prompt_info()['prompt_text'], calls[-1])

    def test_planning_failure_preserves_solver_path(self):
        for mode in ('invalid', 'exception'):
            calls = []
            def failing(prompt):
                calls.append(prompt)
                if 'retrieval planning:' in prompt:
                    if mode == 'exception':
                        raise RuntimeError('provider unavailable')
                    return '{"quotes":["invented fact"]}'
                return stub(prompt)
            memory = learned(FacetPlanMemory, failing)
            answer, meta = memory.predict('alpha signal')
            self.assertEqual(answer, 'fallback')
            self.assertEqual(meta['planned_quotes'], [])
            self.assertEqual(meta['llm_calls'], 2)
            self.assertEqual(len(calls), 2)
            self.assertEqual(meta['planner_status'], 'planner_failed' if mode == 'exception' else 'empty_or_invalid')

    def test_oversized_targets_and_sources_do_not_exclude_short_evidence(self):
        for cls in SYSTEMS:
            memory = cls(stub)
            memory.learn_from_batch([result('large target source.', 'X' * 31000),
                                     result('oversized source. ' * 2000, 'oversized'),
                                     result('short original evidence.', 'short')])
            answer, metadata = memory.predict('short original evidence')
            self.assertEqual(answer, 'fallback')
            self.assertLessEqual(metadata['memory_context_chars'], 30000)
            context = memory._context('short original evidence')[0]
            self.assertIn('"short"', context)
            self.assertIn('short original evidence.', context)


if __name__ == '__main__':
    unittest.main()
