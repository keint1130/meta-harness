import hashlib
import importlib
import inspect
import json
import random
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from text_classification.agents.conformal_review_memory import ConformalReviewMemory
from text_classification.agents.determinant_memory import DeterminantMemory
from text_classification.agents.monotone_cue_memory import MonotoneCueMemory
from text_classification.agents.source_request_memory import SourceRequestMemory
from text_classification.memory_features import example_text
from text_classification.memory_system import MemorySystem


SYSTEMS = (MonotoneCueMemory, SourceRequestMemory, ConformalReviewMemory)


def stub(_):
    return '{"final_answer":"alpha"}'


def restore(memory, examples):
    memory.set_state(json.dumps({'examples': examples}))


def calibration_examples():
    examples = []
    for target, phrase in [('alpha', 'cobalt ocean tidal currents'),
                           ('beta', 'scarlet desert sand dunes')]:
        for audit, count in [(False, 3), (True, 6)]:
            i = 0
            while count:
                text = f'{phrase} stable distinctive evidence record {i}'
                group = int(hashlib.sha256(text.encode()).hexdigest(), 16) % 5
                i += 1
                if (group == 3) != audit:
                    continue
                examples.append({'input': text, 'target': target})
                count -= 1
    return examples


def long_source():
    return ('needle special opening. ' + ''.join(
        f'Section {i} has ordinary independent background material about topic {i}. '
        + ('HIDDEN-DETAIL qualifies the conclusion. ' if i == 20 else '')
        for i in range(40)) + 'The source ends with ordinary closing material.')


class InterfaceTests(unittest.TestCase):
    def test_cold_start_discovery_and_tracked_call(self):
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

    def test_verified_learning_deduplication_and_restoration(self):
        examples = calibration_examples()
        batch = [{'input': e['input'], 'ground_truth': e['target'],
                  'prediction': 'wrong', 'was_correct': False} for e in examples]
        for cls in SYSTEMS:
            memory = cls(stub)
            memory.learn_from_batch(batch)
            memory.learn_from_batch(batch)
            self.assertEqual(len(memory.examples), len(examples))
            before = memory.get_state()
            expected = memory._context(examples[0]['input'])
            with ThreadPoolExecutor(max_workers=3) as pool:
                results = list(pool.map(memory.predict, [examples[0]['input']] * 3))
            self.assertTrue(all(answer == 'alpha' for answer, _ in results))
            self.assertEqual(memory.get_state(), before)
            clone = cls(stub)
            clone.set_state(before)
            self.assertEqual(clone._context(examples[0]['input']), expected)
            clone.set_state('{"examples":[]}')
            self.assertEqual(clone._context('facts'), ('', []))


class MonotoneTests(unittest.TestCase):
    def test_forward_reverse_and_no_shared_cues(self):
        query = {'c:one': 0, 'c:two': 4, 'c:tri': 8}
        reverse = {'c:one': 8, 'c:two': 4, 'c:tri': 0}
        weights = dict.fromkeys(query, 1.0)
        self.assertEqual(MonotoneCueMemory._order_fraction(query, query, weights), 1.0)
        self.assertAlmostEqual(MonotoneCueMemory._order_fraction(query, reverse, weights), 1 / 3)
        self.assertEqual(MonotoneCueMemory._order_fraction(query, {}, weights), 1.0)
        self.assertNotIn('c:aaa', MonotoneCueMemory._cue_positions('aaaaa'))

    def test_sparse_chain_matches_exhaustive_weighted_nonoverlap(self):
        rng = random.Random(18)
        for _ in range(30):
            q = dict(zip('abcde', rng.sample(range(14), 5)))
            s = dict(zip('abcde', rng.sample(range(14), 5)))
            weights = {key: rng.random() + .2 for key in q}
            chain = capacity = 0.0
            for bits in range(1 << len(q)):
                chosen = sorted((q[key], s[key], weights[key]) for i, key in enumerate(q) if bits >> i & 1)
                mass = sum(row[2] for row in chosen)
                if all(b[0] >= a[0] + 3 for a, b in zip(chosen, chosen[1:])):
                    capacity = max(capacity, mass)
                    if all(b[1] >= a[1] + 3 for a, b in zip(chosen, chosen[1:])):
                        chain = max(chain, mass)
            self.assertAlmostEqual(MonotoneCueMemory._order_fraction(q, s, weights), chain / capacity)

    def test_raw_anchors_and_cache_invalidation(self):
        memory = MonotoneCueMemory(stub)
        restore(memory, calibration_examples())
        query = 'cobalt ocean currents'
        scores = memory._get_index().scores(query)
        raw = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
        self.assertEqual(memory._rank(query, scores)[:2], raw[:2])
        self.assertIsNotNone(memory._cues)
        memory.learn_from_batch([{'input': 'new separate input', 'ground_truth': 'omega'}])
        self.assertIsNone(memory._cues)
        memory._get_cues()
        memory.set_state('{"examples":[]}')
        self.assertIsNone(memory._cues)


class DisclosureTests(unittest.TestCase):
    def test_request_validation_is_atomic_and_rejects_boolean_ids(self):
        for value in ([True], ['0'], [0, 0], [1], None, {}, [0, 1]):
            self.assertEqual(SourceRequestMemory._source_requests(json.dumps({'source_requests': value}), [0]), [])
        self.assertEqual(SourceRequestMemory._source_requests('{broken', [0]), [])
        self.assertEqual(SourceRequestMemory._source_requests('{"source_requests":[0]}', [0]), [0])

    def test_disclosure_recovers_full_source_and_counts_both_calls(self):
        calls = []

        def llm(prompt):
            calls.append(prompt)
            return ('{"final_answer":"tentative","source_requests":[0]}' if len(calls) == 1
                    else '{"final_answer":"alpha"}')

        memory = SourceRequestMemory(llm)
        restore(memory, [{'input': long_source(), 'target': 'alpha'}])
        ctx, _ = memory._context('needle special opening')
        self.assertNotIn('HIDDEN-DETAIL', ctx)
        answer, metadata = memory.predict('needle special opening')
        self.assertEqual(answer, 'alpha')
        self.assertEqual(len(calls), 2)
        self.assertIn(long_source(), calls[1])
        self.assertEqual(metadata['granted_full_sources'], [0])
        self.assertEqual(metadata['memory_context_chars'], len(ctx) + metadata['final_context_chars'])
        self.assertLessEqual(metadata['final_context_chars'], 30000)
        self.assertEqual(memory.get_context_length(), metadata['memory_context_chars'])

    def test_oversize_expansion_preserves_original_panel_and_inventory(self):
        memory = SourceRequestMemory(stub)
        context = 'Verified case 0:\nshort\n\nObserved output component: alpha'
        with patch.object(memory, '_case', side_effect=lambda i, scores=None: 'X' * 30001 if scores is None else 'short'):
            expanded, granted = memory._expand_sources(context, [0], [1.0])
        self.assertEqual(expanded, context)
        self.assertEqual(granted, [])

    def test_optional_disclosure_failure_keeps_provisional_answer(self):
        calls = []

        def llm(prompt):
            calls.append(prompt)
            if len(calls) > 1:
                raise RuntimeError('optional access failure')
            return '{"final_answer":"alpha","source_requests":[0]}'

        memory = SourceRequestMemory(llm)
        restore(memory, [{'input': long_source(), 'target': 'alpha'}])
        answer, metadata = memory.predict('needle special opening')
        self.assertEqual(answer, 'alpha')
        self.assertFalse(metadata['disclosure_accepted'])
        self.assertEqual(len(calls), 2)

    def test_no_excerpt_uses_exact_base_prompt(self):
        calls_a, calls_b = [], []
        a = SourceRequestMemory(lambda p: calls_a.append(p) or stub(p))
        b = DeterminantMemory(lambda p: calls_b.append(p) or stub(p))
        examples = [{'input': 'short input', 'target': 'alpha'}]
        restore(a, examples)
        restore(b, examples)
        a.predict('short question')
        b.predict('short question')
        self.assertEqual(calls_a, calls_b)

    def test_disclosure_and_shape_repair_use_at_most_three_calls(self):
        calls = []
        replies = iter(['{"final_answer":"alpha","source_requests":[0]}',
                        '{"final_answer":"bad shape"}', '{"final_answer":"alpha"}'])
        memory = SourceRequestMemory(lambda p: calls.append(p) or next(replies))
        restore(memory, [{'input': long_source(), 'target': 'alpha'}] + calibration_examples())
        answer, metadata = memory.predict('needle special opening')
        self.assertEqual(answer, 'alpha')
        self.assertEqual(len(calls), 3)
        self.assertTrue(metadata['disclosure_accepted'])
        self.assertTrue(metadata['repair_accepted'])
        memory.set_state('{"examples":[]}')
        self.assertEqual(memory.get_context_length(), 0)


class CalibrationTests(unittest.TestCase):
    def test_fit_audit_sources_are_disjoint_and_source_duplicates_do_not_count(self):
        memory = ConformalReviewMemory(stub)
        examples = calibration_examples()
        restore(memory, examples + examples)
        calibration = memory._get_calibration()
        fit = {example_text(memory.examples[i]) for i in calibration['fit_ids']}
        audit = {example_text(memory.examples[i]) for i in calibration['audit_ids']}
        self.assertFalse(fit & audit)
        self.assertEqual(len(fit), 6)
        self.assertEqual(len(audit), 12)
        self.assertEqual(len(calibration['scores']), 12)
        self.assertEqual(len(calibration['index'].counts), 6)

    def test_unsupported_known_answer_triggers_but_novel_answer_is_open(self):
        memory = ConformalReviewMemory(stub)
        examples = calibration_examples()
        restore(memory, examples)
        query = examples[0]['input']
        status = memory._calibrated_status(query, 'beta')
        self.assertTrue(status['flagged'])
        self.assertLessEqual(status['p_value'], .1)
        self.assertEqual(status['alternative'], 'alpha')
        self.assertEqual(len(status['witnesses']), 2)
        self.assertFalse(memory._calibrated_status(query, 'alpha')['flagged'])
        self.assertFalse(memory._calibrated_status(query, 'unseen answer')['flagged'])

    def test_review_acceptance_novel_outputs_failure_and_call_tracking(self):
        examples = calibration_examples()
        for followup in ('{"final_answer":"alpha"}', '{"final_answer":"omega"}',
                         '{"final_answer":""}', RuntimeError('review failed')):
            calls = []

            def llm(prompt):
                calls.append(prompt)
                if len(calls) == 1:
                    return '{"final_answer":"beta"}'
                if isinstance(followup, Exception):
                    raise followup
                return followup

            memory = ConformalReviewMemory(llm)
            restore(memory, examples)
            answer, metadata = memory.predict(examples[0]['input'])
            expected = ('beta' if isinstance(followup, Exception) or followup == '{"final_answer":""}'
                        else json.loads(followup)['final_answer'])
            self.assertEqual(answer, expected)
            self.assertEqual(len(calls), 2)
            self.assertTrue(metadata['semantic_review_attempted'])
            self.assertEqual(memory.get_last_prompt_info()['prompt_text'], calls[-1])
            self.assertEqual(metadata['memory_context_chars'],
                             len(memory._context(examples[0]['input'])[0]) + metadata['review_context_chars'])

    def test_review_requires_both_complete_witnesses_to_fit(self):
        memory = ConformalReviewMemory(stub)
        with patch.object(memory, '_case', return_value='X' * 20000):
            self.assertEqual(memory._review_context({'flagged': True, 'witnesses': [0, 1]}), '')

    def test_ambiguous_sources_are_excluded_and_new_learning_rebuilds(self):
        memory = ConformalReviewMemory(stub)
        examples = calibration_examples()
        restore(memory, examples + [{'input': examples[0]['input'], 'target': 'beta'}])
        calibration = memory._get_calibration()
        self.assertNotIn(0, calibration['fit_ids'])
        memory.learn_from_batch([{'input': 'new source', 'ground_truth': 'omega'}])
        self.assertIsNone(memory._calibration)
        memory._get_calibration()
        memory.set_state('{"examples":[]}')
        self.assertIsNone(memory._calibration)

    def test_first_solver_prompt_matches_base(self):
        calls_a, calls_b = [], []
        a = ConformalReviewMemory(lambda p: calls_a.append(p) or stub(p))
        b = DeterminantMemory(lambda p: calls_b.append(p) or stub(p))
        examples = calibration_examples()
        restore(a, examples)
        restore(b, examples)
        a.predict(examples[0]['input'])
        b.predict(examples[0]['input'])
        self.assertEqual(calls_a[0], calls_b[0])

    def test_semantic_and_shape_review_share_one_followup(self):
        calls = []
        replies = iter(['{"final_answer":"bad shape"}', '{"final_answer":"alpha"}'])
        memory = ConformalReviewMemory(lambda p: calls.append(p) or next(replies))
        examples = calibration_examples()
        restore(memory, examples)
        status = {'flagged': True, 'calibration_count': 12, 'p_value': .05,
                  'alternative': 'alpha', 'witnesses': [0, 9]}
        with patch.object(memory, '_calibrated_status', return_value=status):
            answer, metadata = memory.predict(examples[0]['input'])
        self.assertEqual(answer, 'alpha')
        self.assertEqual(len(calls), 2)
        self.assertTrue(metadata['semantic_review_attempted'])
        self.assertTrue(metadata['shape_repair_attempted'])
        memory.set_state('{"examples":[]}')
        self.assertEqual(memory.get_context_length(), 0)

    def test_shape_only_repair_matches_exact_base_prompts(self):
        calls_a, calls_b = [], []
        replies_a = iter(['{"final_answer":"bad shape"}', '{"final_answer":"alpha"}'])
        replies_b = iter(['{"final_answer":"bad shape"}', '{"final_answer":"alpha"}'])
        a = ConformalReviewMemory(lambda p: calls_a.append(p) or next(replies_a))
        b = DeterminantMemory(lambda p: calls_b.append(p) or next(replies_b))
        examples = calibration_examples()
        restore(a, examples)
        restore(b, examples)
        a.predict(examples[0]['input'])
        b.predict(examples[0]['input'])
        self.assertEqual(len(calls_a), 2)
        self.assertEqual(calls_a, calls_b)


if __name__ == '__main__':
    unittest.main()
