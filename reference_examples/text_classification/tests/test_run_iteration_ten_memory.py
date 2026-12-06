"""Mechanism and lifecycle checks with scripted responses; no benchmark calls."""

import json
import unittest
from concurrent.futures import ThreadPoolExecutor

from text_classification.agents.addressable_archive_memory import (
    AddressableArchiveMemory, _requested_sources,
)
from text_classification.agents.conjunction_cue_memory import ConjunctionCueMemory
from text_classification.agents.residual_pursuit_memory import (
    ResidualPursuitMemory, _pursuit_order,
)
from text_classification.inner_loop import load_memory_system
from text_classification.memory_features import feature_counts, example_text


SYSTEMS = (ResidualPursuitMemory, ConjunctionCueMemory, AddressableArchiveMemory)


def records():
    return [
        {'input': 'Instruction\n' + text + '\nEnd', 'ground_truth': target,
         'prediction': 'unverified', 'was_correct': False,
         'metadata': {'raw_question': text}}
        for text, target in [
            ('apple bright ocean', 'joint'),
            ('ocean dim apple', 'joint'),
            ('apple bright river', 'other'),
            ('ocean dim meadow', 'other'),
            ('apple dim meadow', 'other'),
            ('ocean bright river', 'other'),
        ]
    ]


class IterationTenTests(unittest.TestCase):
    def test_discovery_and_cold_start(self):
        for cls in SYSTEMS:
            seen = []
            m = load_memory_system(cls.__module__.rsplit('.', 1)[-1],
                                   lambda p: seen.append(p) or '```json\n{"final_answer":"ok"}\n```')
            self.assertIs(type(m), cls)
            before = m.get_state()
            answer, meta = m.predict('unseen problem')
            self.assertEqual(answer, 'ok')
            self.assertEqual(meta['llm_calls'], 1)
            self.assertEqual(len(seen), 1)
            self.assertEqual(meta['memory_context_chars'], 0)
            self.assertEqual(m.get_state(), before)

    def test_incremental_rebuild_verified_targets_dedup_and_restore(self):
        for cls in SYSTEMS:
            calls = []
            m = cls(lambda p: calls.append(p) or '{"final_answer":"ok"}')
            for row in records():
                m.learn_from_batch([row])
                m._context(row['input'])
            self.assertEqual(calls, [])
            self.assertEqual({ex['target'] for ex in m.examples}, {'joint', 'other'})
            before = m.get_state()
            context = m._context(records()[0]['input'])
            m.learn_from_batch(records())
            self.assertEqual(m.get_state(), before)
            restored = cls(lambda _: '{}')
            restored.set_state(before)
            self.assertEqual(restored._context(records()[0]['input']), context)
            m.set_state('{"examples": []}')
            self.assertEqual(m._context('unseen')[0], '')

    def test_residual_retrieval_deprioritizes_redundant_directions(self):
        factors = [{'x': 1.0}, {'x': 1.0}, {'y': 1.0}]
        self.assertEqual(_pursuit_order({'x': .8, 'y': .6}, factors), [0, 2, 1])
        self.assertEqual(_pursuit_order({}, factors), [0, 1, 2])
        self.assertEqual(_pursuit_order({'z': 1}, factors), [0, 1, 2])
        self.assertEqual(_pursuit_order({}, []), [])
        many = factors * 7
        self.assertEqual(sorted(_pursuit_order({'x': .8, 'y': .6}, many)), list(range(len(many))))

    def test_conjunction_is_nonlinear_and_has_source_bound_support(self):
        m = ConjunctionCueMemory(lambda _: '{"final_answer":"external"}')
        m.learn_from_batch(records())
        cards, index = m._ensure_cards()
        card_id = next(i for i, c in enumerate(cards) if c['target'] == 'joint')
        rule = m._rules[card_id]
        self.assertEqual(rule['positive_sources'], [0, 1])
        self.assertEqual(rule['hits'], 2)
        self.assertGreater(rule['precision'], rule['best_marginal_precision'])
        self.assertEqual(rule['precision'], 1.0)
        for source in rule['sources']:
            self.assertTrue(all(term in index.counts[source] for term in rule['terms']))
        _, meta = m.predict('apple unknown ocean')
        self.assertIn(card_id, meta['active_rule_card_indices'])
        self.assertIn('external', m.predict('apple unknown ocean')[0])
        self.assertEqual(m.predict('totally unseen')[1]['active_rule_card_indices'], [])
        m.set_state('{"examples": []}')
        self.assertEqual(m.predict('totally unseen')[1]['active_rule_card_indices'], [])

    def test_conjunction_quotes_are_exact_and_cannot_claim_marginal_gain_from_nesting(self):
        m = ConjunctionCueMemory(lambda _: '{}')
        m.learn_from_batch(records())
        context, _, _ = m._context('apple unknown ocean')
        prefix = context.split('Observed COMPLETE answer bundles')[0]
        lines = prefix.splitlines()[1:]
        for line in lines:
            if not line.strip():
                continue
            note = json.loads(line)
            source = note['source']
            self.assertEqual(note['complete_source_answer'], m.examples[source]['target'])
            for quote in note['separate_verbatim_source_fragments']:
                self.assertIn(quote, example_text(m.examples[source]))
        for rule in m._rules.values():
            self.assertEqual(len(rule['terms']), 2)
            self.assertGreater(rule['precision'], rule['best_marginal_precision'])

    def test_archive_address_validation(self):
        self.assertEqual(_requested_sources('{"source_ids":[3,1]}', [1,3]), [3,1])
        self.assertEqual(_requested_sources('{"source_ids":[]}', [1,3]), [])
        for value in [[1,1], [True], [99], list(range(9)), {'x': 1}, 'bad']:
            self.assertIsNone(_requested_sources(json.dumps({'source_ids': value}), list(range(8))))
        self.assertIsNone(_requested_sources('malformed', [1,3]))

    def test_archive_expands_complete_verified_sources_before_final_solve(self):
        prompts = []

        def scripted(prompt):
            prompts.append(prompt)
            if len(prompts) == 1:
                directory = prompt.split('Archive directory:\n', 1)[1].split('\n\nCurrent problem:', 1)[0]
                address = json.loads(directory.split('\n\n')[0])['source_id']
                return json.dumps({'source_ids': [address]})
            return '{"final_answer":"independent answer"}'

        m = AddressableArchiveMemory(scripted)
        m.learn_from_batch(records())
        before = m.get_state()
        answer, meta = m.predict('apple unknown ocean')
        self.assertEqual(answer, 'independent answer')
        self.assertEqual(meta['llm_calls'], len(prompts))
        self.assertEqual(len(prompts), 2)
        self.assertEqual(meta['archive_status'], 'accepted')
        self.assertEqual(meta['requested_source_ids'], meta['expanded_source_ids'])
        for source in meta['expanded_source_ids']:
            self.assertIn(json.dumps(example_text(m.examples[source]), ensure_ascii=False), prompts[-1])
            self.assertIn(json.dumps(m.examples[source]['target']), prompts[-1])
        self.assertNotIn('{"source_ids":', prompts[-1])
        self.assertEqual(meta['total_prompt_chars'], sum(map(len, prompts)))
        self.assertEqual(m.get_state(), before)
        self.assertLessEqual(meta['memory_context_chars'], 30000)

    def test_archive_optional_request_failures_preserve_final_solver(self):
        for failure in ['malformed', '{"source_ids":[999]}', RuntimeError('optional request failed')]:
            calls = []

            def scripted(prompt):
                calls.append(prompt)
                if len(calls) == 1:
                    if isinstance(failure, Exception):
                        raise failure
                    return failure
                return '{"final_answer":"ok"}'

            m = AddressableArchiveMemory(scripted)
            m.learn_from_batch(records())
            answer, meta = m.predict('apple ocean')
            self.assertEqual(answer, 'ok')
            self.assertEqual(meta['llm_calls'], 2)
            self.assertEqual(meta['expanded_source_ids'], [])
            self.assertEqual(meta['archive_expansion_chars'], 0)

    def test_archive_does_not_truncate_oversized_records(self):
        m = AddressableArchiveMemory(lambda _: '{}')
        m.set_state(json.dumps({'examples': [{'input': 'x' * 12000, 'target': 'large'},
                                            {'input': 'small complete source', 'target': 'small'}]}))
        expansion, ids = m._expand([0,1])
        self.assertEqual(ids, [1])
        self.assertIn('small complete source', expansion)
        self.assertNotIn('large', expansion)

    def test_concurrent_prediction_is_state_immutable_and_thread_local(self):
        for cls in SYSTEMS:
            m = cls(lambda _: '{"source_ids":[],"final_answer":"ok"}')
            m.learn_from_batch(records())
            before = m.get_state()
            with ThreadPoolExecutor(max_workers=4) as pool:
                results = list(pool.map(m.predict, ['apple ocean', 'river', 'unseen', 'apple']))
            self.assertTrue(all(answer == 'ok' for answer, _ in results))
            self.assertTrue(all(meta['memory_context_chars'] <= 30000 for _, meta in results))
            self.assertEqual(m.get_state(), before)


if __name__ == '__main__':
    unittest.main()
