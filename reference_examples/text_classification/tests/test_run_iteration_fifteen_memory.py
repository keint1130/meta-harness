"""Mechanism and lifecycle checks using scripted calls; no benchmarks."""

import json
import unittest
from concurrent.futures import ThreadPoolExecutor

from text_classification.agents.margin_repair_memory import MarginRepairMemory, _fit_repairs, _repair_order
from text_classification.agents.target_edit_memory import TargetEditMemory, _edit_partner
from text_classification.agents.semantic_key_memory import SemanticKeyMemory, _parse_keys, _key_order
from text_classification.inner_loop import load_memory_system
from text_classification.memory_features import example_text

SYSTEMS = (MarginRepairMemory, TargetEditMemory, SemanticKeyMemory)


def records():
    return [dict(input='Instructions\n' + text + '\nEnd', ground_truth=target,
                 prediction='UNVERIFIED_ONLY', was_correct=False,
                 metadata={'raw_question': text}) for text, target in [
        ('amber action. cobalt separate event.', 'alpha;beta'),
        ('amber action. cobalt separate event.', 'alpha;gamma'),
        ('amber recurring action. changed condition.', 'alpha;delta'),
        ('cobalt isolated event.', 'beta'),
        ('different facts. independent qualification.', 'delta'),
        ('violet observed condition.', 'epsilon'),
        ('amber recurring action. separate qualifier.', 'alpha'),
        ('cobalt second event. different condition.', 'beta;delta'),
    ]]


def scripted(prompt):
    if '\nSources:\n' in prompt:
        payload = json.loads(prompt.split('\nSources:\n', 1)[1])
        return json.dumps({'keys': [dict(source_id=row['source_id'],
                                       quote=row['partial_quotes'][0],
                                       description='SYNTHETIC_SEARCH_ONLY') for row in payload]})
    return '```json\n{"final_answer":"ok"}\n```'


class RunIterationFifteenTests(unittest.TestCase):
    def test_discovery_and_cold_start(self):
        for cls in SYSTEMS:
            obj = load_memory_system(cls.__module__.rsplit('.', 1)[1], scripted)
            self.assertIs(type(obj), cls)
            before = obj.get_state()
            answer, meta = obj.predict('new problem')
            self.assertEqual(answer, 'ok')
            self.assertEqual(meta['llm_calls'], 1)
            self.assertEqual(meta['memory_context_chars'], 0)
            self.assertEqual(obj.get_state(), before)

    def test_verified_learning_deduplication_and_checkpoint_restore(self):
        for cls in SYSTEMS:
            obj = cls(scripted)
            obj.learn_from_batch(records())
            context = obj._context('amber cobalt')
            state = obj.get_state()
            obj.learn_from_batch(records())
            self.assertEqual(obj.get_state(), state)
            self.assertEqual(len(obj.examples), 8)
            self.assertNotIn('UNVERIFIED_ONLY', context[0])
            restored = cls(scripted)
            restored.set_state(state)
            self.assertEqual(restored._context('amber cobalt'), context)
            restored.learn_from_batch([dict(input='novel evidence', ground_truth='zeta')])
            self.assertIn('zeta', [c['target'] for c in restored._ensure_cards()[0]])
            restored.set_state('{"examples":[]}')
            self.assertEqual(restored.predict('empty')[1]['memory_context_chars'], 0)

    def test_rank_learning_distributes_signed_mass_and_obeys_margin(self):
        co, updates = _fit_repairs([{'x': 1.0}], [{'a'}], ['a', 'b', 'c'])
        self.assertEqual(updates, 2)
        self.assertEqual(co, [{0: 1.0}, {0: -.5}, {0: -.5}])
        # The repeated source already satisfies the margin, so it adds no support.
        co, updates = _fit_repairs([{'x': 1.0}, {'x': 1.0}], [{'a'}, {'a'}], ['a', 'b'])
        self.assertEqual(updates, 1)
        self.assertNotIn(1, co[0])
        self.assertEqual(_fit_repairs([{}], [{'a'}], ['a']), ([{}], 0))

    def test_rank_fusions_keep_tail_and_fallback(self):
        for function in (_repair_order, _key_order):
            self.assertEqual(function([2, 0, 1], [0, 0, 0]), [2, 0, 1])
            self.assertEqual(function([2, 0, 1], [-1, -2, -3]), [2, 0, 1])
            self.assertCountEqual(function([2, 0, 1], [.5, .2, .1]), [0, 1, 2])

    def test_edit_partner_prefers_localized_verified_change_and_raw_distinctness(self):
        vectors = [{'x': 1}, {'x': .95}, {'x': .8}, {'x': .7}]
        bundles = [{'a', 'b'}, {'c', 'd'}, {'a'}, {'a'}]
        self.assertEqual(_edit_partner(0, vectors, bundles, ['same', 'other', 'same', 'independent']), 3)
        self.assertIsNone(_edit_partner(0, vectors[:1], bundles[:1], ['same']))

    def test_directed_edit_provenance_and_exact_change_offsets(self):
        obj = TargetEditMemory(scripted)
        obj.learn_from_batch(records())
        _, meta = obj.predict('amber cobalt')
        self.assertTrue(meta['directed_edit_records'])
        for row in meta['directed_edit_records']:
            left, right = row['from_source'], row['to_source']
            self.assertNotEqual(example_text(obj.examples[left]), example_text(obj.examples[right]))
            self.assertEqual(row['from_complete_answer'], obj.examples[left]['target'])
            self.assertEqual(row['to_complete_answer'], obj.examples[right]['target'])
            self.assertIn(row['from_partial_quote'], example_text(obj.examples[left]))
            self.assertIn(row['to_partial_quote'], example_text(obj.examples[right]))
            before, after = obj._source_bundles[left], obj._source_bundles[right]
            self.assertEqual(set(row['removed_components']), before - after)
            self.assertEqual(set(row['added_components']), after - before)
            for change in row['quote_changes']:
                a, b = change['left_span']; c, d = change['right_span']
                self.assertEqual(row['from_partial_quote'][a:b], change['left_text'])
                self.assertEqual(row['to_partial_quote'][c:d], change['right_text'])

    def test_keys_are_answer_blind_and_never_solver_evidence(self):
        calls = []
        obj = SemanticKeyMemory(lambda p: calls.append(p) or scripted(p))
        obj.learn_from_batch(records())
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(obj.keys), 8)
        self.assertNotIn('ground_truth', calls[0])
        self.assertNotIn('UNVERIFIED_ONLY', calls[0])
        for target in ['alpha', 'beta', 'gamma', 'delta', 'epsilon']:
            self.assertNotIn(target, calls[0])
        obj.predict('SYNTHETIC_SEARCH_ONLY')
        self.assertNotIn('SYNTHETIC_SEARCH_ONLY', calls[-1].split('Memory:\n', 1)[1].split('\n\nProblem:', 1)[0])
        self.assertEqual(obj._learning_calls, 1)
        self.assertTrue(obj._prompt_local.key_matches)

    def test_key_batch_validation(self):
        payload = [{'source_id': 0, 'partial_quotes': ['exact original source']}]
        row = {'source_id': 0, 'quote': 'original', 'description': 'semantic description'}
        self.assertIsNotNone(_parse_keys(json.dumps({'keys': [row]}), payload))
        for bad in [dict(row, source_id=True), dict(row, source_id=1),
                    dict(row, quote='invented'), dict(row, quote=''),
                    dict(row, description='x' * 401), dict(row, description=None)]:
            self.assertIsNone(_parse_keys(json.dumps({'keys': [bad]}), payload))
        for bad in ['not json', '{"keys":[]}', json.dumps({'keys': [row, row]})]:
            self.assertIsNone(_parse_keys(bad, payload))

    def test_failed_key_learning_is_checkpointed_and_preserves_sources(self):
        for response in ('{}', RuntimeError('optional generation failure')):
            calls = []
            def llm(prompt):
                calls.append(prompt)
                if isinstance(response, Exception):
                    raise response
                return response
            obj = SemanticKeyMemory(llm)
            obj.learn_from_batch(records())
            self.assertEqual(obj._learning_failures, 1)
            self.assertEqual(len(obj.examples), 8)
            self.assertTrue(obj._context('amber')[0])
            restored = SemanticKeyMemory(llm)
            restored.set_state(obj.get_state())
            restored.learn_from_batch(records())
            self.assertEqual(len(calls), 1)
            restored.learn_from_batch([dict(input=f'new action {i}', ground_truth=f'new_answer_{i}')
                                       for i in range(8)])
            self.assertEqual(restored._learning_calls, 2)
            self.assertEqual(restored._attempted_sources, 16)

    def test_concurrent_predictions_are_read_only(self):
        for cls in SYSTEMS:
            obj = cls(scripted)
            obj.learn_from_batch(records())
            before = obj.get_state()
            with ThreadPoolExecutor(max_workers=3) as pool:
                results = list(pool.map(obj.predict, ['amber', 'cobalt', 'new facts']))
            self.assertEqual(obj.get_state(), before)
            for answer, meta in results:
                self.assertEqual(answer, 'ok')
                self.assertLessEqual(meta['memory_context_chars'], 30000)


if __name__ == '__main__':
    unittest.main()
