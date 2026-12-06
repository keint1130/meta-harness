"""Focused new-mechanism checks with scripted calls, without solver evaluation."""

import copy
import json
import unittest
from concurrent.futures import ThreadPoolExecutor

from text_classification.agents.density_calibrated_memory import DensityCalibratedMemory, _calibrated_order
from text_classification.agents.answer_sibling_memory import AnswerSiblingMemory, _edit_spans
from text_classification.agents.relation_frame_memory import RelationFrameMemory, _parse_relations, _relation_payload
from text_classification.inner_loop import load_memory_system
from text_classification.memory_features import dot, example_text

SYSTEMS = (DensityCalibratedMemory, AnswerSiblingMemory, RelationFrameMemory)


def records(n=32):
    return [dict(input=f'Instructions\nactor{i} moves parcel{i} while rain{i}. spare condition.\nEnd',
                 ground_truth=['move parcel;keep parcel', 'move parcel;move package',
                               'keep parcel', 'move package'][i % 4],
                 prediction='UNVERIFIED_ONLY', was_correct=False,
                 metadata={'raw_question': f'actor{i} moves parcel{i} while rain{i}. spare condition.'})
            for i in range(n)]


def response_for(payload):
    rows = []
    for source in payload:
        quote = next((q for q in source['partial_quotes'] if ' moves ' in q), '')
        if quote:
            words = quote.strip().rstrip('.').split()
            rows.append(dict(source_id=source['source_id'], quote=quote,
                             subject=words[0], predicate=words[1], object=words[2],
                             condition=' '.join(words[3:])))
        else:
            rows.append(dict(source_id=source['source_id'], quote='',
                             subject='', predicate='', object='', condition=''))
    return json.dumps({'relations': rows})


def scripted(prompt):
    if '\nSources:\n' in prompt:
        return response_for(json.loads(prompt.split('\nSources:\n', 1)[1]))
    return '```json\n{"final_answer":"ok"}\n```'


class IterationSeventeenTests(unittest.TestCase):
    def test_discovery_cold_start_and_extraction(self):
        for cls in SYSTEMS:
            obj = load_memory_system(cls.__module__.rsplit('.', 1)[1], scripted)
            self.assertIs(type(obj), cls)
            state = obj.get_state()
            answer, meta = obj.predict('new facts')
            self.assertEqual(answer, 'ok')
            self.assertEqual(meta['llm_calls'], 1)
            self.assertEqual(meta['memory_context_chars'], 0)
            self.assertEqual(state, obj.get_state())

    def test_checkpoint_learning_dedup_and_index_invalidation(self):
        for cls in SYSTEMS:
            obj = cls(scripted); obj.learn_from_batch(records())
            expected = obj._context('actor1 moves parcel1')
            state = obj.get_state(); obj.learn_from_batch(records())
            self.assertEqual(state, obj.get_state())
            self.assertNotIn('UNVERIFIED_ONLY', expected[0])
            restored = cls(scripted); restored.set_state(state)
            self.assertEqual(restored._context('actor1 moves parcel1'), expected)
            self.assertEqual(restored.get_state(), state)
            restored.learn_from_batch([dict(input='new input', ground_truth='new label')])
            self.assertIn('new label', [c['target'] for c in restored._ensure_cards()[0]])
            restored.set_state('{"examples":[]}')
            self.assertEqual(restored.predict('empty')[1]['memory_context_chars'], 0)

    def test_density_subtracts_generic_population_affinity_and_keeps_tail(self):
        order = _calibrated_order([0.6, 0.5, 0.4], [0, 0, 0], [0.6, 0.1, 0])
        self.assertEqual(order, [1, 0, 2])
        self.assertEqual(sorted(order), [0, 1, 2])
        self.assertEqual(_calibrated_order([0.3, 0.1], [0, 0], [0, 0]), [0, 1])
        obj = DensityCalibratedMemory(scripted)
        obj.learn_from_batch(records(8) + [dict(input='new wrapper', ground_truth='different',
                                             metadata={'raw_question': records(1)[0]['metadata']['raw_question']})])
        _, index = obj._ensure_cards()
        ids = list({example_text(ex): i for i, ex in enumerate(obj.examples)}.values())
        for i, vector in enumerate(obj._factor_vectors):
            self.assertAlmostEqual(obj._density[i], sum(dot(index.vectors[j], vector) for j in ids)/len(ids))

    def test_sibling_spans_are_exact_distributed_edits_not_rules(self):
        self.assertEqual(_edit_spans('prefix A middle B suffix', 'prefix X middle Y suffix'),
                         [{'this': 'A', 'neighbor': 'X'}, {'this': 'B', 'neighbor': 'Y'}])
        # Sequence matching may choose a different alignment; every reported
        # segment must remain an exact substring of its corresponding label.
        for row in _edit_spans('alpha beta omega', 'alpha gamma theta'):
            self.assertIn(row['this'], 'alpha beta omega')
            self.assertIn(row['neighbor'], 'alpha gamma theta')
        obj = AnswerSiblingMemory(scripted); obj.learn_from_batch(records(8))
        context, _, selected = obj._context('move parcel')
        self.assertTrue(obj._siblings)
        self.assertIn('may also apply independently', context)
        for i in selected:
            if i in obj._siblings:
                self.assertIn(obj._siblings[i], context)

    def test_relation_parser_validates_every_source_and_exact_nonoverlapping_roles(self):
        obj = RelationFrameMemory(scripted)
        # Build payload without teaching, to isolate parsing.
        obj.set_state(json.dumps({'examples': [dict(input=r['input'], target=r['ground_truth'],
                                                  raw_question=r['metadata']['raw_question']) for r in records(16)]}))
        payload = _relation_payload(obj.examples, list(range(16)))
        good = json.loads(response_for(payload))
        parsed = _parse_relations(json.dumps(good), payload)
        self.assertEqual(len(parsed), 16)
        for frame in parsed.values():
            self.assertIn('condition', frame['roles'])
        mutations = [
            lambda d: d['relations'].pop(),
            lambda d: d['relations'][0].update(source_id=True),
            lambda d: d['relations'][0].update(predicate='invented'),
            lambda d: d['relations'][0].update(object=d['relations'][0]['subject']),
            lambda d: d['relations'][0].update(condition='invented qualifier'),
            lambda d: d['relations'].append(d['relations'][0]),
        ]
        for mutate in mutations:
            bad = copy.deepcopy(good); mutate(bad)
            self.assertIsNone(_parse_relations(json.dumps(bad), payload))
        good['relations'][0].update(quote='', subject='', predicate='', object='', condition='')
        self.assertEqual(len(_parse_relations(json.dumps(good), payload)), 15)

    def test_role_learning_failure_is_consumed_and_bridge_remains_available(self):
        for failure in ('{}', RuntimeError('teacher unavailable')):
            calls = []
            def llm(prompt):
                calls.append(prompt)
                if isinstance(failure, Exception): raise failure
                return failure
            obj = RelationFrameMemory(llm); obj.learn_from_batch(records(32))
            self.assertEqual(obj._learning_calls, 2)
            self.assertEqual(obj._learning_failures, 2)
            self.assertEqual(obj._attempted_sources, 32)
            self.assertEqual(obj.relations, {})
            self.assertTrue(obj._context('moves parcel')[0])
            restored = RelationFrameMemory(llm); restored.set_state(obj.get_state())
            restored.learn_from_batch(records(32))
            self.assertEqual(len(calls), 2)

    def test_role_learning_streaming_matches_batch_and_revalidates_stored_offsets(self):
        obj = RelationFrameMemory(scripted); obj.learn_from_batch(records(32))
        streamed = RelationFrameMemory(scripted)
        for row in records(32): streamed.learn_from_batch([row])
        self.assertEqual(obj.get_state(), streamed.get_state())
        self.assertEqual(len(obj.relations), 32)
        context = obj._context('moves parcel')[0]
        self.assertIn('Quoted role values', context)
        self.assertIn('while rain', context)
        bad = json.loads(obj.get_state())
        bad['relations']['0']['roles']['subject'] = [-1, 3]
        restored = RelationFrameMemory(scripted); restored.set_state(json.dumps(bad))
        self.assertNotIn(0, restored.relations)
        self.assertEqual(len(restored.relations), 31)

    def test_concurrent_predictions_preserve_state_and_local_metadata(self):
        for cls in SYSTEMS:
            obj = cls(scripted); obj.learn_from_batch(records())
            state = obj.get_state()
            with ThreadPoolExecutor(max_workers=4) as executor:
                answers = list(executor.map(obj.predict, ['moves parcel', 'keep parcel'] * 4))
            self.assertTrue(all(answer == 'ok' and meta['memory_context_chars'] <= 30000 for answer, meta in answers))
            self.assertEqual(obj.get_state(), state)


if __name__ == '__main__':
    unittest.main()
