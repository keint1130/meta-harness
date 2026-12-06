"""Mechanism and lifecycle checks; scripted responses never evaluate a solver."""

import json
import unittest
from concurrent.futures import ThreadPoolExecutor

from text_classification.agents.support_signature_memory import (
    SupportSignatureMemory, _signature_scores, _signature_order)
from text_classification.agents.rehearsed_quote_memory import RehearsedQuoteMemory
from text_classification.agents.cross_examined_memory import (
    CrossExaminedMemory, _exam_tasks, _parse_procedure, _parse_exam)
from text_classification.inner_loop import load_memory_system
from text_classification.memory_features import example_text

SYSTEMS = (SupportSignatureMemory, RehearsedQuoteMemory, CrossExaminedMemory)


def records(n=40):
    return [dict(input=f'Wrapper: {"positive" if i % 2 else "negative"} item {i}. Shared context. End',
                 ground_truth='A' if i % 2 else 'B', prediction='unverified', was_correct=False,
                 metadata={'raw_question': f'{"positive" if i % 2 else "negative"} item {i}. Shared context.'})
            for i in range(n)]


def scripted(prompt):
    if '\nTeaching sources:\n' in prompt:
        sources = json.loads(prompt.split('\nTeaching sources:\n', 1)[1])
        return json.dumps({'instruction': 'Apply the distinguishing condition to the facts.',
                           'anchors': [{'source_id': row['source_id'], 'quote': row['text'][:260]}
                                       for row in sources]})
    if '\nExam sources:\n' in prompt:
        sources = json.loads(prompt.split('\nExam sources:\n', 1)[1])
        component = json.loads(prompt.split('\nComponent: ', 1)[1].split('\n', 1)[0])
        return json.dumps({'decisions': [{'source_id': row['source_id'],
                           'present': ('positive' in row['text']) == (component == 'A')}
                                        for row in sources]})
    return '```json\n{"final_answer":"ok"}\n```'


class IterationEighteenTests(unittest.TestCase):
    def test_discovery_cold_start_checkpoint_and_parallel_prediction(self):
        for cls in SYSTEMS:
            obj = load_memory_system(cls.__module__.rsplit('.', 1)[1], scripted)
            self.assertIs(type(obj), cls)
            self.assertEqual(obj.predict('new facts')[0], 'ok')
            self.assertEqual(obj.get_context_length(), 0)
            obj.learn_from_batch(records())
            state = obj.get_state()
            obj.learn_from_batch(records())
            self.assertEqual(obj.get_state(), state)
            context = obj._context('positive item 33')
            self.assertLessEqual(len(context[0]), 30000)
            self.assertNotIn('unverified', context[0])
            clone = cls(scripted); clone.set_state(state)
            self.assertEqual(clone.get_state(), state)
            self.assertEqual(clone._context('positive item 33'), context)
            with ThreadPoolExecutor(4) as pool:
                results = list(pool.map(clone.predict, ['new positive facts'] * 8))
            self.assertTrue(all(answer == 'ok' and meta['llm_calls'] == 1 for answer, meta in results))
            self.assertEqual(clone.get_state(), state)
            clone.learn_from_batch([dict(input='fresh facts', ground_truth='fresh answer')])
            self.assertIn('fresh answer', [c['target'] for c in clone._ensure_cards()[0]])
            clone.set_state('{"examples":[]}')
            self.assertEqual(clone.predict('empty')[1]['memory_context_chars'], 0)
            self.assertEqual(clone.predict('empty')[1].get('num_examined_procedures', 0), 0)

    def test_correlated_features_have_one_vote_and_tail_is_preserved(self):
        mapping = {'a': 0, 'b': 0, 'c': 1}
        associations = [[(0, 1.0)], [(1, 1.0)]]
        self.assertEqual(_signature_scores({'a': .3, 'b': .2, 'c': .4}, mapping, associations, 3), [.3, .4, 0])
        self.assertEqual(_signature_scores({'a': .3, 'c': .4}, mapping, associations, 3), [.3, .4, 0])
        self.assertEqual(_signature_order([.3, .2, .1], [0, 0, 0], [0, 0, 0]), [0, 1, 2])
        self.assertEqual(sorted(_signature_order([.3, .2, .1], [0, 0, 0], [0, 1, 0])), [0, 1, 2])
        obj = SupportSignatureMemory(scripted); obj.learn_from_batch(records(8))
        obj._ensure_cards(); expected = obj._signature_associations
        extra = records(1)[0].copy(); extra['input'] = 'different wrapper'; extra['ground_truth'] = 'B'
        obj.learn_from_batch([extra]); obj._ensure_cards()
        # Same raw source with the same target is deduplicated before population voting.
        self.assertEqual(obj._signature_associations, expected)

    def test_rehearsal_never_credits_same_raw_source(self):
        obj = RehearsedQuoteMemory(scripted)
        obj.learn_from_batch([dict(input='same raw', ground_truth='A'),
                              dict(input='another wrapper', ground_truth='A;B', metadata={'raw_question':'same raw'}),
                              dict(input='third wrapper', ground_truth='B;C', metadata={'raw_question':'same raw'})])
        cards, _ = obj._ensure_cards()
        self.assertTrue(all(card['rehearsal_ap'] is None for card in cards))
        obj = RehearsedQuoteMemory(scripted); obj.learn_from_batch(records())
        cards, _ = obj._ensure_cards()
        self.assertTrue(any(card['rehearsal_ap'] is not None for card in cards))
        for card in cards:
            self.assertIn(card['input'], example_text(obj.examples[card['source']]))
            self.assertEqual(card['source_bundle'], obj.examples[card['source']]['target'])

    def test_exam_sources_are_independent_and_blind(self):
        obj = CrossExaminedMemory(scripted)
        obj.learn_from_batch(records())
        self.assertEqual(len(obj._procedures), 2)
        self.assertEqual(obj._teaching_cursor, 32)
        for task in _exam_tasks(obj.examples, set()):
            ids = task['teach'] + task['exam']
            self.assertEqual(len({example_text(obj.examples[i]) for i in ids}), 8)
        for proc in obj._procedures.values():
            self.assertEqual(len(set(proc['exam_source_ids'])), 4)
        prompts = []
        def capture(prompt):
            prompts.append(prompt)
            return scripted(prompt)
        clone = CrossExaminedMemory(capture); clone.learn_from_batch(records())
        exams = [p for p in prompts if '\nExam sources:\n' in p]
        self.assertEqual(len(exams), 2)
        for prompt in exams:
            sources = json.loads(prompt.split('\nExam sources:\n', 1)[1])
            self.assertTrue(all(set(row) == {'source_id', 'text'} for row in sources))

    def test_strict_schema_and_unanimous_admission(self):
        with self.assertRaises(ValueError):
            _parse_exam('{"decisions":[{"source_id":1,"present":"true"}]}', [1])
        with self.assertRaises(ValueError):
            _parse_exam('{"decisions":[{"source_id":true,"present":true}]}', [1])
        with self.assertRaises(ValueError):
            _parse_exam('{"decisions":[{"source_id":1,"present":true},{"source_id":1,"present":false}]}', [1, 2])
        with self.assertRaises(ValueError):
            _parse_procedure(json.dumps({'instruction':'test', 'anchors':[{'source_id':1,'quote':'invented'}]}),
                             [{'source_id':1,'text':'actual text'}])
        def almost(prompt):
            response = scripted(prompt)
            if '\nExam sources:\n' in prompt:
                obj = json.loads(response); obj['decisions'][0]['present'] = not obj['decisions'][0]['present']
                return json.dumps(obj)
            return response
        obj = CrossExaminedMemory(almost); obj.learn_from_batch(records())
        self.assertFalse(obj._procedures)
        self.assertEqual(obj._exam_rejections, 2)
        self.assertEqual(obj._context('facts')[0].count('Cross-examined generated advice'), 0)

    def test_learning_prefix_equivalence_failure_consumption_and_restore_validation(self):
        batch = CrossExaminedMemory(scripted); batch.learn_from_batch(records(64))
        stream = CrossExaminedMemory(scripted)
        for row in records(64):
            stream.learn_from_batch([row])
        self.assertEqual(batch.get_state(), stream.get_state())
        calls = []
        def fail(prompt):
            calls.append(prompt)
            raise RuntimeError('teaching unavailable')
        obj = CrossExaminedMemory(fail); obj.learn_from_batch(records())
        self.assertEqual(len(calls), 2)
        clone = CrossExaminedMemory(fail); clone.set_state(obj.get_state()); clone.learn_from_batch(records())
        self.assertEqual(len(calls), 2)
        state = json.loads(batch.get_state())
        for procedure in state['procedures'].values():
            procedure['anchors'][0]['quote'] = 'fabricated citation'
        clone.set_state(json.dumps(state))
        self.assertFalse(clone._procedures)


if __name__ == '__main__':
    unittest.main()
