"""Focused mechanism checks with scripted LLM calls; no benchmarks."""

import copy
import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from text_classification.agents.evidence_tape_memory import EvidenceTapeMemory
from text_classification.agents.singleton_episode_memory import SingletonEpisodeMemory
from text_classification.agents.contrast_question_memory import (
    ContrastQuestionMemory, _parse_questions, _teaching_triples,
)
from text_classification.inner_loop import load_memory_system
from text_classification.memory_features import example_text

SYSTEMS = (EvidenceTapeMemory, SingletonEpisodeMemory, ContrastQuestionMemory)


def records(n=32):
    return [dict(input=f'Instruction\nshared amber action {i}. independent cobalt condition.\nEnd',
                 ground_truth=['alpha;beta', 'alpha;gamma', 'beta', 'delta'][i % 4],
                 prediction='UNVERIFIED_ONLY', was_correct=False,
                 metadata={'raw_question': f'shared amber action {i}. independent cobalt condition.'})
            for i in range(n)]


def response_for(supplied):
    return json.dumps({'questions': [
        {'component': row['component'], 'question': 'Is the distinguishing condition supported?',
         'anchors': [{'source': source['source'], 'quote': source['quote']}
                     for source in row['positives'] + [row['absent']]]}
        for row in supplied]})


def scripted(prompt):
    if '\nContrasts:\n' in prompt:
        supplied = json.loads(prompt.split('\nContrasts:\n', 1)[1].split('\nReturn JSON:', 1)[0])
        return response_for(supplied)
    return '```json\n{"final_answer":"ok"}\n```'


class IterationSixteenTests(unittest.TestCase):
    def test_cold_start_discovery_and_extraction(self):
        for cls in SYSTEMS:
            obj = load_memory_system(cls.__module__.rsplit('.', 1)[1], scripted)
            self.assertIs(type(obj), cls)
            before = obj.get_state()
            answer, meta = obj.predict('new facts')
            self.assertEqual(answer, 'ok')
            self.assertEqual(meta['llm_calls'], 1)
            self.assertEqual(meta['memory_context_chars'], 0)
            self.assertEqual(obj.get_state(), before)

    def test_verified_deduplicated_learning_checkpoint_and_invalidation(self):
        for cls in SYSTEMS:
            obj = cls(scripted)
            obj.learn_from_batch(records())
            expected = obj._context('shared amber')
            state = obj.get_state()
            obj.learn_from_batch(records())
            self.assertEqual(obj.get_state(), state)
            self.assertNotIn('UNVERIFIED_ONLY', expected[0])
            restored = cls(scripted)
            restored.set_state(state)
            self.assertEqual(restored._context('shared amber'), expected)
            restored.learn_from_batch([dict(input='new separate condition', ground_truth='epsilon')])
            self.assertIn('epsilon', [c['target'] for c in restored._ensure_cards()[0]])
            restored.set_state('{"examples":[]}')
            self.assertEqual(restored.predict('empty')[1]['memory_context_chars'], 0)

    def test_fact_tape_has_closed_references_and_facts_precede_mappings(self):
        obj = EvidenceTapeMemory(scripted)
        obj.learn_from_batch(records(8))
        context, _, selected = obj._context('amber cobalt')
        before, after = context.split('\n\nVerified answer mappings:\n')
        cards, _ = obj._ensure_cards()
        for i in selected:
            self.assertIn(f'E{i} partial source quotation:', before)
            self.assertIn(f'E{i} component ', after)
            self.assertIn(cards[i]['input'], example_text(obj.examples[cards[i]['source']]))
        self.assertNotIn(' COMPLETE answer ', before)
        with patch('text_classification.agents.evidence_tape_memory.MAX_CHARS', 200):
            context, _, selected = obj._context('amber cobalt')
            self.assertLessEqual(len(context), 200)
            if selected:
                facts, mappings = context.split('\n\nVerified answer mappings:\n')
                for i in selected:
                    self.assertIn(f'E{i} partial source quotation:', facts)
                    self.assertIn(f'E{i} component ', mappings)

    def test_singletons_require_distinct_raw_sources_to_consolidate(self):
        obj = SingletonEpisodeMemory(scripted)
        obj.learn_from_batch([dict(input='prefix RAW suffix', ground_truth='alpha;beta',
                                   metadata={'raw_question': 'RAW'})])
        obj._ensure_cards()
        self.assertEqual(obj._singleton_components, {'alpha;beta'})
        # Repeated raw text with a different wrapper and answer does not establish
        # independent support. The second recurrent list also infers its syntax.
        obj.learn_from_batch([dict(input='other RAW suffix', ground_truth='alpha;gamma',
                                   metadata={'raw_question': 'RAW'})])
        obj._ensure_cards()
        self.assertIn('alpha', obj._singleton_components)
        obj.learn_from_batch([dict(input='distinct evidence', ground_truth='alpha')])
        obj._ensure_cards()
        self.assertNotIn('alpha', obj._singleton_components)
        self.assertIn('beta', obj._singleton_components)
        _, meta = obj.predict('RAW')
        for source in meta['intact_episode_sources']:
            self.assertIn(example_text(obj.examples[source]), obj.get_last_prompt_info()['prompt_text'])

    def test_singleton_oversize_episode_falls_back_without_truncation(self):
        obj = SingletonEpisodeMemory(scripted)
        obj.learn_from_batch([dict(input='short fact. ' + 'x' * 35000, ground_truth='alpha')])
        _, meta = obj.predict('short fact')
        self.assertEqual(meta['intact_episode_sources'], [])
        self.assertEqual(meta['covered_components'], ['alpha'])
        self.assertLessEqual(meta['memory_context_chars'], 30000)

    def test_teaching_triples_preserve_positive_absent_and_raw_independence(self):
        obj = ContrastQuestionMemory(scripted)
        obj.learn_from_batch(records())
        supplied = _teaching_triples(obj.examples, set())
        self.assertTrue(supplied)
        for row in supplied:
            positives = row['positives']; absent = row['absent']
            self.assertNotEqual(example_text(obj.examples[positives[0]['source']]),
                                example_text(obj.examples[positives[1]['source']]))
            self.assertNotIn(row['component'], absent['complete_answer'].split(';'))
            for source in positives:
                self.assertIn(row['component'], source['complete_answer'].split(';'))
            for source in positives + [absent]:
                self.assertIn(source['quote'], example_text(obj.examples[source['source']]))

    def test_question_schema_rejects_bad_or_incomplete_anchor_batches(self):
        obj = ContrastQuestionMemory(scripted)
        obj.learn_from_batch(records(8))
        supplied = _teaching_triples(obj.examples, set())
        valid = json.loads(response_for(supplied))
        self.assertEqual(len(_parse_questions(json.dumps(valid), supplied)), len(supplied))
        for modify in (
            lambda p: p['questions'].pop(),
            lambda p: p['questions'][0].update(question='a declarative rule'),
            lambda p: p['questions'][0].update(question='x' * 501 + '?'),
            lambda p: p['questions'][0]['anchors'][0].update(source=True),
            lambda p: p['questions'][0]['anchors'][0].update(quote='invented quote'),
            lambda p: p['questions'][0]['anchors'].__setitem__(1, p['questions'][0]['anchors'][0]),
        ):
            bad = copy.deepcopy(valid)
            modify(bad)
            self.assertEqual(_parse_questions(json.dumps(bad), supplied), [])

    def test_failed_learning_attempts_are_checkpointed_and_replay_safe(self):
        for failure in ('{}', RuntimeError('teacher unavailable')):
            calls = []
            def llm(prompt):
                calls.append(prompt)
                if isinstance(failure, Exception):
                    raise failure
                return failure
            obj = ContrastQuestionMemory(llm)
            obj.learn_from_batch(records())
            self.assertEqual(obj._learning_calls, 1)
            self.assertEqual(obj._learning_failures, 1)
            self.assertTrue(obj._context('amber')[0])
            restored = ContrastQuestionMemory(llm)
            restored.set_state(obj.get_state())
            restored.learn_from_batch(records())
            self.assertEqual(len(calls), 1)
            self.assertEqual(restored._question_cursor, 32)

    def test_batch_and_stream_teaching_match_and_predictions_do_not_mutate(self):
        obj = ContrastQuestionMemory(scripted)
        obj.learn_from_batch(records(64))
        streamed = ContrastQuestionMemory(scripted)
        for row in records(64):
            streamed.learn_from_batch([row])
        self.assertEqual(obj.get_state(), streamed.get_state())
        self.assertTrue(obj.questions)
        for cls in SYSTEMS:
            obj = cls(scripted)
            obj.learn_from_batch(records())
            state = obj.get_state()
            with ThreadPoolExecutor(max_workers=3) as pool:
                outcomes = list(pool.map(obj.predict, ['amber', 'cobalt', 'other']))
            self.assertEqual(obj.get_state(), state)
            for answer, meta in outcomes:
                self.assertEqual(answer, 'ok')
                self.assertLessEqual(meta['memory_context_chars'], 30000)


if __name__ == '__main__':
    unittest.main()
