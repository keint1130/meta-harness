import importlib
import inspect
import json
import hashlib
import unittest
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from text_classification.agents.determinant_memory import DeterminantMemory
from text_classification.agents.kernel_residual_memory import KernelResidualMemory
from text_classification.agents.cue_certificate_memory import CueCertificateMemory
from text_classification.agents.semantic_slot_memory import SemanticSlotMemory
from text_classification.memory_features import example_text, feature_counts
from text_classification.memory_system import MemorySystem


SYSTEMS = (KernelResidualMemory, CueCertificateMemory, SemanticSlotMemory)


def episodes():
    return [{'input': f'{color} signal with independent detail {i}.',
             'target': label}
            for i, (color, label) in enumerate(
                [('crimson', 'alpha')] * 8 + [('azure', 'beta')] * 8)]


def restore(cls, llm=lambda _: '{"final_answer":"novel"}', examples=None):
    m = cls(llm)
    m.set_state(json.dumps({'examples': episodes() if examples is None else examples}))
    return m


def annotation_llm(prompt):
    if 'Sources:\n' in prompt:
        cases = [json.loads(row) for row in prompt.split('Sources:\n')[1].split('\n\n')]
        return json.dumps({
            'slots': [{'id': 's0', 'question': 'What signal color is stated?'}],
            'records': [{'case_id': e['case_id'], 'facts': [{
                'slot': 's0', 'value': e['source'].split()[0],
                'quote': e['source'].split()[0]}]} for e in cases]})
    if 'Current source:\n' in prompt:
        source = prompt.split('Current source:\n')[1]
        return json.dumps({'facts': [{'slot': 's0', 'value': source.split()[0],
                                     'quote': source.split()[0]}]})
    return '{"final_answer":"novel"}'


class InterfaceTests(unittest.TestCase):
    def test_discovery_and_cold_start(self):
        for cls in SYSTEMS:
            found = [obj for _, obj in inspect.getmembers(
                importlib.import_module(cls.__module__), inspect.isclass)
                if issubclass(obj, MemorySystem) and obj is not MemorySystem]
            self.assertEqual(found, [cls])
            calls = []
            m = cls(lambda p: calls.append(p) or '{"final_answer":"open"}')
            answer, meta = m.predict('unseen facts')
            self.assertEqual(answer, 'open')
            self.assertEqual(len(calls), 1)
            self.assertEqual(meta['retrieved_examples'], [])
            self.assertEqual(m.get_context_length(), 0)
            self.assertEqual(m.get_last_prompt_info()['prompt_text'], calls[-1])

    def test_verified_learning_roundtrip_and_reset(self):
        batch = [{'input': e['input'], 'ground_truth': e['target'],
                  'prediction': 'wrong', 'was_correct': False, 'metadata': {}}
                 for e in episodes()]
        for cls in SYSTEMS:
            m = cls(annotation_llm)
            m.learn_from_batch(batch)
            m.learn_from_batch(batch)
            self.assertEqual(len(m.examples), len(batch))
            state = m.get_state()
            clone = cls(annotation_llm)
            clone.set_state(state)
            self.assertEqual(json.loads(state), json.loads(clone.get_state()))
            self.assertEqual(m.predict('crimson signal new fact'),
                             clone.predict('crimson signal new fact'))
            self.assertNotIn('wrong', {e['target'] for e in clone.examples})
            clone.set_state('{"examples":[]}')
            self.assertEqual(clone.get_context_length(), 0)
            self.assertEqual(clone.predict('unknown')[1]['retrieved_examples'], [])

    def test_concurrent_predictions_do_not_change_state(self):
        for cls in SYSTEMS:
            m = restore(cls)
            if cls is SemanticSlotMemory:
                m.learn_from_batch([])
            state = m.get_state()
            def run(q):
                answer, meta = m.predict(q)
                return answer, meta, m.get_context_length()
            with ThreadPoolExecutor(max_workers=3) as pool:
                results = list(pool.map(run, ['crimson signal', 'azure signal', 'unseen']))
            self.assertEqual(m.get_state(), state)
            for answer, meta, chars in results:
                self.assertEqual(answer, 'novel')
                self.assertEqual(chars, meta['memory_context_chars'])

    def test_shape_repair_and_open_values(self):
        for cls in SYSTEMS:
            calls = []
            def llm(p):
                calls.append(p)
                return json.dumps({'final_answer': 'bad shape' if len(calls) == 1 else 'unseen'})
            m = restore(cls, llm)
            answer, meta = m.predict('crimson signal')
            self.assertEqual(answer, 'unseen')
            self.assertTrue(meta['repair_accepted'])
            self.assertEqual(len(calls), 2)


class KernelTests(unittest.TestCase):
    def test_centered_ridge_equation_and_source_deduplication(self):
        m = restore(KernelResidualMemory)
        rows, vectors, dual, labels = m._get_association()
        gram = np.array([[sum(a.get(t, 0) * w for t, w in b.items())
                          for b in vectors] for a in vectors])
        y = labels[rows]
        np.testing.assert_allclose((gram + np.eye(len(rows))) @ dual,
                                   y - y.mean(axis=0), atol=1e-10)
        m.set_state(json.dumps({'examples': m.examples + [dict(m.examples[0])]}))
        self.assertEqual(len(m._get_association()[0]), len(rows))
        m.learn_from_batch([{'input': m.examples[0]['input'], 'ground_truth': 'conflict',
                             'prediction': 'alpha', 'was_correct': False, 'metadata': {}}])
        self.assertNotIn(0, m._get_association()[0])

    def test_raw_anchors_and_zero_overlap_fallback(self):
        m = restore(KernelResidualMemory)
        q = 'crimson signal new detail'
        scores = m._get_index().scores(q)
        raw = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
        self.assertEqual(m._rank(q, scores)[:2], raw[:2])
        zero = m._get_index().scores('ZZZZZZ')
        self.assertFalse(any(zero))
        self.assertEqual(m._rank('ZZZZZZ', zero), list(range(len(zero))))
        self.assertEqual(m._association_relevance({}, [0.0] * len(zero)), [0.0] * len(zero))


class CertificateTests(unittest.TestCase):
    def test_counterexample_revokes_certificate(self):
        m = restore(CueCertificateMemory)
        cards = m._get_certificates()
        self.assertTrue(any(c['component'] == 'alpha' and c['cue'] == 'w:crimson'
                            for c in cards))
        m.learn_from_batch([{'input': 'crimson but counterexample new',
                             'ground_truth': 'beta', 'prediction': 'alpha',
                             'was_correct': False, 'metadata': {}}])
        self.assertFalse(any(c['component'] == 'alpha' and c['cue'] == 'w:crimson'
                             for c in m._get_certificates()))

    def test_partition_support_and_duplicate_sources(self):
        examples = []
        for i in range(100):
            s = f'violet signal detail {i}'
            if int(hashlib.sha256(s.encode()).hexdigest(), 16) % 2 == 0:
                examples.append({'input': s, 'target': 'alpha'})
            if len(examples) == 5:
                break
        examples += [{'input': 'orange independent', 'target': 'beta'}]
        m = restore(CueCertificateMemory, examples=examples * 3)
        self.assertFalse(any(c['component'] == 'alpha' for c in m._get_certificates()))

    def test_exact_offsets_grounded_card_and_atomic_budget(self):
        m = restore(CueCertificateMemory)
        q = 'crimson signal independent detail'
        source = 'anticrimson pigment. This crimson signal is distinct.'
        span = m._cue_quote(source, 'w:crimson')
        self.assertEqual(source[span['start']:span['end']], span['quote'])
        self.assertIn('w:crimson', feature_counts(span['quote']))
        card = next(c for c in m._get_certificates() if c['cue'] == 'w:crimson')
        selected = card['sources'][:2]
        context = m._certificate_context(q, 'base', selected)
        self.assertIn('Literal cue certificate', context)
        self.assertLessEqual(len(context), 30000)
        self.assertEqual(m._certificate_context(q, 'x' * 30000, selected), 'x' * 30000)
        self.assertEqual(m._certificate_context(q, 'base', selected[:1]), 'base')


class SlotTests(unittest.TestCase):
    def test_grounding_schema_and_atomic_record_rejection(self):
        m = restore(SemanticSlotMemory)
        m.slot_schema = [{'id': 's0', 'question': 'What is the color?'}]
        fact = {'slot': 's0', 'value': 'red', 'quote': 'crimson'}
        self.assertTrue(m._validate_facts('crimson signal', [fact]))
        self.assertFalse(m._validate_facts('crimson crimson', [fact]))
        self.assertFalse(m._validate_facts('azure', [fact]))
        self.assertFalse(m._validate_facts('crimson signal', [fact, fact]))
        self.assertFalse(m._validate_schema([{'id': 'invented', 'question': 'what?'}]))

    def test_role_binding_and_no_query_target_exposure(self):
        m = restore(SemanticSlotMemory, annotation_llm)
        m.learn_from_batch([])
        self.assertTrue(m.slot_schema)
        m._query_slots('crimson signal unique')
        self.assertTrue(m._prompt_local.slot_projection_accepted)
        prompt = m.get_last_prompt_info()['prompt_text']
        self.assertNotIn('verified_answer', prompt)
        self.assertNotIn('alpha', prompt)
        a = [{'slot': 's0', 'value': 'red'}]
        b = [{'slot': 's1', 'value': 'red'}]
        self.assertNotEqual(m._slot_counts(a), m._slot_counts(b))
        q = 'crimson signal unique'
        scores = m._get_index().scores(q)
        raw = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
        self.assertEqual(m._rank(q, scores)[:2], raw[:2])

    def test_optional_projection_failure_exact_base_fallback(self):
        m = restore(SemanticSlotMemory, annotation_llm)
        m.learn_from_batch([])
        base = restore(DeterminantMemory)
        def llm(prompt):
            if 'Current source:\n' in prompt:
                raise RuntimeError('optional annotation unavailable')
            return '{"final_answer":"novel"}'
        m._llm = llm
        answer, meta = m.predict('crimson signal detail')
        self.assertEqual(answer, 'novel')
        self.assertTrue(meta['slot_projection_attempted'])
        self.assertFalse(meta['slot_projection_accepted'])
        self.assertEqual(meta['retrieved_examples'], base.predict('crimson signal detail')[1]['retrieved_examples'])

    def test_learning_schedule_and_unrequested_record_rejection(self):
        calls = []
        def bad_llm(p):
            calls.append(p)
            return json.dumps({'slots': [{'id': 's0', 'question': 'What color?'}],
                               'records': [{'case_id': 9999, 'facts': []}]})
        m = restore(SemanticSlotMemory, bad_llm)
        m.learn_from_batch([])
        m.learn_from_batch([])
        self.assertEqual(len(calls), 1)
        self.assertEqual(m.next_slot_checkpoint, 32)
        self.assertEqual(m.slot_records, {})
        self.assertEqual(m.slot_schema, [])

    def test_projection_plus_solver_plus_one_repair_accounting(self):
        m = restore(SemanticSlotMemory, annotation_llm)
        m.learn_from_batch([])
        calls = []
        def llm(p):
            calls.append(p)
            if 'Current source:\n' in p:
                return annotation_llm(p)
            return json.dumps({'final_answer': 'bad shape' if len(calls) == 2 else 'open'})
        m._llm = llm
        answer, meta = m.predict('crimson signal unique')
        self.assertEqual(answer, 'open')
        self.assertEqual(len(calls), 3)
        self.assertTrue(meta['repair_accepted'])
        schema_chars = len(json.dumps(m.slot_schema, ensure_ascii=False))
        self.assertEqual(meta['memory_context_chars'], meta['solver_memory_context_chars'] + schema_chars)
        self.assertEqual(m.get_context_length(), meta['memory_context_chars'])
        self.assertLessEqual(meta['solver_memory_context_chars'], 30000)


if __name__ == '__main__':
    unittest.main()
