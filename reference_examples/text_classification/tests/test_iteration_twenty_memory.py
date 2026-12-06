import importlib
import inspect
import json
import unittest
from concurrent.futures import ThreadPoolExecutor

from text_classification.agents.active_search_memory import ActiveSearchMemory
from text_classification.agents.case_reference_memory import CaseReferenceMemory
from text_classification.agents.determinant_memory import DeterminantMemory
from text_classification.agents.passage_transport_memory import PassageTransportMemory
from text_classification.memory_features import example_text
from text_classification.memory_system import MemorySystem


SYSTEMS = (PassageTransportMemory, ActiveSearchMemory, CaseReferenceMemory)


def examples():
    return [
        {'input': f'Task:\nneedle fact {i}. Independent detail {i % 3}.\nAnswer.',
         'raw_question': f'needle fact {i}. Independent detail {i % 3}.',
         'target': 'alpha' if i % 2 else 'beta'}
        for i in range(12)
    ]


def restore(cls, llm=lambda _: '{"final_answer":"novel"}'):
    memory = cls(llm)
    memory.set_state(json.dumps({'examples': examples()}))
    return memory


def memory_chars(prompt):
    if 'Reference memory:\n' not in prompt:
        return 0
    return len(prompt.split('Reference memory:\n', 1)[1].split('\n\nProblem:', 1)[0])


class InterfaceTests(unittest.TestCase):
    def test_discovery_cold_start_and_tracking(self):
        for cls in SYSTEMS:
            found = [obj for _, obj in inspect.getmembers(
                importlib.import_module(cls.__module__), inspect.isclass)
                if issubclass(obj, MemorySystem) and obj is not MemorySystem]
            self.assertEqual(found, [cls])
            calls = []
            memory = cls(lambda p: calls.append(p) or '{"final_answer":"open"}')
            answer, metadata = memory.predict('new question')
            self.assertEqual(answer, 'open')
            self.assertEqual(len(calls), 1)
            self.assertEqual(metadata['retrieved_examples'], [])
            self.assertEqual(memory.get_last_prompt_info()['prompt_text'], calls[-1])

    def test_verified_learning_roundtrip_and_cache_reset(self):
        batch = [dict(input=e['input'], ground_truth=e['target'], prediction='incorrect',
                      was_correct=False, metadata={'raw_question': e['raw_question']})
                 for e in examples()]
        for cls in SYSTEMS:
            memory = cls(lambda _: '{"final_answer":"novel"}')
            memory.learn_from_batch(batch)
            memory.learn_from_batch(batch)
            self.assertEqual(len(memory.examples), len(batch))
            state = memory.get_state()
            context = memory._context('needle fact 4. Independent detail 1.')
            clone = cls(lambda _: '{"final_answer":"novel"}')
            clone.set_state(state)
            self.assertEqual(context, clone._context('needle fact 4. Independent detail 1.'))
            self.assertNotIn('incorrect', {e['target'] for e in memory.examples})
            clone.set_state('{"examples":[]}')
            self.assertEqual(clone.get_context_length(), 0)
            self.assertEqual(clone.predict('unknown')[1]['retrieved_examples'], [])

    def test_concurrent_queries_leave_state_unchanged_and_account_per_thread(self):
        for cls in SYSTEMS:
            memory = restore(cls)
            state = memory.get_state()

            def run(q):
                answer, metadata = memory.predict(q)
                return answer, metadata, memory.get_context_length()

            with ThreadPoolExecutor(max_workers=3) as pool:
                outputs = list(pool.map(run, ['needle fact 1', 'needle fact 7. More facts.', 'unseen']))
            for answer, metadata, length in outputs:
                self.assertEqual(answer, 'novel')
                self.assertEqual(length, metadata['memory_context_chars'])
            self.assertEqual(memory.get_state(), state)


class TransportTests(unittest.TestCase):
    def test_exact_matching_handles_greedy_trap_and_unit_capacity(self):
        score = PassageTransportMemory._matching_score
        self.assertAlmostEqual(score([[0.9, 0.8], [0.85, 0.0]]), 0.825)
        self.assertAlmostEqual(score([[1.0], [1.0]]), 0.5)
        self.assertEqual(score([]), 0.0)
        self.assertEqual(score([[]]), 0.0)
        self.assertEqual(score([[0, 0], [0, 0]]), 0.0)

    def test_single_facet_preserves_base_and_multi_facet_keeps_raw_anchors(self):
        memory = restore(PassageTransportMemory)
        base = restore(DeterminantMemory)
        query = 'needle fact 4'
        scores = memory._get_index().scores(query)
        self.assertEqual(memory._rank(query, scores), base._rank(query, scores))
        query = 'needle fact 4. Independent detail 2.'
        scores = memory._get_index().scores(query)
        rank = memory._rank(query, scores)
        anchors = sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:2]
        self.assertEqual(rank[:2], anchors)
        self.assertEqual(sorted(rank), list(range(len(examples()))))
        self.assertIsNotNone(memory._transport_vectors)
        memory.learn_from_batch([{'input': 'different source', 'ground_truth': 'gamma'}])
        self.assertIsNone(memory._transport_vectors)

    def test_many_query_passages_are_bounded_and_empty_overlap_is_neutral(self):
        memory = restore(PassageTransportMemory)
        memory._transport_scores(' '.join(f'needle fact {i}.' for i in range(20)))
        self.assertEqual(memory._prompt_local.transport_facets, 6)
        self.assertIsNone(memory._transport_scores('zzzz. xxxx.'))


class SearchTests(unittest.TestCase):
    def test_request_grounding_source_exclusion_and_atomic_budget(self):
        memory = restore(ActiveSearchMemory)
        query = 'needle unresolved fact'
        context, supplied = memory._context(query)
        for request in ('unknown quote', '', 'n' * 401):
            self.assertEqual(memory._acquire(query, context, supplied, request), (context, []))
        self.assertEqual(memory._acquire('needle needle', context, supplied, 'needle'), (context, []))
        augmented, acquired = memory._acquire(query, context, supplied, 'needle')
        self.assertEqual(len(acquired), 1)
        self.assertTrue(augmented.startswith(context + '\n\n'))
        self.assertNotIn(example_text(memory.examples[acquired[0]]),
                         {example_text(memory.examples[i]) for i in supplied})
        self.assertLessEqual(len(augmented), 30000)
        self.assertEqual(memory._acquire(query, 'x' * 30000, supplied, 'needle'), ('x' * 30000, []))

    def test_acquisition_fresh_solve_and_cumulative_context(self):
        calls = []

        def llm(prompt):
            calls.append(prompt)
            return (json.dumps({'reasoning': 'PRIVATE_PROVISIONAL_DRAFT',
                                'final_answer': 'provisional', 'memory_search': 'needle'})
                    if len(calls) == 1 else '{"final_answer":"beta"}')

        memory = restore(ActiveSearchMemory, llm)
        answer, meta = memory.predict('Task:\nneedle unresolved fact\nAnswer.')
        self.assertEqual(answer, 'beta')
        self.assertEqual(meta['prediction_calls'], len(calls))
        self.assertEqual(len(calls), 2)
        self.assertNotIn('PRIVATE_PROVISIONAL_DRAFT', calls[1])
        self.assertTrue(meta['search_accepted'])
        self.assertEqual(meta['memory_context_chars'], sum(map(memory_chars, calls)))

    def test_failed_search_retains_initial_and_shape_repair_has_three_call_ceiling(self):
        calls = []

        def failing(prompt):
            calls.append(prompt)
            if len(calls) == 1:
                return '{"final_answer":"alpha","memory_search":"needle"}'
            raise RuntimeError('optional search failed')

        memory = restore(ActiveSearchMemory, failing)
        answer, meta = memory.predict('needle unresolved fact')
        self.assertEqual(answer, 'alpha')
        self.assertFalse(meta['search_accepted'])
        self.assertEqual(meta['prediction_calls'], 2)
        outputs = iter(['{"final_answer":"alpha","memory_search":"needle"}',
                        '{"final_answer":"invalid whitespace"}', '{"final_answer":"beta"}'])
        memory = restore(ActiveSearchMemory, lambda _: next(outputs))
        answer, meta = memory.predict('needle unresolved fact')
        self.assertEqual(answer, 'beta')
        self.assertTrue(meta['repair_accepted'])
        self.assertEqual(meta['prediction_calls'], 3)


class ReferenceTests(unittest.TestCase):
    def test_only_supplied_ids_decode_and_literal_mode_preserves_values(self):
        memory = restore(CaseReferenceMemory)
        selected = [2, 5]
        response = json.dumps({'answer_mode': 'case_reference', 'final_answer': '5'})
        self.assertEqual(memory._decode_reference(response, selected), ('alpha', 5, False))
        for value in ('0', '-1', '05', 'invented'):
            response = json.dumps({'answer_mode': 'case_reference', 'final_answer': value})
            self.assertEqual(memory._decode_reference(response, selected), ('', None, True))
        self.assertEqual(memory._decode_reference('{"answer_mode":"literal","final_answer":"5"}', selected),
                         ('5', None, False))
        self.assertEqual(memory._decode_reference('{"final_answer":"new combination"}', selected),
                         ('new combination', None, False))

    def test_reference_is_decoded_before_shape_check(self):
        memory = restore(CaseReferenceMemory)
        query = 'needle fact 4'
        _, supplied = memory._context(query)
        chosen = supplied[0]
        memory._llm = lambda _: json.dumps({'answer_mode': 'case_reference', 'final_answer': str(chosen)})
        answer, meta = memory.predict(query)
        self.assertEqual(answer, memory.examples[chosen]['target'])
        self.assertEqual(meta['answer_reference'], chosen)
        self.assertEqual(meta['prediction_calls'], 1)

    def test_invalid_reference_review_and_failure_never_leak_reference_as_answer(self):
        calls = []
        outputs = iter(['{"answer_mode":"case_reference","final_answer":"999"}',
                        '{"answer_mode":"literal","final_answer":"novel"}'])
        memory = restore(CaseReferenceMemory, lambda p: calls.append(p) or next(outputs))
        answer, meta = memory.predict('needle fact 4')
        self.assertEqual(answer, 'novel')
        self.assertTrue(meta['repair_accepted'])
        self.assertEqual(meta['memory_context_chars'], sum(map(memory_chars, calls)))
        self.assertEqual(meta['prediction_calls'], 2)

        def failing(prompt):
            if 'Optional exact-answer' in prompt:
                return '{"answer_mode":"case_reference","final_answer":"999"}'
            raise RuntimeError('review failed')

        memory = restore(CaseReferenceMemory, failing)
        answer, meta = memory.predict('needle fact 4')
        self.assertEqual(answer, '')
        self.assertFalse(meta['repair_accepted'])


if __name__ == '__main__':
    unittest.main()
