import inspect
import json
import unittest
from concurrent.futures import ThreadPoolExecutor

from text_classification.agents.metric_window_memory import MetricWindowMemory
from text_classification.agents.output_contract_memory import OutputContractMemory
from text_classification.agents.provenance_scope_memory import ProvenanceScopeMemory
from text_classification.agents.stack_invariant_memory import StackInvariantMemory
from text_classification.agents.witness_panel_memory import WitnessPanelMemory
from text_classification.memory_features import example_text
from text_classification.memory_system import MemorySystem


SYSTEMS = (ProvenanceScopeMemory, StackInvariantMemory, WitnessPanelMemory)


def row(source, target):
    return dict(input=source, ground_truth=target, prediction='', was_correct=True, metadata={})


def stub(_):
    return '{"final_answer":"novel"}'


def examples():
    return [row(f'evidence distinctive_source_{i:03d} end', ['amber', 'cyan', 'violet'][i % 3])
            for i in range(24)]


def syntax_examples():
    return [row(f'syntax evidence source {i}', f'node({i})[value]') for i in range(24)]


class InterfaceTests(unittest.TestCase):
    def test_cold_start_calls_tracked_llm_once(self):
        for cls in SYSTEMS:
            calls = []
            memory = cls(lambda p: calls.append(p) or stub(p))
            answer, metadata = memory.predict('new problem')
            self.assertEqual(answer, 'novel')
            self.assertEqual(len(calls), 1)
            self.assertEqual(metadata['retrieved_examples'], [])
            self.assertEqual(memory.get_last_prompt_info()['prompt_text'], calls[-1])

    def test_runtime_discovery_has_one_concrete_class_per_module(self):
        for cls in SYSTEMS:
            module = __import__(cls.__module__, fromlist=['*'])
            discovered = [obj for _, obj in inspect.getmembers(module, inspect.isclass)
                          if issubclass(obj, MemorySystem) and obj is not MemorySystem]
            self.assertEqual(discovered, [cls])

    def test_state_roundtrip_duplicate_learning_and_prediction_immutability(self):
        for cls in SYSTEMS:
            memory = cls(stub)
            memory.learn_from_batch(examples() + examples())
            self.assertEqual(len(memory.examples), 24)
            state = memory.get_state()
            context = memory._context('evidence')
            memory.predict('evidence')
            self.assertEqual(memory.get_state(), state)
            clone = cls(stub)
            clone.set_state(state)
            self.assertEqual(clone._context('evidence'), context)
            clone.set_state('{"examples": []}')
            self.assertEqual(clone._context('evidence'), ('', []))

    def test_concurrent_predictions_preserve_source_state(self):
        for cls in SYSTEMS:
            memory = cls(stub)
            memory.learn_from_batch(examples())
            state = memory.get_state()
            with ThreadPoolExecutor(max_workers=3) as executor:
                answers = list(executor.map(memory.predict, ['evidence', 'amber evidence', 'new query']))
            self.assertTrue(all(answer == 'novel' for answer, _ in answers))
            self.assertEqual(memory.get_state(), state)


class ProvenanceScopes(unittest.TestCase):
    def test_inventory_entries_have_supplied_witnesses_and_cases_match_base(self):
        memory = ProvenanceScopeMemory(stub)
        memory.learn_from_batch([row(f'fact {i}', 'label_' + str(i // 3)) for i in range(30)])
        base = OutputContractMemory(stub)
        base.set_state(memory.get_state())
        context, selected = memory._context('fact 0')
        self.assertEqual(selected, base._context('fact 0')[1])
        self.assertEqual(memory._get_schema(), base._get_schema())
        entries = [line for line in context.splitlines() if line.startswith('Observed output component:')]
        self.assertTrue(entries)
        for entry in entries:
            component, _ = json.JSONDecoder().raw_decode(entry.split(': ', 1)[1])
            sources = json.loads(entry.split('supplied case IDs: ')[1])
            self.assertTrue(sources)
            self.assertTrue(set(sources) <= set(selected))
            for i in sources:
                self.assertIn(component, memory._get_schema()['parts'][memory.examples[i]['target']])
        self.assertLess(len(entries), len(memory._get_schema()['support']))
        self.assertLessEqual(len(context), 30000)

    def test_conflicting_targets_from_one_source_do_not_inflate_support(self):
        memory = ProvenanceScopeMemory(stub)
        memory.learn_from_batch([row('same source', 'repeated'), row('another source', 'repeated'),
                                 row('same source', 'different')])
        context, _ = memory._context('source')
        self.assertIn('supplied distinct-source support: 2', context)

    def test_inherited_repair_still_works_for_invalid_shape(self):
        responses = iter(['{"final_answer":"two\nlines"}', '{"final_answer":"fixed"}'])
        # The initial response is malformed JSON; extraction fails and triggers repair.
        memory = ProvenanceScopeMemory(lambda _: next(responses))
        memory.learn_from_batch(examples())
        answer, metadata = memory.predict('evidence')
        self.assertEqual(answer, 'fixed')
        self.assertTrue(metadata['repair_accepted'])


class StackInvariants(unittest.TestCase):
    def test_stack_detects_equal_count_crossing_and_handles_quoted_escapes(self):
        balanced = StackInvariantMemory._balanced
        for invalid in ('([)]', ')(', '([value]', '"unterminated'):
            self.assertFalse(balanced(invalid, ['()', '[]']))
        for valid in ('([novel])', 'new', '"literal ) ["', '"escaped \\" ("', '()[value]'):
            self.assertTrue(balanced(valid, ['()', '[]']), valid)

    def test_infers_only_independently_confirmed_pairs(self):
        memory = StackInvariantMemory(stub)
        memory.learn_from_batch(syntax_examples())
        contract = memory._get_contract()
        self.assertEqual(contract['pairs'], ['()', '[]'])
        self.assertTrue(memory._valid_answer(contract, 'unseen([other])'))
        self.assertFalse(memory._valid_answer(contract, 'unseen([)]'))
        memory = StackInvariantMemory(stub)
        memory.learn_from_batch([row('same source', f'node({i})[value]') for i in range(30)])
        self.assertIsNone(memory._get_contract())

    def test_kind_valid_but_unbalanced_answer_gets_one_repair(self):
        responses = iter([json.dumps({'final_answer': 'node([)]'}),
                          json.dumps({'final_answer': 'unseen([new])'})])
        calls = []
        memory = StackInvariantMemory(lambda p: calls.append(p) or next(responses))
        memory.learn_from_batch(syntax_examples())
        base_calls = []
        base = OutputContractMemory(lambda p: base_calls.append(p) or stub(p))
        base.set_state(memory.get_state())
        base.predict('evidence')
        answer, metadata = memory.predict('evidence')
        self.assertEqual(answer, 'unseen([new])')
        self.assertEqual(calls[0], base_calls[0])
        self.assertEqual(len(calls), 2)
        self.assertIn('balanced in nested order', calls[1])
        self.assertTrue(metadata['repair_accepted'])
        self.assertEqual(memory.get_last_prompt_info()['prompt_text'], calls[-1])

    def test_failed_repair_retains_original_and_does_not_retry(self):
        responses = iter([json.dumps({'final_answer': '([)]'}), 'not JSON'])
        calls = []
        memory = StackInvariantMemory(lambda p: calls.append(p) or next(responses))
        memory.learn_from_batch(syntax_examples())
        answer, metadata = memory.predict('evidence')
        self.assertEqual(answer, '([)]')
        self.assertEqual(len(calls), 2)
        self.assertFalse(metadata['repair_accepted'])

    def test_new_counterexample_revokes_pair_and_restoration_rebuilds_it(self):
        memory = StackInvariantMemory(stub)
        memory.learn_from_batch(syntax_examples())
        state = memory.get_state()
        self.assertIn('()', memory._get_contract()['pairs'])
        memory.learn_from_batch([row('counterexample', 'unclosed(')])
        self.assertFalse(memory._contract_built)
        self.assertNotIn('()', memory._get_contract()['pairs'])
        memory.set_state(state)
        self.assertEqual(memory._get_contract()['pairs'], ['()', '[]'])

    def test_multiline_delimiter_contract_is_independent_of_shape_contract(self):
        memory = StackInvariantMemory(stub)
        memory.learn_from_batch([row(f'multiline source {i}', f'node({i})\n[value]') for i in range(24)])
        contract = memory._get_contract()
        self.assertIsNone(contract['kind'])
        self.assertEqual(contract['pairs'], ['()', '[]'])
        self.assertTrue(memory._valid_answer(contract, 'new([x])\ntext'))


class WitnessPanels(unittest.TestCase):
    def memory(self, responses):
        calls = []
        iterator = iter(json.dumps({'final_answer': answer}) if answer is not None else 'not JSON'
                        for answer in responses)
        memory = WitnessPanelMemory(lambda p: calls.append(p) or next(iterator))
        memory.learn_from_batch(examples())
        return memory, calls

    def test_distinct_sources_cover_competing_primary_hypotheses(self):
        memory, _ = self.memory(['same', 'same'])
        _, primary = memory._context('evidence')
        alternate, gate = memory._panel('evidence', primary)
        self.assertTrue(gate)
        source = lambda i: example_text(memory.examples[i])
        self.assertFalse(set(map(source, primary)) & set(map(source, alternate)))
        self.assertEqual(len(alternate), len(set(map(source, alternate))))
        self.assertEqual({memory.examples[i]['target'] for i in primary},
                         {memory.examples[i]['target'] for i in alternate})

    def test_agreement_uses_two_calls_and_hides_initial_solution_from_second(self):
        memory, calls = self.memory(['unseen_agreement', 'unseen_agreement'])
        base_calls = []
        base = MetricWindowMemory(lambda p: base_calls.append(p) or stub(p))
        base.set_state(memory.get_state())
        base.predict('evidence')
        answer, metadata = memory.predict('evidence')
        self.assertEqual(answer, 'unseen_agreement')
        self.assertEqual(calls[0], base_calls[0])
        self.assertEqual(len(calls), 2)
        self.assertNotIn('unseen_agreement', calls[1])
        for i in metadata['retrieved_examples']:
            self.assertNotIn('Input: ' + example_text(memory.examples[i]), calls[1])
        self.assertTrue(metadata['panels_agreed'])
        self.assertIsNone(metadata['adjudication_full_response'])

    def test_disagreement_adjudicates_once_with_complete_problem_and_all_cases(self):
        memory, calls = self.memory(['first_proposal', 'second_proposal', 'novel_resolution'])
        answer, metadata = memory.predict('evidence')
        self.assertEqual(answer, 'novel_resolution')
        self.assertEqual(len(calls), 3)
        self.assertEqual(metadata['prediction_calls'], 3)
        self.assertIn('Problem:\nevidence', calls[2])
        self.assertIn('Both proposed answers may be wrong', calls[2])
        for i in metadata['adjudication_case_ids']:
            self.assertIn('Verified answer: ' + memory.examples[i]['target'], calls[2])
        self.assertEqual(memory.get_last_prompt_info()['prompt_text'], calls[-1])
        self.assertEqual(metadata['full_response'], metadata['adjudication_full_response'])
        self.assertEqual(metadata['memory_context_chars'], memory.get_context_length())

    def test_malformed_second_response_retains_original_without_adjudication(self):
        memory, calls = self.memory(['original', None])
        answer, metadata = memory.predict('evidence')
        self.assertEqual(answer, 'original')
        self.assertEqual(len(calls), 2)
        self.assertIsNone(metadata['adjudication_full_response'])

    def test_failed_adjudication_retains_original_without_retry(self):
        memory, calls = self.memory(['original', 'alternative', None])
        answer, metadata = memory.predict('evidence')
        self.assertEqual(answer, 'original')
        self.assertEqual(len(calls), 3)
        self.assertEqual(metadata['full_response'], metadata['initial_full_response'])

    def test_single_hypothesis_and_zero_overlap_need_one_call(self):
        for query in ('evidence', '!!!!'):
            calls = []
            memory = WitnessPanelMemory(lambda p: calls.append(p) or stub(p))
            memory.learn_from_batch([row(f'evidence source {i}', 'same') for i in range(20)])
            _, metadata = memory.predict(query)
            self.assertEqual(len(calls), 1)
            self.assertEqual(metadata['alternate_examples'], [])

    def test_duplicate_conflicting_source_is_excluded_from_second_panel(self):
        memory, _ = self.memory(['same', 'same'])
        _, primary = memory._context('evidence')
        source = example_text(memory.examples[primary[0]])
        memory.learn_from_batch([row(source, 'conflicting')])
        alternate, _ = memory._panel('evidence', primary)
        self.assertNotIn(source, [example_text(memory.examples[i]) for i in alternate])

    def test_each_supplied_context_respects_budget_with_complete_answers(self):
        memory, calls = self.memory(['a', 'b', 'c'])
        memory.learn_from_batch([row('long evidence ' * 2300, 'long_target')])
        _, metadata = memory.predict('evidence')
        for prompt in calls:
            context = prompt.split('Reference memory:\n', 1)[1].split('\n\nProblem:', 1)[0]
            self.assertLessEqual(len(context), 30000)
        self.assertLessEqual(metadata['prediction_calls'], 3)


if __name__ == '__main__':
    unittest.main()
