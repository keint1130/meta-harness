import importlib
import inspect
import json
import re
import unittest
from unittest.mock import patch

from text_classification.agents.contract_panel_memory import ContractPanelMemory
from text_classification.agents.output_contract_memory import OutputContractMemory
from text_classification.agents.replay_notebook_memory import ReplayNotebookMemory
from text_classification.agents.rival_likelihood_memory import RivalLikelihoodMemory
from text_classification.memory_features import example_text
from text_classification.memory_system import MemorySystem


SYSTEMS = (RivalLikelihoodMemory, ContractPanelMemory, ReplayNotebookMemory)


def examples(n=32):
    return [dict(input=f'[[unique source {i:03}]] evidence signal {i % 3}',
                 target='alpha' if i % 2 == 0 else 'beta') for i in range(n)]


def stub(_):
    return '{"final_answer":"alpha"}'


class InterfaceTests(unittest.TestCase):
    def test_cold_start_and_discovery(self):
        for cls in SYSTEMS:
            calls = []
            memory = cls(lambda prompt: calls.append(prompt) or stub(prompt))
            answer, meta = memory.predict('unseen problem')
            self.assertEqual(answer, 'alpha')
            self.assertEqual(meta['retrieved_examples'], [])
            self.assertEqual(len(calls), 1)
            self.assertEqual(memory.get_last_prompt_info()['prompt_text'], calls[-1])
            module = importlib.import_module(cls.__module__)
            discovered = [obj for _, obj in inspect.getmembers(module, inspect.isclass)
                          if issubclass(obj, MemorySystem) and obj is not MemorySystem]
            self.assertEqual(discovered, [cls])

    def test_restore_context_and_prediction_state(self):
        for cls in SYSTEMS:
            memory = cls(stub)
            memory.set_state(json.dumps({'examples': examples()}))
            expected = memory._context('evidence signal 1')
            state = memory.get_state()
            memory.predict('evidence signal 1')
            self.assertEqual(memory.get_state(), state)
            clone = cls(stub)
            clone.set_state(state)
            self.assertEqual(clone._context('evidence signal 1'), expected)
            clone.set_state('{"examples":[]}')
            self.assertEqual(clone._context('unseen'), ('', []))


class LikelihoodTests(unittest.TestCase):
    def test_signed_cues_and_protected_anchors(self):
        memory = RivalLikelihoodMemory(stub)
        rows = [dict(input=f'red warm source {i}', target='alpha') for i in range(4)]
        rows += [dict(input=f'blue cold source {i}', target='beta') for i in range(4)]
        memory.set_state(json.dumps({'examples': rows}))
        evidence = memory._likelihood_evidence('red warm')
        self.assertGreater(evidence['alpha'], 0)
        self.assertLess(evidence['beta'], 0)
        scores = memory._get_index().scores('red warm')
        anchors = sorted(range(len(rows)), key=lambda i: (-scores[i], i))[:2]
        self.assertEqual(memory._rank('red warm', scores)[:2], anchors)
        self.assertEqual(sorted(memory._rank('red warm', scores)), list(range(len(rows))))

    def test_source_duplicates_do_not_multiply_likelihood_support(self):
        memory = RivalLikelihoodMemory(stub)
        rows = examples(10)
        memory.set_state(json.dumps({'examples': rows}))
        expected = memory._get_likelihood_profiles()
        memory.set_state(json.dumps({'examples': rows + rows * 3}))
        self.assertEqual(memory._get_likelihood_profiles(), expected)

    def test_unsupported_query_preserves_base_and_learning_invalidates(self):
        memory = RivalLikelihoodMemory(stub)
        memory.set_state(json.dumps({'examples': examples(12)}))
        query = 'zzzzzzzz'
        scores = memory._get_index().scores(query)
        self.assertEqual(memory._rank(query, scores), memory._base_rank(query, scores))
        self.assertIsNotNone(memory._likelihood_profiles)
        memory.learn_from_batch([dict(input='new source', ground_truth='gamma', was_correct=True)])
        self.assertIsNone(memory._likelihood_profiles)


class PanelTests(unittest.TestCase):
    def run_panel(self, responses):
        calls = []
        queue = iter(responses)
        memory = ContractPanelMemory(lambda prompt: calls.append(prompt) or json.dumps({'final_answer': next(queue)}))
        memory.set_state(json.dumps({'examples': examples(12)}))
        self.assertIsNotNone(memory._get_contract())
        with patch.object(memory, '_context', return_value=('PRIMARY_CONTEXT', [0, 1])), \
             patch.object(memory, '_panel', return_value=([2, 3], True)), \
             patch.object(memory, '_panel_context', return_value=('ALTERNATE_CONTEXT', [2, 3])):
            answer, meta = memory.predict('complete current problem')
        self.assertEqual(meta['prediction_calls'], len(calls))
        self.assertLessEqual(len(calls), 4)
        self.assertLessEqual(len(meta['shape_repairs']), 1)
        self.assertEqual(memory.get_context_length(), meta['memory_context_chars'])
        return answer, meta, calls

    def test_primary_repair_then_agreement(self):
        answer, meta, calls = self.run_panel(['alpha\nexplanation', 'alpha', 'alpha'])
        self.assertEqual(answer, 'alpha')
        self.assertEqual(meta['arbitration_decision'], 'admissible_agreement')
        self.assertIsNone(meta['adjudication_full_response'])
        self.assertNotIn('PRIMARY_CONTEXT', calls[2])
        self.assertNotIn('alpha\nexplanation', calls[2])

    def test_invalid_alternate_and_failed_repair_cannot_trigger_adjudication(self):
        answer, meta, _ = self.run_panel(['alpha', 'beta\nexplanation', ''])
        self.assertEqual(answer, 'alpha')
        self.assertEqual(meta['arbitration_decision'], 'inadmissible_alternate_retained_primary')
        self.assertIsNone(meta['adjudication_full_response'])

    def test_valid_alternate_can_replace_invalid_primary(self):
        answer, meta, _ = self.run_panel(['alpha\nexplanation', '', 'beta'])
        self.assertEqual(answer, 'beta')
        self.assertEqual(meta['arbitration_decision'], 'sole_admissible_alternate')

    def test_adjudication_is_shape_checked_and_full_response_tracks_returned_answer(self):
        for resolved, expected in [('novel', 'novel'), ('novel\nexplanation', 'alpha')]:
            answer, meta, _ = self.run_panel(['alpha', 'beta', resolved])
            self.assertEqual(answer, expected)
            self.assertEqual(json.loads(meta['full_response'])['final_answer'], expected)

    def test_shared_repair_allowance_and_four_call_limit(self):
        answer, meta, _ = self.run_panel(['alpha\nexplanation', 'alpha', 'beta', 'novel'])
        self.assertEqual(answer, 'novel')
        self.assertEqual(meta['prediction_calls'], 4)

    def test_no_panel_still_repairs_primary(self):
        responses = iter(['alpha\nexplanation', 'alpha'])
        memory = ContractPanelMemory(lambda _: json.dumps({'final_answer': next(responses)}))
        memory.set_state(json.dumps({'examples': examples(12)}))
        with patch.object(memory, '_panel', return_value=([], False)):
            answer, meta = memory.predict('new input')
        self.assertEqual(answer, 'alpha')
        self.assertEqual(meta['prediction_calls'], 2)


class NotebookTests(unittest.TestCase):
    def memory(self):
        prompts = []

        def propose(prompt):
            prompts.append(prompt)
            ids = [int(i) for i in re.findall(r'Source ID (\d+)', prompt)]
            return json.dumps({'procedure': 'Compare the decisive evidence before choosing an answer.',
                               'source_ids': ids[:2]})

        memory = ReplayNotebookMemory(propose)
        memory.set_state(json.dumps({'examples': examples(32)}))
        return memory, prompts

    def test_transactional_promotion_and_state_roundtrip(self):
        memory, prompts = self.memory()
        discovery, audit = memory._learning_partition()
        with patch.object(memory, '_replay', side_effect=[[True, False, True, False], [True, True, True, False]]):
            memory._maybe_consolidate()
        self.assertIsNotNone(memory._notebook)
        self.assertEqual(memory._audit_history[-1]['action'], 'promoted')
        self.assertEqual(len(prompts), 1)
        for i in audit:
            self.assertNotIn(memory.examples[i]['input'], prompts[0])
        self.assertFalse(set(discovery) & set(audit))
        state = memory.get_state()
        clone = ReplayNotebookMemory(stub)
        clone.set_state(state)
        self.assertEqual(clone.get_state(), state)
        self.assertIn('Learned procedure', clone._context('evidence')[0])
        memory._maybe_consolidate()
        self.assertEqual(len(prompts), 1)
        self.assertFalse(set(audit) & set(memory._learning_partition()[1]))

    def test_neutral_and_tradeoff_proposals_are_rejected(self):
        for candidate in [[True, False, True, False], [False, True, True, True]]:
            memory, _ = self.memory()
            with patch.object(memory, '_replay', side_effect=[[True, False, True, False], candidate]):
                memory._maybe_consolidate()
            self.assertIsNone(memory._notebook)

    def test_incumbent_revoked_after_fresh_baseline_regression(self):
        memory, _ = self.memory()
        memory._notebook = {'procedure': 'old procedure', 'source_ids': [0, 1]}
        with patch.object(memory, '_replay', side_effect=[
                [True, False, True, False], [False, False, True, False], [True, False, True, False]]):
            memory._maybe_consolidate()
        self.assertIsNone(memory._notebook)
        self.assertEqual(memory._audit_history[-1]['action'], 'revoked')

    def test_failed_audit_preserves_incumbent(self):
        memory, _ = self.memory()
        previous = {'procedure': 'old procedure', 'source_ids': [0, 1]}
        memory._notebook = previous.copy()
        with patch.object(memory, '_replay', side_effect=RuntimeError('unavailable')):
            memory._maybe_consolidate()
        self.assertEqual(memory._notebook, previous)
        self.assertEqual(memory._audit_history[-1]['action'], 'incomplete')
        self.assertEqual(len(memory.examples), 32)

    def test_real_replay_excludes_audit_sources_and_targets(self):
        memory, _ = self.memory()
        memory.examples = [dict(e, target=f'private_target_{i:03}') for i, e in enumerate(memory.examples)]
        discovery, audit = memory._learning_partition()
        prompts = []
        memory._llm = lambda prompt: prompts.append(prompt) or '{"final_answer":"unknown"}'
        self.assertEqual(memory._replay(discovery, audit, None), [False] * len(audit))
        for prompt, current in zip(prompts, audit):
            reference = prompt.split('Problem:\n', 1)[0]
            for i in audit:
                self.assertNotIn(memory.examples[i]['input'], reference)
                self.assertNotIn(memory.examples[i]['target'], prompt)
            self.assertIn(memory.examples[current]['input'], prompt)
        self.assertEqual(memory._learning_calls, len(audit))

    def test_invalid_proposal_ids_cannot_install_a_notebook(self):
        memory, _ = self.memory()
        _, audit = memory._learning_partition()
        memory._llm = lambda _: json.dumps({'procedure': 'unsupported', 'source_ids': audit[:2]})
        with patch.object(memory, '_replay', return_value=[False] * len(audit)):
            memory._maybe_consolidate()
        self.assertIsNone(memory._notebook)
        self.assertFalse(memory._audit_history[-1]['proposal_valid'])

    def test_procedure_never_evicts_base_context_at_budget(self):
        memory, _ = self.memory()
        memory._notebook = {'procedure': 'method', 'source_ids': [0, 1]}
        with patch.object(memory, '_episodic_context', return_value=('x' * 30000, [0])):
            context, selected = memory._context('query')
        self.assertEqual(context, 'x' * 30000)
        self.assertEqual(selected, [0])


if __name__ == '__main__':
    unittest.main()
