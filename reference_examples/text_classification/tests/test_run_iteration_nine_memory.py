"""Local mechanism invariants; no model requests or benchmark execution."""

import json
import unittest
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from text_classification.agents.answer_factor_memory import AnswerFactorMemory
from text_classification.agents.bundle_symbol_memory import BundleSymbolMemory
from text_classification.agents.decision_partition_memory import DecisionPartitionMemory
from text_classification.agents.independent_views_memory import IndependentViewsMemory, _partition_views
from text_classification.inner_loop import load_memory_system
from text_classification.memory_features import feature_counts


SYSTEMS = (DecisionPartitionMemory, BundleSymbolMemory, IndependentViewsMemory)


def records():
    return [
        {'input': 'Instruction\n' + text + '\nEnd', 'ground_truth': target,
         'prediction': '', 'was_correct': True, 'metadata': {'raw_question': text}}
        for text, target in [
            ('orchard apples red. wind.', 'crimson;amber'),
            ('orchard apples ripe. rain.', 'crimson;amber'),
            ('orchard apples sweet. sunshine.', 'crimson'),
            ('ocean waves blue. wind.', 'azure;amber'),
            ('ocean waves moving. rain.', 'azure;amber'),
            ('ocean waves cold. sunshine.', 'azure'),
            ('meadow grass green.', 'jade'),
            ('meadow grass fresh.', 'jade'),
        ]
    ]


class IterationNineTests(unittest.TestCase):
    def test_discovery_cold_start_extraction(self):
        for cls in SYSTEMS:
            seen = []
            m = load_memory_system(cls.__module__.rsplit('.', 1)[-1],
                                   lambda p: seen.append(p) or '```json\n{"final_answer":"ok"}\n```')
            self.assertIs(type(m), cls)
            before = m.get_state()
            answer, meta = m.predict('Unseen original problem')
            self.assertEqual(answer, 'ok')
            self.assertEqual(meta['llm_calls'], len(seen))
            self.assertEqual(len(seen), 1)
            self.assertEqual(meta['memory_context_chars'], 0)
            self.assertEqual(m.get_state(), before)

    def test_supervision_rebuild_restore_and_dedup(self):
        for cls in SYSTEMS:
            calls = []
            m = cls(lambda p: calls.append(p) or '{"final_answer":"ok"}')
            for row in records():
                m.learn_from_batch([row])
                m._context(row['input'])
            self.assertEqual(calls, [])
            before = m.get_state()
            context = m._context(records()[0]['input'])
            m.learn_from_batch(records())
            self.assertEqual(m.get_state(), before)
            restored = cls(lambda p: '{"final_answer":"ok"}')
            restored.set_state(before)
            self.assertEqual(restored._context(records()[0]['input']), context)
            m.set_state('{"examples": []}')
            self.assertEqual(m._context('unseen')[0], '')

    def test_partition_is_supervised_optimum_and_provenance_is_exact(self):
        m = DecisionPartitionMemory(lambda p: '{}')
        m.learn_from_batch(records())
        _, index = m._ensure_cards()
        split = m._partition
        self.assertIsNotNone(split)
        labels = [set(m._bundles[e['target']]) for e in m.examples]

        def impurity(ids):
            counts = Counter(c for i in ids for c in labels[i])
            return sum(n * (1 - n / len(ids)) for n in counts.values()) if ids else 0

        all_ids = set(range(len(m.examples)))
        self.assertEqual(set(split['present']) | set(split['absent']), all_ids)
        self.assertFalse(set(split['present']) & set(split['absent']))
        gains = []
        for term, count in index.df.items():
            if 3 <= count <= len(m.examples) - 3:
                yes = [i for i in all_ids if term in index.counts[i]]
                no = sorted(all_ids - set(yes))
                gains.append(impurity(all_ids) - impurity(yes) - impurity(no))
        self.assertAlmostEqual(split['gain'], max(gains))
        for row in records():
            context, witnesses = m._cohort_context(row['input'])
            for i in witnesses:
                self.assertIn(json.dumps(m.examples[i]['target']), context)
            stripped = row['metadata']['raw_question']
            side = 'present' if split['term'] in feature_counts(stripped) else 'absent'
            self.assertIn('is ' + side + ' in the current input', context)

    def test_symbol_references_round_trip_and_unseen_answers_survive(self):
        m = BundleSymbolMemory(lambda p: '{"final_answer":"new unseen answer"}')
        m.learn_from_batch(records())
        context, labels, selected, active = m._symbol_context(records()[0]['input'])
        self.assertTrue(active)
        table = {}
        for line in context.splitlines():
            if line.startswith('B') and '=' in line:
                key, value = line.split('=', 1)
                table[key] = json.loads(value)
        self.assertEqual(set(table.values()), set(labels))
        cards, _ = m._ensure_cards()
        for block in context.split('\n\n')[1:]:
            for line in block.splitlines():
                if 'COMPLETE correct answer: ' in line:
                    self.assertIn(line.rsplit(': ', 1)[1], table)
        for i in selected:
            self.assertIn(cards[i]['source_bundle'], table.values())
        answer, _ = m.predict('new original problem')
        self.assertEqual(answer, 'new unseen answer')

    def test_symbol_oversized_table_falls_back_without_dangling_references(self):
        m = BundleSymbolMemory(lambda p: '{}')
        m.learn_from_batch([{'input': 'facts', 'ground_truth': 'z' * 9000}])
        context, _, _, active = m._symbol_context('facts')
        self.assertFalse(active)
        self.assertLessEqual(len(context), 30000)
        self.assertNotIn('Complete-answer symbol table.', context)

    def test_views_are_source_disjoint_and_calls_are_independent(self):
        prompts = []

        def llm(prompt):
            prompts.append(prompt)
            if 'Evidence view:\n' in prompt:
                return json.dumps({'final_answer': 'proposal-secret-' + str(len(prompts)),
                                   'reasoning': 'unverified note'})
            return '{"final_answer":"reconciled"}'

        m = IndependentViewsMemory(llm)
        m.learn_from_batch(records())
        panels, ids = m._views('orchard apples and ocean waves')
        self.assertTrue(all(ids))
        cards, _ = m._ensure_cards()
        sources = [{cards[i]['source'] for i in view} for view in ids]
        self.assertFalse(sources[0] & sources[1])
        answer, meta = m.predict('orchard apples and ocean waves')
        self.assertEqual(answer, 'reconciled')
        self.assertEqual(meta['llm_calls'], 3)
        self.assertNotIn('proposal-secret', prompts[0])
        self.assertNotIn('proposal-secret', prompts[1])
        self.assertIn('proposal-secret-1', prompts[2])
        self.assertIn('proposal-secret-2', prompts[2])
        self.assertEqual(meta['total_prompt_chars'], sum(map(len, prompts)))
        self.assertLessEqual(meta['memory_context_chars'], 30000)
        self.assertEqual(meta['view_context_chars'], list(map(len, panels)))

    def test_optional_view_failures_do_not_prevent_final_solving(self):
        for mode in ['invalid', 'exception', 'huge']:
            def llm(prompt):
                if 'Evidence view:\n' in prompt:
                    if mode == 'exception':
                        raise RuntimeError('local fixture failure')
                    if mode == 'huge':
                        return json.dumps({'final_answer': 'x' * 20000, 'reasoning': 'y' * 20000})
                    return 'not JSON'
                return '{"final_answer":"ok"}'
            m = IndependentViewsMemory(llm)
            m.learn_from_batch(records())
            answer, meta = m.predict('orchard ocean original problem')
            self.assertEqual(answer, 'ok')
            self.assertEqual(meta['llm_calls'], 3)
            self.assertLessEqual(meta['memory_context_chars'], 30000)
            self.assertLessEqual(meta['proposal_context_chars'], 6040)

    def test_identical_raw_sources_cannot_cross_views_under_different_ids(self):
        cards = [{'source': i} for i in range(4)]
        keys = {0: 'identical source', 1: 'other source',
                2: 'identical source', 3: 'third source'}
        views = _partition_views(cards, list(range(4)), {i: 'text' for i in range(4)}, keys)
        self.assertTrue(any(0 in view and 2 in view for view in views))
        self.assertFalse({keys[i] for i in views[0]} & {keys[i] for i in views[1]})

    def test_concurrent_prediction_does_not_modify_state(self):
        for cls in SYSTEMS:
            m = cls(lambda p: '{"final_answer":"ok"}')
            m.learn_from_batch(records())
            before = m.get_state()

            def run(i):
                answer, meta = m.predict('original orchard query ' + str(i))
                return answer, meta['memory_context_chars'], m.get_context_length()

            with ThreadPoolExecutor(max_workers=3) as executor:
                results = list(executor.map(run, range(6)))
            self.assertTrue(all(a == 'ok' and b == c and b <= 30000 for a, b, c in results))
            self.assertEqual(m.get_state(), before)


if __name__ == '__main__':
    unittest.main()
