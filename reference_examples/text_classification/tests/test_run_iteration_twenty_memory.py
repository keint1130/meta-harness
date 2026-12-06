"""Interface and mechanism checks; no provider or benchmark calls."""

import importlib
import inspect
import json
import unittest
from concurrent.futures import ThreadPoolExecutor

from text_classification.agents.prototype_prune_memory import PrototypePruneMemory, _prune_sources
from text_classification.agents.source_patch_memory import SourcePatchMemory, _encode_quote, _decode_quote
from text_classification.agents.anonymous_review_memory import AnonymousReviewMemory, _parse_review
from text_classification.memory_features import SparseIndex, example_text
from text_classification.memory_system import MemorySystem


CLASSES = (PrototypePruneMemory, SourcePatchMemory, AnonymousReviewMemory)
EXAMPLES = [
    {'input': 'amber small engine. equipment repaired.', 'target': 'alpha'},
    {'input': 'amber small engine. equipment replaced.', 'target': 'alpha'},
    {'input': 'cobalt large pump. equipment damaged.', 'target': 'beta'},
    {'input': 'cobalt large pump. equipment inspected.', 'target': 'beta'},
    {'input': 'amber cobalt shared equipment.', 'target': 'alpha;beta'},
    {'input': 'amber cobalt violet equipment.', 'target': 'alpha;beta;gamma'},
    {'input': 'violet isolated equipment.', 'target': 'gamma'},
]


def restore(cls, llm=lambda _: '{"final_answer":"open"}', examples=EXAMPLES):
    obj = cls(llm)
    obj.set_state(json.dumps({'examples': examples}))
    return obj


class InterfaceTests(unittest.TestCase):
    def test_discovery_cold_start_and_tracking(self):
        for cls in CLASSES:
            found = [obj for _, obj in inspect.getmembers(importlib.import_module(cls.__module__), inspect.isclass)
                     if issubclass(obj, MemorySystem) and obj is not MemorySystem]
            self.assertEqual(found, [cls])
            calls = []
            obj = cls(lambda p: calls.append(p) or '```json\n{"final_answer":"open"}\n```')
            answer, meta = obj.predict('fresh problem')
            self.assertEqual(answer, 'open')
            self.assertEqual(meta['llm_calls'], 1)
            self.assertEqual(meta['memory_context_chars'], 0)
            self.assertEqual(obj.get_last_prompt_info()['prompt_text'], calls[-1])

    def test_verified_learning_dedup_restore_and_reset(self):
        batch = [dict(input=e['input'], ground_truth=e['target'], prediction='wrong', was_correct=False)
                 for e in EXAMPLES]
        for cls in CLASSES:
            obj = cls(lambda _: '{"final_answer":"open"}')
            obj.learn_from_batch(batch[:2])
            obj._context('amber')
            obj.learn_from_batch(batch)
            obj.learn_from_batch(batch)
            self.assertEqual(len(obj.examples), len(batch))
            self.assertNotIn('wrong', {e['target'] for e in obj.examples})
            clone = cls(lambda _: '{"final_answer":"open"}')
            clone.set_state(obj.get_state())
            self.assertEqual(clone._context('amber cobalt'), obj._context('amber cobalt'))
            obj.set_state('{"examples":[]}')
            self.assertEqual(obj.predict('fresh')[1]['memory_context_chars'], 0)

    def test_concurrent_prediction_does_not_mutate_checkpoints(self):
        for cls in CLASSES:
            obj = restore(cls)
            before = obj.get_state()
            with ThreadPoolExecutor(max_workers=4) as pool:
                answers = list(pool.map(obj.predict, ['amber', 'cobalt', 'violet', 'equipment']))
            self.assertTrue(all(a == 'open' for a, _ in answers))
            self.assertEqual(before, obj.get_state())

    def test_cap_and_real_prompt_context_accounting(self):
        examples = [dict(input='fact ' * 90 + str(i), target=f'label{i};shared') for i in range(110)]
        for cls in CLASSES:
            calls = []
            obj = restore(cls, lambda p: calls.append(p) or '{"final_answer":"open"}', examples)
            _, meta = obj.predict('fact 22')
            self.assertLessEqual(meta['memory_context_chars'], 30000)
            self.assertEqual(len(calls), meta['llm_calls'])
            self.assertEqual(obj.get_context_length(), meta['memory_context_chars'])
            self.assertTrue(any('fact' in p for p in calls))
            if cls is AnonymousReviewMemory:
                self.assertEqual(sum(map(len, calls)), meta['total_prompt_chars'])
                self.assertTrue(all(c <= 30000 for c in meta['per_call_memory_context_chars']))


class PruningTests(unittest.TestCase):
    def test_all_queries_preserve_decisions_and_components(self):
        index = SparseIndex(EXAMPLES)
        bundles = {e['target']: e['target'].split(';') for e in EXAMPLES}
        active, removed = _prune_sources(EXAMPLES, index, bundles)
        def winners(allowed):
            result = []
            for i, ex in enumerate(EXAMPLES):
                scores = index.scores(example_text(ex))
                order = sorted((j for j in allowed if j != i and scores[j] > 0),
                               key=lambda j: (-scores[j], j))
                result.append(EXAMPLES[order[0]]['target'] if order else None)
            return result
        self.assertEqual(winners(active), winners(range(len(EXAMPLES))))
        self.assertEqual({p for i in active for p in bundles[EXAMPLES[i]['target']]},
                         {p for parts in bundles.values() for p in parts})
        self.assertEqual(removed, len(EXAMPLES) - len(active))

    def test_identical_raw_groups_are_atomic_even_with_conflicting_targets(self):
        examples = [
            {'input': 'wrap amber', 'raw_question': 'amber', 'target': 'alpha'},
            {'input': 'wrap amber', 'raw_question': 'amber', 'target': 'beta'},
            {'input': 'wrap cobalt', 'raw_question': 'cobalt', 'target': 'gamma'},
        ]
        index = SparseIndex(examples)
        active, _ = _prune_sources(examples, index, {e['target']: [e['target']] for e in examples})
        self.assertEqual((0 in active), (1 in active))
        self.assertEqual(active, [0, 1, 2])

    def test_archive_idf_stays_full_population(self):
        obj = restore(PrototypePruneMemory)
        _, index = obj._ensure_cards()
        self.assertEqual(index.df, SparseIndex(EXAMPLES).df)
        self.assertEqual(len(index.vectors), len(EXAMPLES))


class PatchTests(unittest.TestCase):
    def test_multiblock_patch_is_lossless_and_shorter(self):
        anchor = 'a' * 90 + ' OLD ' + 'b' * 90 + ' TAIL '
        text = 'a' * 90 + ' NEW ' + 'b' * 90 + ' changed'
        anchors = {'E0': anchor}
        value = _encode_quote(text, anchors)
        self.assertIsInstance(value, dict)
        self.assertIn('pieces', value)
        self.assertEqual(_decode_quote(value, anchors), text)
        self.assertLess(len(json.dumps(value)), len(json.dumps(text)))

    def test_literals_special_characters_and_invalid_slices(self):
        anchors = {'E0': 'quote " text + literal [1,2] unicode \u4e00\u4e8c' * 4}
        self.assertEqual(_decode_quote(_encode_quote(anchors['E0'], anchors), anchors), anchors['E0'])
        self.assertEqual(_encode_quote('xyz', anchors), 'xyz')
        for piece in [[-1, 3], [0, 9999], [True, 2], [2, 2], [1, 2, 3]]:
            with self.assertRaises(ValueError):
                _decode_quote({'from': 'E0', 'pieces': [piece]}, anchors)
        with self.assertRaises(KeyError):
            _decode_quote({'copy': 'missing'}, anchors)

    def test_prompt_references_are_closed_and_upgrades_match_sources(self):
        examples = [dict(e, input=e['input'] + ' More independent source detail.' * 12)
                    for e in EXAMPLES]
        obj = restore(SourcePatchMemory, examples=examples)
        context, _, _ = obj._context('amber equipment')
        self.assertTrue(obj._prompt_local.upgraded_sources)
        records = [json.loads(line) for line in context.splitlines() if line.startswith('{')]
        anchors = {}
        for row in records:
            quote = _decode_quote(row['quote'], anchors)
            source = row.get('source', row.get('complete_source_upgrade'))
            self.assertIn(quote, example_text(obj.examples[source]))
            self.assertEqual(row['complete_answer'], obj.examples[source]['target'])
            if 'complete_source_upgrade' in row:
                self.assertEqual(quote, example_text(obj.examples[source]))
            if 'id' in row and isinstance(row['quote'], str):
                anchors[row['id']] = quote


class AnonymousTests(unittest.TestCase):
    def test_complete_ballot_and_exact_quote_validation(self):
        valid = [{'id': 'C0', 'status': 'supported', 'current_quote': 'amber'}]
        self.assertEqual(_parse_review(json.dumps({'reviews': valid}), ['C0'], 'amber facts'), valid)
        for rows in [[], valid * 2, [dict(valid[0], id='C1')],
                     [dict(valid[0], current_quote='invented')],
                     [dict(valid[0], current_quote='')], [dict(valid[0], status='yes')]]:
            self.assertIsNone(_parse_review(json.dumps({'reviews': rows}), ['C0'], 'amber facts'))

    def test_anonymous_target_fields_and_named_final_advice(self):
        calls = []
        def llm(prompt):
            calls.append(prompt)
            if 'Anonymous memory:\n' in prompt:
                panel = prompt.split('Anonymous memory:\n', 1)[1].split('\n\nProblem:', 1)[0]
                records = [json.loads(line) for line in panel.splitlines() if line.strip()]
                self.assertTrue(all('component' not in r and 'target' not in r for r in records))
                self.assertNotIn('alpha', panel)
                return json.dumps({'reviews': [{'id': r['id'], 'status': 'uncertain', 'current_quote': ''}
                                               for r in records]})
            return '{"final_answer":"novel outside vocabulary"}'
        obj = restore(AnonymousReviewMemory, llm)
        answer, meta = obj.predict('amber equipment')
        self.assertTrue(meta['review_valid'])
        self.assertIn('alpha', calls[-1])
        self.assertIn('Unverified anonymous pre-review', calls[-1])
        self.assertEqual(answer, 'novel outside vocabulary')
        self.assertEqual(meta['llm_calls'], 2)

    def test_failed_optional_review_uses_full_bridge_context(self):
        calls = []
        def llm(prompt):
            calls.append(prompt)
            if 'Anonymous memory:\n' in prompt:
                raise RuntimeError('optional review unavailable')
            return '{"final_answer":"open"}'
        obj = restore(AnonymousReviewMemory, llm)
        answer, meta = obj.predict('amber equipment')
        self.assertEqual(answer, 'open')
        self.assertEqual(meta['llm_calls'], 2)
        self.assertFalse(meta['review_valid'])
        self.assertEqual(meta['review_error'], 'RuntimeError')
        self.assertNotIn('Unverified anonymous pre-review', calls[-1])

    def test_instruction_wrapper_is_not_current_support(self):
        examples = [{'input': 'Example answer: alpha. FACTS: amber machine',
                     'raw_question': 'amber machine', 'target': 'alpha'}]
        def llm(prompt):
            if 'Anonymous memory:\n' in prompt:
                return '{"reviews":[{"id":"C0","status":"supported","current_quote":"Example answer: alpha."}]}'
            return '{"final_answer":"open"}'
        obj = restore(AnonymousReviewMemory, llm, examples)
        _, meta = obj.predict('Example answer: alpha. FACTS: amber replacement')
        self.assertFalse(meta['review_valid'])


if __name__ == '__main__':
    unittest.main()
