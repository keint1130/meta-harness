import inspect
import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from text_classification.agents.answer_anchor_memory import AnswerAnchorMemory
from text_classification.agents.citation_gate_memory import CitationGateMemory
from text_classification.agents.component_table_memory import ComponentTableMemory
from text_classification.agents.output_contract_memory import OutputContractMemory
from text_classification.memory_system import MemorySystem


SYSTEMS = (ComponentTableMemory, AnswerAnchorMemory, CitationGateMemory)


def row(source, target, raw=None):
    return dict(input=source, ground_truth=target, prediction='', was_correct=True,
                metadata={'raw_question': raw} if raw else {})


def stub(_):
    return '{"final_answer":"newlabel"}'


def combinations():
    atoms = [f'long_output_component_{letter}' for letter in 'ABCDEF']
    patterns = ((0, 1, 4), (2, 3, 4), (0, 1, 2, 3, 4), (4, 5))
    return [row(f'evidence distinctive source {i} {j}', ';'.join(atoms[k] for k in parts))
            for i, parts in enumerate(patterns) for j in range(2)]


def long_source(repeat=False):
    paragraphs = ['beacon signal ' * 35 + '.', 'beacon clue ' * 35 + '.']
    paragraphs += [('fillercontext ' * 60 + (' copyanchor' if repeat and i == 1 else '') + '.')
                   for i in range(5)]
    paragraphs += ['terminal evidence copyanchor value.']
    return '\n'.join(paragraphs)


class InterfaceTests(unittest.TestCase):
    def test_cold_start_and_tracked_calls(self):
        for cls in SYSTEMS:
            calls = []
            memory = cls(lambda p: calls.append(p) or stub(p))
            answer, metadata = memory.predict('unseen query')
            self.assertEqual(answer, 'newlabel')
            self.assertEqual(metadata['retrieved_examples'], [])
            self.assertEqual(len(calls), 1)
            self.assertEqual(memory.get_last_prompt_info()['prompt_text'], calls[0])

    def test_discovery_has_one_concrete_class(self):
        for cls in SYSTEMS:
            module = __import__(cls.__module__, fromlist=['*'])
            discovered = [obj for _, obj in inspect.getmembers(module, inspect.isclass)
                          if issubclass(obj, MemorySystem) and obj is not MemorySystem]
            self.assertEqual(discovered, [cls])

    def test_roundtrip_deduplication_and_cache_invalidation(self):
        for cls in SYSTEMS:
            memory = cls(stub)
            memory.learn_from_batch(combinations() * 2)
            self.assertEqual(len(memory.examples), 8)
            context = memory._context('distinctive evidence')
            state = memory.get_state()
            memory.predict('distinctive evidence')
            self.assertEqual(memory.get_state(), state)
            clone = cls(stub)
            clone.set_state(state)
            self.assertEqual(clone._context('distinctive evidence'), context)
            clone.set_state('{"examples":[]}')
            self.assertEqual(clone._context('distinctive evidence'), ('', []))
            clone.learn_from_batch([row('fresh source', 'freshlabel')])
            self.assertEqual(len(clone.examples), 1)

    def test_concurrent_predictions_do_not_learn_generated_answers(self):
        for cls in SYSTEMS:
            memory = cls(stub)
            memory.learn_from_batch(combinations())
            state = memory.get_state()
            with ThreadPoolExecutor(max_workers=3) as pool:
                results = list(pool.map(memory.predict, ['distinctive evidence'] * 3))
            self.assertTrue(all(answer == 'newlabel' for answer, _ in results))
            self.assertEqual(memory.get_state(), state)
            self.assertTrue(all(m['memory_context_chars'] <= 30000 for _, m in results))


class ComponentTableTests(unittest.TestCase):
    def setUp(self):
        self.memory = ComponentTableMemory(stub)
        self.memory.learn_from_batch(combinations())

    def test_equivalent_incidence_is_grouped_without_entangling_answers(self):
        self.assertEqual(self.memory._get_schema()['separator'], ';')
        selected = [0, 2, 4, 6]
        rows = self.memory._comparison_rows(selected)
        mapping = {part: (r['present'], r['absent']) for r in rows for part in r['components']}
        self.assertEqual(mapping['long_output_component_A'], ([0, 4], [2, 6]))
        self.assertEqual(mapping['long_output_component_A'], mapping['long_output_component_B'])
        self.assertNotIn('long_output_component_E', mapping)
        self.assertEqual(len(rows), 3)
        for r in rows:
            self.assertEqual(set(r['present']) | set(r['absent']), set(selected))
            self.assertFalse(set(r['present']) & set(r['absent']))

    def test_base_inventory_and_selected_cases_are_byte_preserved(self):
        base = OutputContractMemory(stub)
        base.set_state(self.memory.get_state())
        original, ids = base._context('distinctive evidence')
        context, selected = self.memory._context('distinctive evidence')
        self.assertEqual(ids, selected)
        self.assertTrue(context.startswith(original + '\n\nComponent comparison table:'))
        self.assertLessEqual(len(context), 30000)
        for line in context.splitlines():
            if line.startswith('Membership row: '):
                entry = json.loads(line[len('Membership row: '):])
                self.assertTrue(set(entry['present']) <= set(selected))

    def test_full_budget_preserves_original_context_without_partial_table(self):
        original = 'x' * 30000
        with patch.object(self.memory, '_base_context', return_value=(original, [0, 2, 4, 6])):
            self.assertEqual(self.memory._context('query'), (original, [0, 2, 4, 6]))

    def test_no_distinction_means_exact_base_prompt(self):
        calls = [[], []]
        base = OutputContractMemory(lambda p: calls[0].append(p) or stub(p))
        memory = ComponentTableMemory(lambda p: calls[1].append(p) or stub(p))
        examples = [row('repeated evidence', 'sametarget')]
        for system in (base, memory):
            system.learn_from_batch(examples)
            system.predict('repeated evidence')
        self.assertEqual(calls[0], calls[1])


class AnswerAnchorTests(unittest.TestCase):
    def memory(self, source=None, target='copyanchor'):
        memory = AnswerAnchorMemory(stub)
        memory.learn_from_batch([row(source or long_source(), target)])
        scores = memory._get_passage_index().scores('beacon signal')
        return memory, scores

    def test_omitted_answer_atom_is_restored_with_exact_offsets(self):
        memory, scores = self.memory()
        source = memory.examples[0]['input']
        start = source.index('copyanchor')
        base = memory._query_windows(0, scores)
        spans = memory._windows(0, scores)
        self.assertFalse(any(a <= start < b for a, b in base))
        self.assertTrue(any(a <= start and start + len('copyanchor') <= b for a, b in spans))
        for a, b in base:
            self.assertTrue(any(c <= a and b <= d for c, d in spans))
        rendered = memory._case(0, scores)
        self.assertIn('terminal evidence copyanchor value.', rendered)
        self.assertTrue(rendered.endswith('Verified answer: copyanchor'))
        self.assertLessEqual(len(rendered), len(memory._case(0)))

    def test_cheapest_occurrence_is_used_instead_of_first_occurrence(self):
        memory, scores = self.memory(long_source(repeat=True))
        source = memory.examples[0]['input']
        positions = memory._get_answer_anchors()[0]['copyanchor']
        self.assertEqual(len(positions), 2)
        spans = memory._windows(0, scores)
        self.assertFalse(any(a <= positions[0][0] < b for a, b in spans))
        self.assertTrue(any(a <= source.rindex('copyanchor') < b for a, b in spans))

    def test_already_visible_atom_needs_no_extra_occurrences(self):
        memory, scores = self.memory('copyanchor ' + long_source(repeat=True))
        self.assertEqual(memory._windows(0, scores), memory._query_windows(0, scores))

    def test_no_literal_match_has_exact_base_representation(self):
        memory, scores = self.memory(target='zzzzopaque')
        self.assertEqual(memory._get_answer_anchors()[0], {})
        self.assertEqual(memory._windows(0, scores), memory._query_windows(0, scores))
        base = OutputContractMemory(stub)
        base.set_state(memory.get_state())
        self.assertEqual(memory._context('beacon signal'), base._context('beacon signal'))

    def test_short_input_and_nonexistent_atoms_do_not_fabricate_source_text(self):
        memory, scores = self.memory('small visible source copyanchor')
        self.assertEqual(memory._windows(0, scores), [(0, len(memory.examples[0]['input']))])
        memory.learn_from_batch([row('another source with entirely different facts', 'otheranchor')])
        self.assertIsNone(memory._answer_anchors)
        self.assertEqual(memory._get_answer_anchors()[1], {})


class CitationGateTests(unittest.TestCase):
    source = 'source evidence describing distinctive matching facts'
    query = 'current evidence describing distinctive matching facts'

    def response(self, answer='amberlabel', links=None):
        return json.dumps({'final_answer': answer, 'memory_links': [] if links is None else links})

    def link(self, **changes):
        link = dict(component='amberlabel', case_id=0, source_quote=self.source,
                    query_quote=self.query)
        link.update(changes)
        return link

    def memory(self, responses, source=None, raw=None):
        replies = iter(responses)
        calls = []
        memory = CitationGateMemory(lambda p: calls.append(p) or next(replies))
        memory.learn_from_batch([row(source or self.source, 'amberlabel', raw)])
        return memory, calls

    def test_valid_links_skip_review(self):
        memory, calls = self.memory([self.response(links=[self.link()])])
        answer, meta = memory.predict(self.query)
        self.assertEqual(answer, 'amberlabel')
        self.assertEqual(len(calls), 1)
        self.assertEqual(meta['initial_missing_components'], [])
        self.assertEqual(meta['validated_links'][0]['case_id'], 0)

    def test_unlinked_transfer_reviews_once_and_accepts_grounded_repair(self):
        memory, calls = self.memory([self.response(), self.response(links=[self.link()])])
        state = memory.get_state()
        answer, meta = memory.predict(self.query)
        self.assertEqual(answer, 'amberlabel')
        self.assertEqual(len(calls), 2)
        self.assertTrue(meta['repair_accepted'])
        self.assertEqual(meta['initial_missing_components'], ['amberlabel'])
        self.assertIn('Reference memory:', calls[1])
        self.assertIn('Problem:\n' + self.query, calls[1])
        context, _ = memory._context(self.query)
        self.assertEqual(meta['memory_context_chars'], 2 * len(context))
        self.assertEqual(memory.get_context_length(), meta['memory_context_chars'])
        self.assertEqual(memory.get_last_prompt_info()['prompt_text'], calls[1])
        self.assertEqual(memory.get_state(), state)

    def test_invented_quotes_wrong_components_and_boolean_ids_are_rejected(self):
        memory, _ = self.memory([])
        scores = memory._get_passage_index().scores(self.query)
        for changes in ({'source_quote': 'invented source evidence'},
                        {'query_quote': 'invented current evidence'}, {'case_id': True},
                        {'case_id': 12}, {'component': 'anotherlabel'},
                        {'source_quote': 'facts'}):
            missing, accepted = memory._check_links(
                self.response(links=[self.link(**changes)]), 'amberlabel', self.query, [0], scores)
            self.assertEqual(missing, ['amberlabel'])
            self.assertEqual(accepted, [])

    def test_instruction_wrapper_is_not_query_evidence(self):
        wrapper = 'instruction wrapper containing general task guidance\n'
        memory, calls = self.memory([self.response(links=[self.link(query_quote=wrapper)]),
                                     self.response(links=[self.link()])],
                                    wrapper + self.source, self.source)
        _, meta = memory.predict(wrapper + self.query)
        self.assertEqual(len(calls), 2)
        self.assertEqual(meta['initial_missing_components'], ['amberlabel'])
        self.assertTrue(meta['repair_accepted'])

    def test_real_quote_in_omitted_source_is_rejected(self):
        source = long_source()
        memory, _ = self.memory([], source)
        scores = memory._get_passage_index().scores('beacon signal')
        self.assertNotEqual(memory._case(0, scores), memory._case(0))
        response = self.response(links=[self.link(source_quote='terminal evidence copyanchor value.',
                                               query_quote='beacon signal distinctive facts')])
        missing, _ = memory._check_links(response, 'amberlabel',
                                         'beacon signal distinctive facts', [0], scores)
        self.assertEqual(missing, ['amberlabel'])

    def test_full_source_render_backoff_allows_quotes_outside_proposed_windows(self):
        source = 'initially omitted factual phrase ' + 'x' * 900
        memory, _ = self.memory([], source)
        scores = memory._get_passage_index().scores(self.query)
        response = self.response(links=[self.link(source_quote=source[:29])])
        with patch.object(memory, '_windows', return_value=[(32, len(source))]):
            self.assertEqual(memory._case(0, scores), memory._case(0))
            missing, accepted = memory._check_links(response, 'amberlabel', self.query, [0], scores)
        self.assertEqual(missing, [])
        self.assertEqual(len(accepted), 1)

    def test_failed_review_keeps_original_without_learning_or_retry(self):
        for repair in ('not JSON', self.response(), self.response(answer='')):
            memory, calls = self.memory([self.response(), repair])
            state = memory.get_state()
            answer, meta = memory.predict(self.query)
            self.assertEqual(answer, 'amberlabel')
            self.assertFalse(meta['repair_accepted'])
            self.assertEqual(len(calls), 2)
            self.assertEqual(meta['full_response'], meta['initial_full_response'])
            self.assertEqual(memory.get_state(), state)

    def test_novel_answer_and_word_substrings_have_no_transfer_obligation(self):
        for answer in ('newlabel', 'amberlabelled'):
            memory, calls = self.memory([self.response(answer=answer)])
            prediction, meta = memory.predict(self.query)
            self.assertEqual(prediction, answer)
            self.assertFalse(meta['repair_attempted'])
            self.assertEqual(len(calls), 1)

    def test_shape_and_missing_links_share_one_review(self):
        calls = []
        replies = iter([self.response(answer='explanation 0'), self.response(answer='newlabel')])
        memory = CitationGateMemory(lambda p: calls.append(p) or next(replies))
        memory.learn_from_batch([row(f'numeric evidence source {i}', str(i)) for i in range(24)])
        answer, meta = memory.predict('numeric evidence source 0')
        self.assertEqual(memory._get_contract()['kind'], 'integer')
        self.assertTrue(meta['initial_shape_violation'])
        self.assertFalse(meta['repair_accepted'])
        self.assertEqual(answer, 'explanation 0')
        self.assertEqual(len(calls), 2)

    def test_malformed_link_structures_are_safe(self):
        memory, _ = self.memory([])
        scores = memory._get_passage_index().scores(self.query)
        for links in ({}, 'bad', 5, [None, False, {}, {'case_id': []}]):
            missing, accepted = memory._check_links(self.response(links=links), 'amberlabel',
                                                    self.query, [0], scores)
            self.assertEqual(missing, ['amberlabel'])
            self.assertEqual(accepted, [])


if __name__ == '__main__':
    unittest.main()
