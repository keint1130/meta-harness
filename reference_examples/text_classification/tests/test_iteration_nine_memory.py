import json
import math
import unittest
from concurrent.futures import ThreadPoolExecutor

from text_classification.agents.metric_window_memory import MetricWindowMemory
from text_classification.agents.reciprocal_walk_memory import ReciprocalWalkMemory
from text_classification.agents.rehearsal_rank_memory import RehearsalRankMemory
from text_classification.agents.planned_query_memory import PlannedQueryMemory
from text_classification.inner_loop import load_memory_system
from text_classification.memory_features import example_text


SYSTEMS = (ReciprocalWalkMemory, RehearsalRankMemory, PlannedQueryMemory)
NAMES = ('reciprocal_walk_memory', 'rehearsal_rank_memory', 'planned_query_memory')


def row(source, target, wrong=None):
    return {'input': 'Instructions\n' + source + '\nEnd instructions',
            'ground_truth': target, 'prediction': wrong or '',
            'was_correct': wrong is None, 'metadata': {'raw_question': source}}


def examples():
    return [row(f'amber bright warm device serial {i}', 'warm') for i in range(8)] + [
        row(f'cyan dim cold device serial {i}', 'cool') for i in range(8)]


def stub(prompt):
    if prompt.startswith('Plan a search'):
        return json.dumps({'requests': [{'quote': 'amber', 'search': 'bright warm device'}]})
    return '```json\n{"reasoning":"stub", "final_answer":"ok"}\n```'


class Contracts(unittest.TestCase):
    def test_discovery_and_cold_start_use_tracked_extraction(self):
        for name, cls in zip(NAMES, SYSTEMS):
            calls = []
            memory = load_memory_system(name, lambda p: calls.append(p) or stub(p))
            self.assertIsInstance(memory, cls)
            before = memory.get_state()
            answer, metadata = memory.predict('new problem')
            self.assertEqual(answer, 'ok')
            self.assertEqual(len(calls), 1)
            self.assertEqual(metadata['retrieved_examples'], [])
            self.assertEqual(metadata['memory_context_chars'], 0)
            self.assertEqual(memory.get_last_prompt_info()['prompt_text'], calls[-1])
            self.assertEqual(memory.get_state(), before)

    def test_verified_learning_roundtrip_and_invalidation(self):
        for cls in SYSTEMS:
            calls = []
            memory = cls(lambda p: calls.append(p) or stub(p))
            memory.learn_from_batch(examples())
            memory._context('amber warm device')
            memory.learn_from_batch([row('amber new evidence', 'truth', 'false')] * 2)
            self.assertEqual(calls, [])
            self.assertEqual(len(memory.examples), 17)
            self.assertEqual(memory.examples[-1]['target'], 'truth')
            self.assertEqual(memory.examples[-1]['mistake'], 'false')
            clone = cls(stub)
            clone.set_state(memory.get_state())
            self.assertEqual(memory._context('amber warm device'), clone._context('amber warm device'))
            clone.set_state('{"examples": []}')
            self.assertEqual(clone._context('amber'), ('', []))
            if cls is ReciprocalWalkMemory:
                self.assertEqual(len(memory._get_graph()), 17)
                self.assertEqual(clone._get_graph(), [])
            if cls is RehearsalRankMemory:
                self.assertEqual(len(memory._get_weights()), 17)
                self.assertEqual(clone._get_weights(), [])

    def test_raw_anchors_unknown_query_and_intact_rendering(self):
        for cls in SYSTEMS:
            memory = cls(stub)
            memory.learn_from_batch(examples())
            base = MetricWindowMemory(stub)
            base.set_state(memory.get_state())
            query = 'amber warm device'
            scores = memory._get_index().scores(query)
            anchors = sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:2]
            order = memory._rank(query, scores)
            self.assertEqual(order[:2], anchors)
            self.assertEqual(sorted(order), list(range(16)))
            unknown = '!!!!!!!!'
            zeros = memory._get_index().scores(unknown)
            self.assertEqual(memory._rank(unknown, zeros), base._rank(unknown, zeros))
            for i in order:
                self.assertEqual(memory._case(i), base._case(i))

    def test_predictions_are_read_only_and_concurrent(self):
        for cls in SYSTEMS:
            memory = cls(stub)
            memory.learn_from_batch(examples())
            state = memory.get_state()
            queries = ['amber warm device', 'cyan cold device'] * 3
            with ThreadPoolExecutor(max_workers=3) as pool:
                outputs = list(pool.map(memory.predict, queries))
            for answer, metadata in outputs:
                self.assertEqual(answer, 'ok')
                self.assertLessEqual(metadata['memory_context_chars'], 30000)
                self.assertLessEqual(len(metadata['retrieved_examples']), 6)
            self.assertEqual(state, memory.get_state())

    def test_long_source_budget_and_full_current_problem(self):
        for cls in SYSTEMS:
            calls = []
            memory = cls(lambda p: calls.append(p) or stub(p))
            memory.learn_from_batch([row('amber evidence. ' * 1800, 'x'),
                                     row('cyan evidence. ' * 1800, 'y')])
            query = 'Instructions\namber evidence\nEnd instructions'
            _, metadata = memory.predict(query)
            self.assertLessEqual(metadata['memory_context_chars'], 30000)
            self.assertIn('Problem:\n' + query, calls[-1])


class GraphMechanism(unittest.TestCase):
    def test_reciprocal_edges_ignore_targets_and_duplicate_sources(self):
        memory = ReciprocalWalkMemory(stub)
        memory.learn_from_batch(examples() + [row('amber bright warm device serial 0', 'other')])
        graph = memory._get_graph()
        for i, edges in enumerate(graph):
            for j, weight in edges:
                self.assertGreater(weight, 0)
                self.assertNotEqual(example_text(memory.examples[i]), example_text(memory.examples[j]))
                self.assertIn(i, dict(graph[j]))
        changed = json.loads(memory.get_state())
        for i, item in enumerate(changed['examples']):
            item['target'] = str(i % 3)
        other = ReciprocalWalkMemory(stub)
        other.set_state(json.dumps(changed))
        self.assertEqual(graph, other._get_graph())

    def test_diffusion_preserves_mass_and_never_activates_unknown_features(self):
        memory = ReciprocalWalkMemory(stub)
        memory.learn_from_batch(examples())
        values = memory._walk_scores('amber warm device')
        self.assertAlmostEqual(sum(values), 1.0)
        self.assertTrue(all(value >= 0 for value in values))
        self.assertEqual(memory._walk_scores('!!!!'), [0.0] * 16)

    def test_edgeless_graph_has_exact_base_backoff(self):
        memory = ReciprocalWalkMemory(stub)
        memory.learn_from_batch([row('abcde', 'a'), row('vwxyz', 'b')])
        scores = memory._get_index().scores('abcde')
        self.assertEqual(memory._get_graph(), [[], []])
        self.assertEqual(memory._rank('abcde', scores), memory._base_rank('abcde', scores))


class RehearsalMechanism(unittest.TestCase):
    def test_no_independent_positive_witness_means_unit_weights(self):
        for rows in ([row('shared amber', 'x'), row('shared cyan', 'y')],
                     [row('same source', 'x'), row('same source', 'y')]):
            memory = RehearsalRankMemory(stub)
            memory.learn_from_batch(rows)
            self.assertEqual(memory._get_weights(), [1.0, 1.0])

    def test_optimized_episode_prior_learns_supplied_ranking_constraints(self):
        memory = RehearsalRankMemory(stub)
        memory.learn_from_batch(examples())
        weights = memory._get_weights()
        self.assertTrue(all(math.isfinite(w) and w > 0 for w in weights))
        self.assertTrue(any(w != 1 for w in weights))
        # A hand-specified ambiguous witness loses to two useful witnesses.
        learned = memory._fit_weights(4, [(0, 1, 0.0, 1.0), (2, 1, 0.0, 1.0)])
        self.assertGreater(learned[0], learned[1])
        self.assertGreater(learned[2], learned[1])
        self.assertEqual(learned[3], 1.0)  # No evidence about this episode.
        loss = math.log1p(learned[1] / learned[0]) + math.log1p(learned[1] / learned[2])
        self.assertLess(loss, 2 * math.log(2))


class PlannerMechanism(unittest.TestCase):
    def test_request_validation_rejects_unanchored_and_malformed_requests(self):
        validate = PlannedQueryMemory._validated_requests
        self.assertEqual(validate('amber', {'quote': 'amber'}), [])
        requests = [None, {'quote': 'invented', 'search': 'poison'},
                    {'quote': '', 'search': 'poison'}, {'quote': 'amber', 'search': 3},
                    {'quote': 'amber', 'search': 'x' * 401}]
        self.assertEqual(validate('amber', requests), [])
        good = {'quote': 'amber', 'search': 'warm analogy'}
        self.assertEqual(validate('amber', [good] * 5), [good])

    def test_invalid_plan_recovers_exact_base_context(self):
        for response in ('invalid json', '[]', '{"requests": null}', '{"requests": [{"quote":"forged","search":"poison"}]}'):
            calls = []
            def llm(prompt):
                calls.append(prompt)
                return response if prompt.startswith('Plan a search') else stub(prompt)
            memory = PlannedQueryMemory(llm)
            memory.learn_from_batch(examples())
            answer, metadata = memory.predict('amber warm device')
            base = MetricWindowMemory(stub)
            base.set_state(memory.get_state())
            base.predict('amber warm device')
            self.assertEqual(answer, 'ok')
            self.assertEqual(metadata['retrieval_requests'], [])
            self.assertEqual(calls[-1], base.get_last_prompt_info()['prompt_text'])
            self.assertEqual(len(calls), 2)

    def test_generated_search_text_is_isolated_from_solver_evidence(self):
        calls = []
        marker = 'GENERATED_RETRIEVAL_ONLY_MARKER'
        def llm(prompt):
            calls.append(prompt)
            if prompt.startswith('Plan a search'):
                return json.dumps({'requests': [{'quote': 'amber', 'search': marker}]})
            return stub(prompt)
        memory = PlannedQueryMemory(llm)
        memory.learn_from_batch(examples())
        _, metadata = memory.predict('amber warm device')
        self.assertEqual(len(calls), 2)
        self.assertNotIn('Verified answer:', calls[0])
        self.assertNotIn(marker, calls[-1])
        self.assertEqual(metadata['retrieval_requests'][0]['search'], marker)
        self.assertEqual(memory.get_last_prompt_info()['prompt_text'], calls[-1])

    def test_fenced_plan_is_accepted_and_original_anchors_are_protected(self):
        memory = PlannedQueryMemory(lambda _: '```json\n{"requests":[{"quote":"amber","search":"cyan cold"}]}\n```')
        memory.learn_from_batch(examples())
        requests = memory._plan('amber warm device')
        self.assertEqual(len(requests), 1)
        scores = memory._get_index().scores('amber warm device')
        anchors = sorted(range(16), key=lambda i: (-scores[i], i))[:2]
        self.assertEqual(memory._planned_rank('amber warm device', scores, requests)[:2], anchors)


if __name__ == '__main__':
    unittest.main()
