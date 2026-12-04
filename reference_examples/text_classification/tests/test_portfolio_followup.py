import io
from contextlib import redirect_stdout
from pathlib import Path
from subprocess import CompletedProcess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import evaluate_portfolio_followup as followup
from adaptive_split import atomic_text, extended_path, files_hash, read_json, write_json
from adaptive_split_backend import Backend


class FollowupTests(unittest.TestCase):
    def test_embedding_and_jev_caches_support_long_paths_and_reuse(self):
        import sys
        from types import SimpleNamespace
        import numpy as np
        import adaptive_portfolio_routing as routing

        temporary = TemporaryDirectory()
        temporary.name = str(extended_path(Path(temporary.name)))
        with temporary as directory:
            root = Path(directory.removeprefix("\\\\?\\")) / ("a" * 90) / ("b" * 90)
            model = unittest.mock.Mock()
            model.tokenizer.return_value = {"input_ids": [[1, 2]]}
            model.encode.return_value = np.ones((1, 1024))
            constructor = unittest.mock.Mock(return_value=model)
            with patch.dict(sys.modules, {"sentence_transformers": SimpleNamespace(SentenceTransformer=constructor)}):
                first = routing.embeddings(root, "val", {"1": "question"})
                second = routing.embeddings(root, "val", {"1": "question"})
            np.testing.assert_array_equal(first["1"], second["1"])
            constructor.assert_called_once()
            self.assertEqual(list(extended_path(root / "embeddings/val").glob("*.tmp")), [])
            settings = {"jev_model": "mock", "jev_served_model": "mock-snapshot"}
            with patch("adaptive_split_backend.request_jev", return_value={"score": 0.7}) as request:
                before = Backend.score_portfolio(root, "selection", "val", {"1": {"question": "q"}},
                                                 "instructions", settings, "first")
                after = Backend.score_portfolio(root, "selection", "val", {"1": {"question": "q"}},
                                                "instructions", settings, "second")
            request.assert_called_once()
            self.assertEqual(before, after)

    def test_reuses_prediction_with_windows_long_path_and_preserves_existing_copy(self):
        temporary = TemporaryDirectory()
        temporary.name = str(extended_path(Path(temporary.name)))
        with temporary as directory:
            root = Path(directory.removeprefix("\\\\?\\"))
            source = root / "cache" / ("a" * 90) / ("b" * 90) / ("c" * 90) / "1.json"
            destination = root / "routing" / ("d" * 90) / ("e" * 90) / ("f" * 90) / "1.json"
            write_json(source, {"prediction": "saved answer"})
            followup.copy_saved(source, destination)
            self.assertEqual(read_json(destination), {"prediction": "saved answer"})
            write_json(source, {"prediction": "different answer"})
            followup.copy_saved(source, destination)
            self.assertEqual(read_json(destination), {"prediction": "saved answer"})
            self.assertEqual(list(extended_path(destination.parent).glob("*.tmp")), [])

    def test_routing_test_reuses_frontier_anchor_and_scores_only_assigned_complement(self):
        with TemporaryDirectory() as temporary, redirect_stdout(io.StringIO()):
            root = Path(temporary)
            output = root / "followup" / "000020-routing-test"
            frontier = root / "followup" / "000020-frontier-test-core"
            test = root / "test.jsonl"
            atomic_text(test, '{"question":"q1","answer":"A"}\n{"question":"q2","answer":"B"}\n')
            candidates = {}
            names = ["anchor", "complement", "unused"]
            for name in names:
                job = root / "evaluations" / name
                write_json(job / "trained.json", {"state": name})
                candidates[name] = {
                    "job": str(job), "identity": {"sources": {}},
                    "training_hash": files_hash([job / "trained.json"])["trained.json"],
                }
            plan = {"iteration": 20, "settings": {"seed": 0}, "names": names,
                    "selection": {"anchor": "anchor", "accepted": names}, "candidates": candidates}
            write_json(frontier / "plan.json", plan)
            write_json(frontier / "test-data.json", files_hash([test]))
            cached = frontier / "test" / "evaluations" / "anchor"
            followup.copy_saved(root / "evaluations" / "anchor" / "trained.json", cached / "trained.json")
            rows = followup.randomized_ids(test, 0)
            write_json(cached / "test" / "1.json", {"prediction": rows["1"]["answer"], "context_len": 1})
            write_json(cached / "test" / "2.json", {"prediction": "wrong", "context_len": 1})

            def worker(job, paths, request, **kwargs):
                self.assertEqual((request["name"], request["rows"]), ("complement", ["2"]))
                write_json(job / "test" / "2.json", {"prediction": rows["2"]["answer"], "context_len": 1})

            backend = Backend([], 0)
            scores = {"anchor": {"1": 0.5, "2": 0.4}, "complement": {"1": 0.5, "2": 0.6},
                      "unused": {"1": 0.1, "2": 0.1}}
            with (patch.object(followup, "data_path", return_value=test),
                  patch.object(followup.HarnessScorer, "score", side_effect=scores.__getitem__),
                  patch.object(backend, "run_worker", side_effect=worker) as calls):
                followup.routing_test(root, output, backend, plan, {}, {})
                followup.routing_test(root, output, backend, plan, {}, {})
            self.assertEqual(calls.call_count, 1)
            result = read_json(output / "test_summary.json")
            self.assertEqual((result["anchor"]["correct"], result["routed"]["correct"]), (1, 2))
            self.assertEqual(result["assignments"], {"1": "anchor", "2": "complement"})
            self.assertEqual(result["routing_counts"], {"anchor": 1, "complement": 1, "unused": 0})
            self.assertEqual(read_json(output / "plan.json")["test_routing_counts"], result["routing_counts"])
            self.assertEqual((result["rescued"], result["lost"]), (["2"], []))

    def test_frozen_selection_accepts_logging_upgrade_on_resume(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "frozen_test_selection.json"
            selection = {"accepted": ["a", "b"], "validation": {"assignments": {"1": "a", "2": "b"}},
                         "trials": [{"portfolio_size": 1, "name": "b", "assignments": {"1": "a", "2": "a"}}]}
            plan = {"selection": selection, "search_evidence": "original"}
            write_json(path, plan)

            followup.save_plan(path, plan)
            followup.save_plan(path, plan, test_routing_counts={"a": 2, "b": 0})
            followup.save_plan(path, plan)
            result = read_json(path)
            self.assertEqual(result["selection"]["validation"]["routing_counts"], {"a": 1, "b": 1})
            self.assertEqual(result["selection"]["trials"][0]["routing_counts"], {"a": 2, "b": 0})
            self.assertEqual(result["test_routing_counts"], {"a": 2, "b": 0})
            with self.assertRaisesRegex(ValueError, "Frozen inputs changed"):
                followup.save_plan(path, {**plan, "search_evidence": "changed"})

    def test_holdout_split_has_disjoint_ids_and_question_text(self):
        raw, train, val = followup.held_out_rows(42)
        self.assertEqual((len(raw), len(train), len(val)), (200, 150, 50))
        self.assertEqual(set(train) | set(val), set(range(1, 201)))
        self.assertFalse(set(train) & set(val))
        self.assertEqual(followup.held_out_rows(42)[2], val)
        self.assertFalse({raw[i - 1]["question"] for i in train} & {raw[i - 1]["question"] for i in val})

    def test_build_and_evaluation_mounts_keep_holdout_answers_on_host(self):
        with TemporaryDirectory() as temporary, redirect_stdout(io.StringIO()):
            root = Path(temporary)
            output = root / "study"
            atomic_text(root / "agents" / "dummy.py", "# archived harness")
            rows = [{"question": "training question", "answer": "training answer"},
                    {"question": "held-out question", "answer": "held-out answer"}]
            train, val = followup.materialize_split(output, rows, [1], [2])
            plan = {"train_source_rows": [1], "settings": {"model": "mock"},
                    "candidates": {"dummy": {"identity": {"sources": {"dummy.py": "unused"}}}}}
            backend = Backend([], 0)

            def container(stage, command, env_names, timeout, output):
                request = read_json(stage / "request.json")
                data = stage / "text_classification/data/crime_prediction"
                if request.get("train_only"):
                    self.assertEqual(sorted(p.name for p in data.iterdir()), ["train.jsonl"])
                    self.assertEqual(followup.read_rows(data / "train.jsonl"), [rows[0]])
                    write_json(output / "trained.json", {"state": "rebuilt memory"})
                else:
                    self.assertEqual(sorted(p.name for p in data.iterdir()), ["test.jsonl"])
                    self.assertEqual(followup.read_rows(data / "test.jsonl"),
                                     [{"question": "held-out question", "answer": ""}])
                    self.assertEqual(read_json(output / "trained.json")["state"], "rebuilt memory")
                    write_json(output / "test" / "1.json",
                               {"prediction": "held-out answer", "context_len": 1})
                return CompletedProcess(command, 0)

            with patch.object(backend, "run_container", side_effect=container) as calls:
                memory = followup.train_memory(root, output, backend, plan, "dummy", train)
                val_rows = followup.randomized_ids(val, 42)
                result = followup.evaluate_rows(root, output, backend, plan, "dummy",
                                                "val", val, val_rows, ["1"], memory)
                restored = followup.evaluate_rows(root, output, backend, plan, "dummy",
                                                  "val", val, val_rows, ["1"], memory)
            self.assertTrue(result["1"]["was_correct"])
            self.assertEqual(result, restored)
            self.assertEqual(calls.call_count, 2)

    def test_jev_uses_search_evidence_even_when_row_ids_match_val(self):
        import numpy as np

        reference = {"1": {"question": "search question", "instruction": "classify"}}
        targets = {"1": {"question": "new val question", "instruction": "classify"}}
        evidence = {"dummy": {"1": {"was_correct": True, "prediction": "search answer"}}}
        scorer = followup.HoldoutScorer(None, None, {"model": "mock"}, "val", evidence,
                                       {"dummy": "description"}, reference, targets)
        with patch("adaptive_portfolio_routing.embeddings", return_value={"1": np.array([1.0])}):
            state = scorer.states("dummy")["1"]
        self.assertEqual(state["target"], targets["1"])
        self.assertEqual(state["harnesses"]["h0"]["examples"],
                         [{**reference["1"], "correct": True, "final_output": "search answer"}])
