import contextlib
import io
import json
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import adaptive_split as split
from adaptive_split_backend import Backend, score_held_out, stage_project
from text_classification import adaptive_split_worker as worker


SETTINGS = {
    "seed": 42,
    "model": "openrouter/openai/gpt-oss-120b",
    "inner_loop": {"mode": "offline", "num_epochs": 1},
}


class MockBackend(Backend):
    def __init__(self):
        self.proposals = []
        self.evaluations = []
        self.interrupt = False
        self.interrupt_final = False
        self.pause_at = None
        self.pause_all = False

    def propose(self, folder, context, rounds):
        iteration = context["iteration"]
        self.proposals.append(context)
        transition = context["required_new_focus"]
        focus = f"focus {iteration}" if transition else None
        pause = {direction: "No new hypothesis" for direction in context["active"]} if (
            self.pause_all and iteration == self.pause_at) else {}
        if iteration == self.pause_at and not self.pause_all:
            pause = {"global": "Try the complement first"}
        active = set(context["active"]) - pause.keys()
        if transition:
            directions = ["global", "complement", "complement"]
        elif not active:
            directions = []
        elif active == {"global", "complement"}:
            directions = ["global", "global", "complement"]
        else:
            directions = [next(iter(active))] * 3
        candidates = []
        for index, direction in enumerate(directions):
            name = f"candidate_{iteration}_{index}"
            candidates.append({
                "name": name, "file": f"agents/{name}.py", "code": f"# {name}",
                "direction": direction, "base_system": "no_memory",
                "routing_condition": f"condition {name}" if direction == "complement" else None,
                "hypothesis": "The new memory handles the observed pattern.",
            })
        return {"iteration": iteration, "focus": focus, "pause": pause, "candidates": candidates}, {
            "attempt": f"{iteration:06d}-{len(self.proposals)}", "calls": 1,
            "input_tokens": 20, "output_tokens": 30, "cost_usd": 0.01,
        }

    def evaluate(self, folder, name, dataset_split, ids, settings, phase):
        job = folder / "evaluations" / name
        rows = split.read_predictions(job, dataset_split)
        missing = [row for row in ids if row not in rows]
        self.evaluations.append((name, dataset_split, missing, phase))
        if self.interrupt_final and dataset_split == "test":
            self.interrupt_final = False
            raise KeyboardInterrupt()
        if not (job / "trained.json").exists():
            split.write_json(job / "trained.json",
                             {"state": "{}", "usage": {"calls": 1, "input_tokens": 2,
                                                       "output_tokens": 3, "cost_usd": 0.01}})
            split.write_json(job / "identity.json", {})
        cutoff = 30 if name in {"candidate_4_1", "candidate_4_2"} else 25
        # Old complements rescue just a few routed errors, later variants keep
        # A's score and let the stagnation counters drive the next rotation.
        for row in missing:
            value = int(row)
            ok = value <= 25 or 26 <= value <= cutoff
            split.write_json(job / dataset_split / f"{row}.json", {
                "was_correct": ok, "prediction": "P", "target": "T", "context_len": 100,
            })
            if self.interrupt and name.startswith("candidate_"):
                self.interrupt = False
                raise KeyboardInterrupt()
        rows = split.read_predictions(job, dataset_split)
        return {row: rows[row] for row in ids}

    def route(self, job, dataset_split, rule, settings):
        return [str(index) for index in range(21, 31)]


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.control = self.root / "control"
        self.adaptive = self.root / "adaptive"
        self.backend = MockBackend()
        self.mock_paths = patch.object(split, "run_path", side_effect=lambda name: self.root / name)
        self.mock_paths.start()
        self.addCleanup(self.mock_paths.stop)
        self.output = contextlib.redirect_stdout(io.StringIO())
        self.output.__enter__()
        self.addCleanup(self.output.__exit__, None, None, None)

    def start(self, folder, mode, iterations, shared=None):
        split.initialize_run(folder, SETTINGS, mode, shared)
        split.run_search(folder, self.backend, SETTINGS, mode, iterations, False)

    def test_baseline_only_freezes_both_scores_for_later_search(self):
        from benchmark import load_config

        args = SimpleNamespace(
            run_name="adaptive", adaptive_split=True, model=SETTINGS["model"],
            jev_model=None, jev_served_model=None, propose_timeout=1, warmup_from=None,
            test=False, baseline_only=True, iterations=20, resume_pending=False,
        )
        with patch("adaptive_split_backend.Backend", return_value=self.backend):
            split.run_experiment(args, load_config(), [])
            checkpoint = split.snapshot_path(self.adaptive, 0)
            saved = checkpoint.read_bytes()
            self.assertEqual([r["iteration"] for r in split.history(self.adaptive)], [0])
            self.assertEqual([(name, dataset, len(rows)) for name, dataset, rows, _ in
                              self.backend.evaluations], [("no_memory", "val", 50), ("fewshot_all", "val", 50)])
            self.assertTrue((self.adaptive / "LawBench/fewshot_all/gpt-oss-120b/val.json").is_file())
            split.run_experiment(args, load_config(), [])
            self.assertEqual(len(self.backend.evaluations), 2)
            self.assertFalse(self.backend.proposals)
            args.baseline_only = False
            args.iterations = 1
            split.run_experiment(args, load_config(), [])
        self.assertEqual(checkpoint.read_bytes(), saved)
        self.assertEqual(len(self.backend.evaluations), 5)
        self.assertEqual([item["iteration"] for item in self.backend.proposals], [1])

    def test_shared_warmup_and_seven_plus_five(self):
        self.start(self.control, "control", 7)
        self.start(self.adaptive, "adaptive", 6, shared="control")
        first = split.history(self.adaptive)
        self.assertEqual(first[-1]["iteration"], 7)
        self.assertEqual(first[1], split.history(self.control)[1])
        self.start(self.adaptive, "adaptive", 5)
        self.assertEqual([r["iteration"] for r in split.history(self.adaptive)], list(range(13)))
        self.assertFalse((self.adaptive / "finalized.json").exists())
        comparison = split.compare_runs(self.control, self.adaptive)
        self.assertEqual([row["iteration"] for row in comparison["comparison"]], list(range(1, 8)))
        complement = next(r for r in first[4]["candidates"] if r["direction"] == "complement")
        self.assertEqual(complement["total"], 50)
        self.assertEqual(complement["groups"]["B"]["rescued"], 5)
        self.assertEqual(complement["groups"]["A"]["paired_total"], 6)
        self.assertEqual(len(complement["evaluated_rows"]), 16)
        self.assertTrue(all(len(r["candidates"]) == 3 for r in split.history(self.adaptive)[1:]))
        self.assertTrue(all(entry[1] == "val" for entry in self.backend.evaluations))

    def test_rotation_preserves_old_pair_and_resets_complement_patience(self):
        self.start(self.adaptive, "adaptive", 9)
        rounds = split.history(self.adaptive)
        self.assertEqual(rounds[4]["state"]["focus"], "focus 4")
        self.assertEqual(rounds[7]["state"]["complement_stale"], 3)
        self.assertEqual(rounds[8]["state"]["focus"], "focus 8")
        self.assertEqual(rounds[8]["state"]["complement_stale"], 1)
        self.assertEqual(rounds[8]["best_pair"], rounds[4]["best_pair"])
        self.assertEqual([item["direction"] for item in rounds[8]["candidates"]],
                         ["global", "complement", "complement"])

    def test_pause_reallocates_slots_and_all_paused_can_restart(self):
        self.backend.pause_at = 5
        self.start(self.adaptive, "adaptive", 5)
        paused = split.history(self.adaptive)[-1]
        self.assertEqual(paused["state"]["paused"], ["global"])
        self.assertTrue(all(item["direction"] == "complement" for item in paused["candidates"]))
        self.backend.pause_at = 6
        self.backend.pause_all = True
        self.start(self.adaptive, "adaptive", 4)
        self.assertEqual(split.history(self.adaptive)[-1]["iteration"], 5)
        self.assertTrue((self.adaptive / "last_pause.json").exists())
        self.backend.pause_at = None
        self.start(self.adaptive, "adaptive", 1)
        self.assertEqual(split.history(self.adaptive)[-1]["iteration"], 6)

    def test_resume_reuses_pending_proposal_and_completed_rows(self):
        self.backend.interrupt = True
        with self.assertRaises(KeyboardInterrupt):
            self.start(self.adaptive, "adaptive", 1)
        with self.assertRaisesRegex(ValueError, "resume-pending"):
            self.start(self.adaptive, "adaptive", 1)
        split.run_search(self.adaptive, self.backend, SETTINGS, "adaptive", 1, True)
        self.assertEqual(len(self.backend.proposals), 1)
        name = "candidate_1_0"
        retries = [ids for item, _, ids, _ in self.backend.evaluations if item == name]
        self.assertEqual([len(rows) for rows in retries], [50, 49])
        self.assertNotIn("1", retries[-1])
        self.assertFalse((self.adaptive / "pending_eval.json").exists())

    def test_explicit_test_freezes_the_requested_checkpoint_even_if_interrupted(self):
        self.start(self.control, "control", 6)
        self.start(self.adaptive, "adaptive", 5, shared="control")
        self.backend.interrupt_final = True
        with self.assertRaises(KeyboardInterrupt):
            split.finalize(self.adaptive, self.backend, SETTINGS, 4)
        saved = split.read_json(self.adaptive / "finalized.json")
        self.assertEqual((saved["iteration"], saved["status"]), (4, "in_progress"))
        with self.assertRaisesRegex(ValueError, "different iteration"):
            split.finalize(self.adaptive, self.backend, SETTINGS, 5)
        final = split.finalize(self.adaptive, self.backend, SETTINGS, 4)
        self.assertEqual(final["status"], "complete")
        self.assertEqual(final["pair_results"]["test"]["total"], 100)
        self.assertEqual(final["pair_results"]["val"]["complement_alone"]["total"], 50)
        self.assertEqual(final["selected"]["direction"], "complement")
        self.assertTrue((self.adaptive / "frontier.json").is_file())
        exported = self.adaptive / "results/LawBench/candidate_4_1/gpt-oss-120b/test.json"
        self.assertEqual(split.read_json(exported)["total"], 100)
        split.finalize(self.control, self.backend, SETTINGS, 4)
        self.assertIn("test", split.compare_runs(self.control, self.adaptive))

    def test_allowlist_does_not_stage_test_or_existing_logs(self):
        split.initialize_run(self.adaptive, SETTINGS, "adaptive", None)
        stage = self.root / "stage"
        stage.mkdir()
        code = stage_project(stage, (self.adaptive / "agents").glob("*.py"), ("train", "val"))
        self.assertEqual({p.name for p in (code / "data/crime_prediction").glob("*.jsonl")},
                         {"train.jsonl", "val.jsonl"})
        self.assertFalse((code / "logs").exists())
        self.assertFalse((code / "evaluate_lawbench_frontier_oracle.py").exists())

    def test_completed_checkpoint_reports_match_the_proposer_view(self):
        self.start(self.adaptive, "adaptive", 1)
        rounds = split.history(self.adaptive)
        stage = self.root / "stage"
        stage.mkdir()
        context = split.round_context(rounds[-1]["state"], 2, "adaptive", [], [])
        logs = Backend([], 1).proposer_logs(stage, self.adaptive, context, rounds)
        for name in ("frontier_val.json", "evolution_summary.jsonl", "summary.json",
                     "LawBench/no_memory/gpt-oss-120b/val.json",
                     "LawBench/no_memory/gpt-oss-120b/memory.json",
                     "LawBench/no_memory/gpt-oss-120b/log.jsonl"):
            self.assertEqual((logs / name).read_bytes(), (self.adaptive / name).read_bytes())
        frontier = split.read_json(self.adaptive / "frontier_val.json")
        self.assertEqual(set(frontier), {"LawBench", "_pareto"})
        self.assertEqual(frontier["_pareto"][0]["val_accuracy"], 50)
        rows = [json.loads(line) for line in (logs / "evolution_summary.jsonl").read_text(
            encoding="utf-8").splitlines()]
        self.assertEqual([row["iteration"] for row in rows], [1, 1, 1])
        self.assertEqual(set(rows[0]), {
            "iteration", "system", "avg_val", "axis", "hypothesis", "delta", "outcome", "timing_s",
        })
        self.assertEqual(rows[0]["outcome"], "50.0% (+0.0)")
        self.assertNotIn("timing_s", rows[1])
        self.assertFalse((logs / "results").exists())

    def test_context_frontier_recovers_routed_cost_from_saved_predictions(self):
        split.initialize_run(self.adaptive, SETTINGS, "adaptive", None)
        short = {"name": "short", "direction": "global", "correct": 1, "accuracy": 0.5, "total": 2}
        long = {**short, "name": "long", "correct": 2, "accuracy": 1, "memory_context_chars": 150}
        dominated = {**short, "name": "dominated", "memory_context_chars": 90}
        pair = {**short, "name": "complement", "direction": "complement", "correct": 2,
                "accuracy": 1, "anchor": "short", "routed_rows": ["2"]}
        predictions = self.adaptive / "evaluations"
        for name, lengths in (("short", (20, 20)), ("complement", (1000, 200))):
            for row, length in enumerate(lengths, 1):
                split.write_json(predictions / name / "val" / f"{row}.json", {
                    "was_correct": name == "complement" or row == 1, "context_len": length,
                    "prediction": "P", "target": "T",
                })
        split.write_search_views(self.adaptive, [{
            "iteration": 1, "candidates": [short, long, dominated, pair],
            "best_single": long, "best_pair": pair,
        }])
        frontier = split.read_json(self.adaptive / "frontier_val.json")
        self.assertEqual(frontier["_pareto"], [
            {"system": "complement", "val_accuracy": 100, "ctx_len": 110},
            {"system": "short", "val_accuracy": 50, "ctx_len": 20},
        ])
        self.assertEqual(frontier["LawBench"]["best_system"], "complement")
        rows = split.read_predictions(predictions / "short", "val")
        self.assertEqual(split.aggregate(rows)["memory_context_chars"], 20)

    def test_proposer_transcript_saves_events_and_redacts_api_key(self):
        api_key = "mock-proposer-secret"
        events = [
            {"type": "assistant", "message": {"content": [{"type": "text", "text": api_key}]}},
            {"type": "result", "session_id": "session", "usage": {"input_tokens": 12}},
        ]
        parsed = Backend.log_proposer_session(
            self.adaptive, "000001-mock", "meta-harness", ["claude"], "prompt",
            "\n".join(json.dumps(event) for event in events), api_key.encode(), 0,
            time.monotonic(), api_key,
        )
        logged = Path(parsed.log_dir)
        self.assertEqual(logged.parent, self.adaptive / "claude_sessions")
        self.assertRegex(logged.name, r"^\d{8}_\d{6}_iter1$")
        self.assertEqual(split.read_json(logged / "meta.json")["token_usage"]["input_tokens"], 12)
        for name in ("meta.json", "events.jsonl", "response.md"):
            text = (logged / name).read_text(encoding="utf-8")
            self.assertIn("[REDACTED]", text)
            self.assertNotIn(api_key, text)

    def test_test_solver_cannot_read_held_out_answers(self):
        split.initialize_run(self.adaptive, SETTINGS, "adaptive", None)
        stage = self.root / "stage"
        stage.mkdir()
        source = self.root / "test.jsonl"
        source.write_text(json.dumps({"question": "case", "answer": "盗窃"}), encoding="utf-8")
        with patch("adaptive_split_backend.data_path", return_value=source):
            code = stage_project(stage, (self.adaptive / "agents").glob("*.py"), ("test",))
        staged = split.read_json(code / "data/crime_prediction/test.jsonl")
        self.assertEqual(staged, {"question": "case", "answer": ""})
        with patch("data.load_mce_dataset", return_value=[{"target": "盗窃"}]):
            rows = score_held_out(self.adaptive, "no_memory", {"1": {"prediction": "盗窃"}}, 42)
        self.assertTrue(rows["1"]["was_correct"])
        scored = self.adaptive / "test_predictions/no_memory/1.json"
        self.assertEqual(split.read_json(scored)["target"], "盗窃")

    def test_rejects_fewer_than_three_proposals(self):
        context = split.round_context(split.initial_state(), 2, "adaptive", [], [])
        with self.assertRaisesRegex(ValueError, "exactly three"):
            split.validate_proposal({"iteration": 2, "candidates": []}, context, [])

    def test_comparison_stops_at_twenty_with_a_later_checkpoint(self):
        self.start(self.control, "control", 1)
        self.start(self.adaptive, "adaptive", 0, shared="control")
        first = split.history(self.control)[-1]
        for number in range(2, 22):
            for folder in (self.control, self.adaptive):
                split.write_json(split.snapshot_path(folder, number), {**first, "iteration": number})
        report = split.compare_runs(self.control, self.adaptive)
        self.assertEqual(report["comparison"][-1]["iteration"], 20)
        self.assertTrue(split.snapshot_path(self.adaptive, 21).exists())

    def test_jev_threshold_and_shared_rule_cache(self):
        backend = Backend([], 1)
        settings = {**SETTINGS, "jev_model": "test-request", "jev_served_model": "test-served"}
        outputs = {"boundary": 0.5, "selected": 0.7}

        def decide(model, served, rule, text):
            return {"score": outputs[text], "served_model": served, "usage": {
                "calls": 1, "input_tokens": 1, "output_tokens": 1, "cost_usd": 0.01,
            }}

        with (patch("adaptive_split_backend.problem_texts", return_value={"1": "boundary", "2": "selected"}),
              patch("adaptive_split_backend.jev_decision", side_effect=decide) as mocked):
            for name in ("candidate_one", "candidate_two"):
                path = self.adaptive / "evaluations" / name
                self.assertEqual(backend.route(path, "val", "same condition", settings), ["2"])
        self.assertEqual(mocked.call_count, 2)
        self.assertEqual(backend.usage(self.adaptive)["jev"]["calls"], 2)

    def test_solver_worker_saves_training_and_partial_rows(self):
        settings = {**SETTINGS, "model": "mock", "api_base": None,
                    "inner_loop": {"temperature": 0, "mode": "offline", "batch_size": 1, "num_epochs": 1}}
        llm = Mock(total_cost=0)
        llm.get_usage.return_value = {"calls": 0, "input_tokens": 0, "output_tokens": 0}
        memory = Mock()
        memory.predict.return_value = ("answer", {})
        memory.get_last_prompt_info.return_value = {}
        memory.get_state.return_value = "{}"
        sample = [{"input": f"question {row}", "target": "answer"} for row in range(3)]
        with (patch.object(worker, "LLM", return_value=llm),
              patch.object(worker, "load_memory_system", return_value=memory),
              patch.object(worker, "run_inner_loop") as train,
              patch.object(worker, "get_evaluator", return_value=lambda pred, gold: pred == gold),
              patch.object(worker, "examples", return_value=sample)):
            request = {"settings": settings, "split": "val", "name": "no_memory", "phase": "search"}
            worker.run({**request, "rows": ["2"]}, self.root)
            worker.run({**request, "rows": ["1", "3"]}, self.root)
        self.assertEqual(train.call_count, 1)
        memory.set_state.assert_called_once_with("{}")
        self.assertEqual(split.correct(split.read_predictions(self.root, "val")), 3)

    def test_worker_builds_lazy_index_before_parallel_predictions_after_restore(self):
        settings = {**SETTINGS, "model": "mock", "api_base": None,
                    "inner_loop": {"temperature": 0, "mode": "offline", "batch_size": 1, "num_epochs": 1}}
        llm = Mock(total_cost=0)
        llm.get_usage.return_value = {"calls": 0, "input_tokens": 0, "output_tokens": 0}
        ready = False

        def restore(state):
            nonlocal ready
            self.assertEqual(state, "saved memory")
            ready = False

        def rebuild():
            nonlocal ready
            self.assertIs(threading.current_thread(), threading.main_thread())
            ready = True

        def predict(question):
            self.assertTrue(ready, "Prediction started with an incomplete retrieval index.")
            self.assertIsNot(threading.current_thread(), threading.main_thread())
            return "answer", {}

        memory = SimpleNamespace(set_state=restore, _rebuild_index=rebuild,
                                 predict=predict, get_last_prompt_info=lambda: {})
        split.write_json(self.root / "trained.json", {"state": "saved memory"})
        original = (self.root / "trained.json").read_bytes()
        sample = [{"input": f"question {row}", "target": "answer"} for row in range(8)]
        with (patch.object(worker, "LLM", return_value=llm),
              patch.object(worker, "load_memory_system", return_value=memory),
              patch.object(worker, "run_inner_loop") as train,
              patch.object(worker, "get_evaluator", return_value=lambda pred, gold: pred == gold),
              patch.object(worker, "examples", return_value=sample)):
            for dataset_split in ("val", "test"):
                worker.run({"settings": settings, "split": dataset_split, "name": "candidate",
                            "phase": "search", "rows": list(map(str, range(1, 9)))}, self.root)
        train.assert_not_called()
        self.assertEqual((self.root / "trained.json").read_bytes(), original)
        self.assertEqual(split.correct(split.read_predictions(self.root, "val")), 8)
        self.assertEqual(len(split.read_predictions(self.root, "test")), 8)
