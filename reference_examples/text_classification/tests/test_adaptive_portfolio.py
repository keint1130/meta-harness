import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import adaptive_portfolio as portfolio
import adaptive_portfolio_routing as routing
import adaptive_split as split
from adaptive_split_backend import Backend, request_jev
import supplement_portfolio_val as supplement
from test_adaptive_split import MockBackend, SETTINGS


class GroupBackend(MockBackend):
    def __init__(self):
        super().__init__()
        self.groups = []

    def propose(self, folder, context, rounds):
        if context["mode"] == "control":
            return super().propose(folder, context, rounds)
        iteration = context["iteration"]
        self.proposals.append(context)
        open_group = iteration in (2, 3, 4) or context["required_new_group"]
        group = {"id": f"group_{iteration}", "focus": f"focus {iteration}",
                 "condition": f"condition {iteration}"} if open_group else None
        assigned = [*context["active"], *([group["id"]] if group else [])]
        assigned += [assigned[0]] * (3 - len(assigned))
        candidates = []
        for slot, group_id in enumerate(assigned):
            name = f"candidate_fixed_{iteration}_{slot}"
            candidates.append({"name": name, "file": f"agents/{name}.py", "code": f"# {name}",
                               "group": group_id, "base_system": "no_memory",
                               "description": f"Description of {name}", "hypothesis": "Fix recurring failures."})
        return {"iteration": iteration, "new_group": group, "candidates": candidates}, {
            "attempt": f"{iteration:06d}-test", "calls": 1,
            "input_tokens": 20, "output_tokens": 30, "cost_usd": 0.01,
        }

    def score_group(self, folder, condition, descriptions, settings):
        self.groups.append(condition)
        if condition == "condition 3":
            chosen = range(1, 32)
        elif condition == "condition 2":
            chosen = range(21, 31)
        else:
            chosen = range(25, 35)
        return {row: 0.41 if int(row) in chosen else 0.4 for row in portfolio.validation_ids()}


class GroupsTests(unittest.TestCase):
    def test_shared_warmup_resume_overlap_rotation_and_log(self):
        with TemporaryDirectory() as temporary, contextlib.redirect_stdout(io.StringIO()):
            root = Path(temporary)
            backend = GroupBackend()
            control, adaptive = root / "control", root / "portfolio"
            with patch.object(split, "run_path", side_effect=lambda name: root / name):
                split.initialize_run(control, SETTINGS, "control", None)
                split.run_search(control, backend, SETTINGS, "control", 2, False)
                split.initialize_run(adaptive, SETTINGS, "portfolio", "control")
            backend.interrupt = True
            with self.assertRaises(KeyboardInterrupt):
                split.run_search(adaptive, backend, SETTINGS, "portfolio", 1, False)
            self.assertTrue((adaptive / "pending_eval.json").exists())
            split.run_search(adaptive, backend, SETTINGS, "portfolio", 1, True)
            split.run_search(adaptive, backend, SETTINGS, "portfolio", 3, False)
            rounds = split.history(adaptive)
            self.assertEqual(rounds[1], split.history(control)[1])
            self.assertEqual(len([c for c in backend.proposals if c["iteration"] == 2]), 2)
            first_global = [rows for name, _, rows, _ in backend.evaluations if name == "candidate_fixed_2_0"]
            self.assertEqual([len(rows) for rows in first_global], [50, 49])
            self.assertEqual(rounds[3]["group_attempt"]["status"], "out_of_range")
            self.assertEqual(rounds[3]["group_attempt"]["count"], 31)
            first = rounds[4]["state"]["groups"]["group_2"]
            second = rounds[4]["state"]["groups"]["group_4"]
            self.assertEqual(first["evaluated_iterations"], [2, 3, 4])
            self.assertEqual(first["stale"], 3)
            self.assertEqual(set(first["rows"]) & set(second["rows"]), set(map(str, range(25, 31))))
            self.assertEqual(rounds[5]["retired_groups"], ["group_2"])
            self.assertFalse(rounds[5]["state"]["groups"]["group_2"]["active"])
            self.assertIn("group_5", rounds[5]["state"]["groups"])
            self.assertEqual(len(split.compare_runs(control, adaptive)["comparison"]), 2)
            summary = (adaptive / "coverage_progress.md").read_text(encoding="utf-8")
            self.assertIn("Retired after stagnation: group_2", summary)
            self.assertIn("out_of_range (31/50 questions)", summary)
            self.assertLess(split.read_json(adaptive / "question_coverage.json")["50"]["evaluated"],
                            split.read_json(adaptive / "question_coverage.json")["25"]["evaluated"])
            names = [entry["system"] for entry in split.read_json(adaptive / "frontier_val.json")["_pareto"]]
            self.assertNotIn("candidate_fixed_2_1", names)
            observed, _, domains, _ = routing.validation_evidence(adaptive, 2)
            self.assertNotIn("candidate_fixed_3_0", observed)
            self.assertEqual(set(observed["candidate_fixed_2_1"]), set(first["rows"]))
            self.assertEqual(domains["candidate_fixed_2_1"], set(first["rows"]))

    def test_group_progress_and_novelty_use_prior_observations(self):
        old = {"base": {"1": {"was_correct": True}, "2": {"was_correct": False}}}
        groups = {"focus": {"rows": ["1", "2"], "best_name": "base", "best_correct": 1,
                            "stale": 2, "evaluated_iterations": [1, 2]}}
        results = [{"name": name, "group": "focus", "correct": 2, "correct_rows": ["1", "2"]}
                   for name in ("first", "second")]
        portfolio.add_novelty(results, old)
        updates = portfolio.update_groups(groups, results, old, 3)
        self.assertEqual([result["newly_covered_rows"] for result in results], [["2"], ["2"]])
        self.assertEqual(updates["focus"]["improvement"], 1)
        self.assertEqual(groups["focus"]["stale"], 0)
        self.assertEqual(results[0]["rescued"], 1)


class FixtureScorer:
    def __init__(self, *args):
        self.calls = []
        self.fail = None

    def score(self, name):
        if self.fail == name:
            raise RuntimeError("interrupted request")
        self.calls.append(name)
        favored = {"alpha": {"1", "26", "45"}, "beta": {"26", "27"}, "gamma": {"28"}}
        if name == "anchor":
            return dict.fromkeys(portfolio.validation_ids(), 0.5)
        if name == "anchor_tie":
            return {row: (0.5 if row == "1" else 0.2) for row in portfolio.validation_ids()}
        return {row: 0.9 if row in favored[name] else 0.1 for row in portfolio.validation_ids()}

    def usage(self):
        return {"calls": len(self.calls)}


class RoutingTests(unittest.TestCase):
    def fixture(self):
        predictions = {}
        scope = set(map(str, range(21, 31)))
        domains = {}
        for name, hits in {
            "anchor": range(1, 26), "anchor_tie": range(1, 26),
            "alpha": range(21, 28), "beta": [21, 22, 23, 24, 26, 27], "gamma": [21, 22, 26, 28],
        }.items():
            domains[name] = set(portfolio.validation_ids()) if name.startswith("anchor") else scope
            predictions[name] = {row: {"was_correct": int(row) in hits, "context_len": 100}
                                 for row in domains[name]}
        return predictions, {}, domains, "frozen evidence"

    def test_anchor_exact_context_then_votes_and_name(self):
        predictions = self.fixture()[0]
        predictions["anchor_tie"]["1"]["context_len"] = 99
        scorer = FixtureScorer()
        self.assertEqual(routing.select_anchor(predictions, scorer), ("anchor_tie", {}))
        self.assertEqual(scorer.calls, [])
        predictions["anchor_tie"]["1"]["context_len"] = 100
        name, votes = routing.select_anchor(predictions, scorer)
        self.assertEqual(name, "anchor")
        self.assertEqual(votes, {"anchor": 49.5, "anchor_tie": 0.5})
        with patch.object(scorer, "score", return_value=dict.fromkeys(portfolio.validation_ids(), 0.5)):
            self.assertEqual(routing.select_anchor(predictions, scorer)[0], "anchor")

    def test_rejection_next_tie_reorder_and_resume_without_solver(self):
        with TemporaryDirectory() as temporary:
            folder = Path(temporary)
            scorer = FixtureScorer()
            scorer.fail = "beta"
            with (patch.object(routing, "validation_evidence", return_value=self.fixture()),
                  patch.object(routing, "HarnessScorer", return_value=scorer)):
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    routing.select_routing(folder, None, SETTINGS, 4)
                intermediate = split.read_json(routing.selection_path(folder, 4))
                self.assertEqual(intermediate["trials"][0]["name"], "alpha")
                self.assertFalse(intermediate["trials"][0]["accepted"])
                self.assertEqual(intermediate["trials"][0]["unevaluated"], 2)
                scorer.fail = None
                result = routing.select_routing(folder, None, SETTINGS, 4)
                self.assertEqual(routing.select_routing(folder, None, SETTINGS, 4), result)
            self.assertEqual(result["accepted"], ["anchor", "beta", "gamma"])
            self.assertEqual([trial["observed_oracle_gain"] for trial in result["trials"]], [2, 2, 1])
            self.assertEqual(result["validation"]["correct"], 28)
            self.assertEqual(sum(result["validation"]["routing_counts"].values()), 50)
            self.assertEqual(sum(result["trials"][0]["routing_counts"].values()), 50)
            self.assertEqual(result["observed_oracle_correct"], 28)
            self.assertEqual(result["status"], "complete")

    def test_retries_rejected_candidate_after_acceptance_with_saved_scores(self):
        predictions, descriptions, domains, identity = self.fixture()
        names = ("anchor", "alpha", "beta")
        predictions = {name: predictions[name] for name in names}
        domains = {name: domains[name] for name in names}
        predictions["beta"]["26"]["was_correct"] = False
        predictions["beta"]["1"] = {"was_correct": True, "context_len": 100}
        domains["beta"].add("1")

        class RetryScorer(FixtureScorer):
            def score(self, name):
                if name == "beta":
                    self.calls.append(name)
                    return {row: 0.95 if row in {"1", "27"} else 0.1 for row in portfolio.validation_ids()}
                return super().score(name)

        with TemporaryDirectory() as temporary:
            folder = Path(temporary)
            path = routing.selection_path(folder, 4)
            old = {"status": "complete", "iteration": 4, "evidence_hash": identity,
                   "accepted": ["anchor", "beta"], "validation": {"correct": 26}}
            split.write_json(path, old)
            scorer = RetryScorer()
            with (patch.object(routing, "validation_evidence",
                               return_value=(predictions, descriptions, domains, identity)),
                  patch.object(routing, "HarnessScorer", return_value=scorer)):
                result = routing.select_routing(folder, None, SETTINGS, 4)
            self.assertEqual(split.read_json(path.parent / "single-pass" / path.name), old)
            self.assertEqual(result["accepted"], ["anchor", "beta", "alpha"])
            self.assertEqual([(trial["name"], trial["portfolio_size"], trial["accepted"])
                              for trial in result["trials"]],
                             [("alpha", 1, False), ("beta", 1, True), ("alpha", 2, True)])
            self.assertEqual(result["validation"]["correct"], 27)
            self.assertEqual(scorer.calls, ["anchor", "alpha", "beta"])

    def test_improvement_first_accepts_useful_ties_only_after_positive_gains(self):
        ids = portfolio.validation_ids()
        hits = {"anchor": set(ids[:20]), "alpha": {"21"}, "positive": {"22"}, "unused": {"23"}}
        domains = {"anchor": set(ids), "alpha": {"1", "21"}, "positive": {"2", "3", "22"},
                   "unused": {"23"}}
        predictions = {name: {row: {"was_correct": row in hits[name], "context_len": 100}
                              for row in domains[name]} for name in hits}
        favored = {"alpha": {"1", "21"}, "positive": {"22"}, "unused": set()}
        scores = {"anchor": dict.fromkeys(ids, 0.5),
                  **{name: {row: 0.9 if row in chosen else 0.1 for row in ids}
                     for name, chosen in favored.items()}}

        with TemporaryDirectory() as temporary, patch.object(FixtureScorer, "score", side_effect=scores.__getitem__):
            folder = Path(temporary)
            evidence = predictions, {}, domains, "frozen evidence"
            strict = routing.select_routing(folder, None, SETTINGS, 4, evidence=evidence, scorer=FixtureScorer())
            saved = routing.selection_path(folder, 4).read_bytes()
            flexible = routing.select_routing(folder, None, SETTINGS, 4, evidence=evidence, scorer=FixtureScorer(),
                                              prefer_improvement=True)
            self.assertEqual(routing.selection_path(folder, 4).read_bytes(), saved)
        self.assertEqual(strict["accepted"], ["anchor", "positive"])
        self.assertEqual(flexible["accepted"], ["anchor", "positive", "alpha"])
        self.assertEqual(flexible["validation"]["correct"], strict["validation"]["correct"])
        self.assertEqual(flexible["observed_oracle_correct"], strict["observed_oracle_correct"] + 1)

    def test_validation_reference_excludes_target(self):
        import numpy as np

        questions = {row: {"question": text, "instruction": "classify"}
                     for row, text in {"1": "target", "2": "neighbor", "3": "unobserved", "4": "another"}.items()}
        known = {"a": {"1": {"was_correct": False, "prediction": "hidden output"},
                       "2": {"was_correct": True, "prediction": "right answer"},
                       "4": {"was_correct": False, "prediction": "wrong answer"}}}
        vectors = {row: np.array([1, 0]) for row in questions}
        scorer = routing.HarnessScorer(None, None, SETTINGS, "val", known, {"a": "description"}, "val-4")
        with (patch.object(routing, "problem_items", return_value=questions),
              patch.object(routing, "embeddings", return_value=vectors)):
            state = scorer.states("a")["1"]
        self.assertEqual(set(state), {"task", "evidence_policy", "target", "harnesses"})
        self.assertEqual(state["target"], questions["1"])
        self.assertEqual(state["harnesses"], {"h0": {
            "description": "description", "model": SETTINGS["model"],
            "examples": [{**questions["2"], "correct": True, "final_output": "right answer"},
                         {**questions["4"], "correct": False, "final_output": "wrong answer"}],
        }})

    def test_request_uses_the_declared_neutral_alias(self):
        response = {"model": "snapshot", "answers": {"h0": {"type": "noul", "noul": 0.75}}}
        state = {"harnesses": {"h0": {"description": "sample"}}}
        with (patch.dict("os.environ", {"OPENROUTER_API_KEY": "mock"}),
              patch("adaptive_split_backend.urllib.request.urlopen",
                    return_value=contextlib.closing(io.StringIO(json.dumps(response)))) as call):
            scored = request_jev("model", "snapshot", state, routing.ROUTING_INSTRUCTIONS,
                                 question_key=routing.ROUTING_ALIAS)
        payload = json.loads(call.call_args.args[0].data)
        self.assertEqual(payload["questions"], {"h0": {"type": "noul", "instructions": routing.ROUTING_INSTRUCTIONS}})
        self.assertEqual(scored["score"], 0.75)

    def test_jev_cache_reuses_identical_input_and_tracks_origin(self):
        usage = {"calls": 1, "input_tokens": 1, "output_tokens": 2, "cost_usd": 0.01}
        settings = {"jev_model": "model", "jev_served_model": "snapshot"}
        with (TemporaryDirectory() as temporary,
              patch("adaptive_split_backend.request_jev", return_value={"score": 0.7, "usage": usage}) as request):
            folder = Path(temporary)
            states = {"1": {"question": "same"}, "2": {"question": "same"}}
            first = Backend.score_portfolio(folder, "selection", "val", states, "instruction", settings, "val-4")
            cached = Backend.score_portfolio(folder, "selection", "val", states, "instruction", settings, "val-5")
            updated = Backend.score_portfolio(folder, "selection", "val", states, "instruction", settings, "val-5",
                                              question_key=routing.ROUTING_ALIAS)
        self.assertEqual(request.call_count, 2)
        self.assertEqual(first, cached)
        self.assertEqual(first["1"], first["2"])
        self.assertEqual(cached["1"]["origin"], "val-4")
        self.assertEqual(updated["1"]["origin"], "val-5")

    def test_completed_test_exports_routed_result_from_saved_predictions(self):
        with TemporaryDirectory() as temporary, contextlib.redirect_stdout(io.StringIO()) as output:
            folder = Path(temporary)
            selected = {"anchor": "a", "accepted": ["a", "b"]}
            usage = {"calls": 2, "input_tokens": 20, "output_tokens": 4, "cost_usd": 0.01}
            final = {"status": "complete", "iteration": 4, "portfolio": selected,
                     "single": {"name": "a"}, "pair": None,
                     "single_test": {"correct": 2, "total": 2, "accuracy": 1.0, "memory_context_chars": 100},
                     "routed_test": {"correct": 1, "total": 2, "accuracy": 0.5, "memory_context_chars": 60,
                                     "assignments": {"1": "a", "2": "b"}},
                     "test_usage": {"test_selected": usage, "jev": usage}}
            split.write_json(folder / "finalized.json", final)
            for harness, row, correct, length in (("a", "1", True, 100), ("a", "2", True, 100),
                                                   ("b", "2", False, 20)):
                split.write_json(folder / "test_predictions" / harness / f"{row}.json",
                                 {"was_correct": correct, "context_len": length})
            self.assertEqual(routing.finalize_portfolio(folder, None, SETTINGS, 4), final)
            self.assertEqual(split.read_json(folder / "finalized.json"), final)
            path, = (folder / "results" / "LawBench" / "portfolio-routed").rglob("test.json")
            routed = split.read_json(path)
            self.assertEqual((routed["correct"], routed["total"], routed["rescued"], routed["lost"]), (1, 2, 0, 1))
            self.assertEqual(routed["routed_groups"]["b"]["total"], 1)
            self.assertEqual(routed["llm_total_tokens"], 24)
            self.assertEqual({entry["system"] for entry in split.read_json(folder / "frontier.json")["_pareto"]},
                             {"a", "portfolio-routed"})
            self.assertIn("Portfolio routed test: 1/2", output.getvalue())

    def test_test_freezes_before_reading_held_out_and_resumes(self):
        class TestBackend:
            interrupted = False

            def evaluate(self, folder, name, dataset_split, rows, settings, phase):
                self.assert_frozen(folder, dataset_split)
                if not self.interrupted:
                    self.interrupted = True
                    raise KeyboardInterrupt
                return {row: {"was_correct": True, "context_len": 100} for row in rows}

            @staticmethod
            def assert_frozen(folder, dataset_split):
                assert dataset_split == "test"
                assert split.read_json(folder / "finalized.json")["status"] == "in_progress"

            @staticmethod
            def usage(*args, **kwargs):
                return {}

        predictions, descriptions, domains, identity = self.fixture()
        with TemporaryDirectory() as temporary:
            folder = Path(temporary)
            backend = TestBackend()
            selected = {"status": "complete", "evidence_hash": identity, "accepted": ["anchor", "beta"]}
            split.write_json(routing.selection_path(folder, 4), selected)

            def test_hash(paths):
                backend.assert_frozen(folder, "test")
                return {"test.jsonl": "mock hash"}

            with (patch.object(routing, "validation_evidence",
                               return_value=(predictions, descriptions, domains, identity)),
                  patch.object(routing, "files_hash", side_effect=test_hash),
                  patch.object(routing, "problem_texts", return_value={"1": "synthetic test question",
                                                                      "26": "another test question"}),
                  patch.object(routing, "HarnessScorer", return_value=FixtureScorer()),
                  patch("adaptive_split_logs.write_test_logs")):
                with self.assertRaises(KeyboardInterrupt):
                    routing.finalize_portfolio(folder, backend, SETTINGS, 4)
                final = routing.finalize_portfolio(folder, backend, SETTINGS, 4)
                self.assertEqual(final["status"], "complete")
                self.assertEqual(final["routed_test"]["correct"], 2)
                self.assertEqual(final["routed_test"]["assignments"], {"1": "anchor", "26": "beta"})
                self.assertEqual(final["routed_test"]["routing_counts"], {"anchor": 1, "beta": 1})
                with self.assertRaisesRegex(ValueError, "frozen at a different iteration"):
                    routing.finalize_portfolio(folder, backend, SETTINGS, 5)

    def test_supplement_reuses_predictions_and_keeps_source_frozen(self):
        class FakeBackend:
            def __init__(self):
                self.evaluated = []

            def evaluate(self, folder, name, partition, ids, settings, phase):
                self.evaluated.append(name)
                job = folder / "evaluations" / name
                saved = split.read_predictions(job, partition)
                if name == "partial":
                    assert saved["1"]["prediction"] == "original answer"
                    assert (job / "trained.json").exists()
                else:
                    assert not saved
                    assert (job / "identity.json").exists()
                for row in set(ids) - saved.keys():
                    saved[row] = {"was_correct": True, "prediction": "new answer", "context_len": 10}
                    split.write_json(job / partition / f"{row}.json", saved[row])
                return saved

        def choose(*args, evidence):
            predictions, descriptions, domains, _ = evidence
            assert set(predictions) == {"base", "partial", "skipped"}
            assert all(len(rows) == 2 for rows in predictions.values())
            assert domains["partial"] == {"1"}
            assert "intended domain" in descriptions["skipped"]
            return {"validation": {"correct": 2, "correct_rows": ["1", "2"],
                                    "assignments": {"1": "base", "2": "partial"}},
                    "observed_oracle_correct": 2, "accepted": ["base", "partial"], "jev_usage": {}}

        with TemporaryDirectory() as temporary, contextlib.redirect_stdout(io.StringIO()):
            root = Path(temporary)
            source, output = root / "source", root / "supplemental"
            for name in (*split.BASELINE_FILES, "base.py", "partial.py", "skipped.py"):
                split.atomic_text(source / "agents" / name, "# original code")
            for iteration, name, status, group in ((0, "base", None, None), (1, "partial", None, "group_one"),
                                                    (2, "skipped", "out_of_range", "group_two")):
                candidate = {"name": name, "description": name, "group": group}
                if status is None:
                    candidate["correct"] = int(name == "base")
                if name == "partial":
                    candidate["evaluated_rows"] = ["1"]
                entry = {"iteration": iteration, "candidates": [candidate], "best_single": {"correct": 1},
                         "proposal": {"candidates": [candidate]}}
                if group:
                    entry["group_attempt"] = {"id": group, "condition": "intended domain",
                                              "rows": ["1"], "status": status or "opened"}
                split.write_json(split.snapshot_path(source, iteration), entry)
            for name, rows in (("base", {"1": True, "2": False}), ("partial", {"1": False})):
                job = source / "evaluations" / name
                for row, ok in rows.items():
                    split.write_json(job / "val" / f"{row}.json",
                                     {"was_correct": ok, "prediction": "original answer", "context_len": 10})
            partial = source / "evaluations" / "partial"
            split.write_json(partial / "trained.json", {"state": "preserved"})
            split.write_json(partial / "identity.json", {"sources": split.files_hash([source / "agents/partial.py"]),
                                                          "settings": SETTINGS})
            selected = routing.selection_path(source, 2)
            split.write_json(selected, {"status": "complete", "evidence_hash": "original", "accepted": ["base"],
                                        "validation": {"correct": 1, "correct_rows": ["1"],
                                                       "assignments": {"1": "base", "2": "base"}}})
            frozen = selected.read_bytes()
            backend = FakeBackend()
            with (patch.object(portfolio, "validation_ids", return_value=["1", "2"]),
                  patch.object(routing, "validation_ids", return_value=["1", "2"]),
                  patch.object(supplement, "validation_ids", return_value=["1", "2"]),
                  patch.object(supplement, "Backend", return_value=backend),
                  patch.object(supplement, "select_routing", side_effect=choose)):
                snapshot, jobs = supplement.missing_predictions(source, 2)
                supplement.run_supplement(source, output, 2, SETTINGS, snapshot, jobs)
            self.assertEqual(backend.evaluated, ["partial", "skipped"])
            summary = split.read_json(output / "summary.json")
            self.assertEqual(summary["before"]["observed_oracle"], 1)
            self.assertEqual(summary["after"]["additionally_covered_rows"], ["2"])
            self.assertEqual(summary["after"]["routed_correct"], 2)
            self.assertEqual(selected.read_bytes(), frozen)
            self.assertFalse((partial / "val/2.json").exists())
