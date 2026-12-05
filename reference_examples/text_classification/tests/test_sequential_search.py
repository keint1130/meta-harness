"""Regression checks for sequential search boundaries, resumption, and summaries."""

import json
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

import sequential_search as search
from plot_pareto import load_points
from sequential_backend import SolverProviderError, call_solver, exchange_solver, read_proposer_result, stage_solver
from sequential_views import DATASETS, summarize


class ProviderHTTPError(RuntimeError):
    def __init__(self, status_code):
        super().__init__("Provider diagnostic containing private input")
        self.status_code = status_code


class ScriptedBackend:
    def __init__(self, datasets):
        self.datasets = datasets
        self.proposals = 0
        self.calls = []
        self.fail_once = True

    def propose_once(self, populate):
        self.proposals += 1
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            populate(workspace)
            assert "evaluation-only-label" not in (workspace / "questions/LawBench/Law-Q001.json").read_text(
                encoding="utf-8")
            assert "training-label" in (workspace / "training/LawBench.jsonl").read_text(encoding="utf-8")
            assert not (workspace / "final_eval").exists()
        proposal = {field: "Shared retrieval change" for field in search.PROPOSAL_FIELDS}
        proposal.update(parent_id="no_memory", code="class Example:\n    pass\n")
        return proposal, {}

    def solve(self, source, request):
        self.calls.append((source.parent.name, request))
        if request["phase"] == "train":
            return "{}", {}
        assert set(request) == {"phase", "inputs", "state", "max_workers"}
        if self.fail_once and source.parent.name == "H001" and request["inputs"] == ["S2D eval"]:
            self.fail_once = False
            raise SolverProviderError(ProviderHTTPError(402), request_id=7, prompt_chars=1234)
        answers = {"Law eval": "evaluation-only-label", "S2D eval": "symptom-label", "USPTO eval": "CO"}
        predicted = [
            {"prediction": answers.get(text, "unmatched") if source.parent.name == "H001" else "unmatched",
             "context_len": 0 if text == "Law eval" else 90}
            for text in request["inputs"]
        ]
        return predicted, {}


def examples():
    eval_examples = {
        "LawBench": {"input": "Law eval", "target": "evaluation-only-label",
                     "raw_question": "An example search question that must stay out of candidate code."},
        "Symptom2Disease": {"input": "S2D eval", "target": "symptom-label"},
        "USPTO": {"input": "USPTO eval", "target": "CO"},
    }
    return {
        dataset: {
            "train": [{"input": f"{dataset} train", "target": "training-label"}],
            "val": [eval_examples[dataset]],
        }
        for dataset in DATASETS
    }


class SequentialSearchTests(unittest.TestCase):
    def test_structured_proposal_is_used_instead_of_claude_result_text(self):
        proposal = {field: "value" for field in (*search.PROPOSAL_FIELDS, "code")}
        proposal["code"] = 'def answer():\n    return {"final_answer": "a \\"quoted\\" label"}\n'
        event = {"type": "result", "structured_output": proposal, "result": "Candidate ready.",
                 "usage": {"input_tokens": 42}}
        result = SimpleNamespace(returncode=0, stdout=json.dumps(event))
        self.assertEqual(read_proposer_result(result), (proposal, {"tokens": {"input_tokens": 42}, "cost_usd": None}))

    def test_proposer_accepts_legacy_fenced_json_and_reports_bad_output(self):
        proposal = {field: "value" for field in (*search.PROPOSAL_FIELDS, "code")}
        result = SimpleNamespace(returncode=0, stdout=json.dumps({
            "type": "result", "result": "Candidate ready.\n```json\n" + json.dumps(proposal) + "\n```",
        }))
        self.assertEqual(read_proposer_result(result)[0], proposal)
        result.stdout = json.dumps({"type": "result", "result": "unfinished { proposal"})
        with self.assertRaisesRegex(ValueError, "same --run-name"):
            read_proposer_result(result)

    def test_progress_reports_start_heartbeat_and_completion(self):
        heartbeat = Event()
        lines = []

        def capture(message, *, flush):
            self.assertTrue(flush)
            lines.append(message)
            if ": running (" in message:
                heartbeat.set()

        with patch("builtins.print", side_effect=capture):
            with search.progress("Proposer", interval=0.01):
                self.assertTrue(heartbeat.wait(timeout=2))
        self.assertIn("Proposer: started", lines)
        self.assertTrue(any(line.startswith("Proposer: completed in") for line in lines))

    def test_baseline_checkpoint_can_upgrade_only_known_protocol_changes(self):
        datasets = examples()
        settings = {"model": "fixture"}
        with tempfile.TemporaryDirectory() as temporary, patch("builtins.print"):
            folder = Path(temporary)
            search.initialize_manifest(folder, settings, datasets, 1)
            path = folder / "manifest.json"
            manifest = search.read_json(path)
            old = {**manifest, "schema_version": 1,
                   "source_hash": {**manifest["source_hash"], **search.PRE_PROVIDER_DIAGNOSTICS_HASHES,
                                   **search.PRE_STRUCTURED_OUTPUT_HASHES}}
            search.write_json(path, old)
            search.initialize_manifest(folder, settings, datasets, 1)
            self.assertEqual(search.read_json(path)["schema_version"], search.MANIFEST_VERSION)
            self.assertEqual(search.read_json(path)["source_hash"], manifest["source_hash"])
            search.write_json(folder / "candidates" / "H001" / "proposal.json", {})
            search.write_json(path, old)
            with self.assertRaisesRegex(ValueError, "Run inputs changed"):
                search.initialize_manifest(folder, settings, datasets, 1)
            old["schema_version"] = 2
            old["source_hash"] = {**manifest["source_hash"], **search.PRE_PROVIDER_DIAGNOSTICS_HASHES}
            search.write_json(path, old)
            search.initialize_manifest(folder, settings, datasets, 1)
            self.assertTrue((folder / "candidates" / "H001" / "proposal.json").exists())

    def test_resumes_without_duplicate_proposal_or_prediction_and_keeps_gold_on_host(self):
        datasets = examples()
        backend = ScriptedBackend(datasets)
        settings = {"batch_size": 1, "model": "fixture", "prediction_workers": 2}
        with tempfile.TemporaryDirectory() as temporary, patch.object(search, "write_pareto_plots"):
            folder = Path(temporary)
            with self.assertRaisesRegex(SolverProviderError, "HTTP 402"):
                search.run_search(folder, backend, settings, datasets, 1)
            events = (folder / "events.jsonl").read_text(encoding="utf-8")
            failure = next(event for event in map(json.loads, events.splitlines())
                           if event["event"] == "solver_provider_failed")
            self.assertEqual((failure["dataset"], failure["http_status"], failure["prompt_chars"]),
                             ("Symptom2Disease", 402, 1234))
            self.assertNotIn("private input", events)
            self.assertNotIn("H001", (folder / "candidate_results.md").read_text(encoding="utf-8"))
            search.run_search(folder, backend, settings, datasets, 1)
            self.assertEqual(backend.proposals, 1)
            first_candidate = [request for name, request in backend.calls if name == "H001"]
            self.assertEqual(sum(request.get("inputs") == ["Law eval"] for request in first_candidate), 1)
            history = summarize(search.completed(folder, datasets))
            self.assertEqual(history[-1]["context"], 60)
            self.assertEqual(len(history[-1]["rows"]), 3)
            self.assertIn("| Average | H001 |", (folder / "best.md").read_text(encoding="utf-8"))
            for item in DATASETS:
                self.assertIn(f"| {item} | H001 |", (folder / "best.md").read_text(encoding="utf-8"))
            points = load_points(folder / "evolution_summary.jsonl", include_zero_context=True)
            self.assertEqual(next(point["context_len"] for point in points if point["system"] == "H001"), 60)
            self.assertEqual(json.loads((folder / "frontier_val.json").read_text())["_pareto"][0]["ctx_len"], 60)

            test = {dataset: {"test": [{"input": f"{dataset} test", "target": "test-only-label"}]}
                    for dataset in DATASETS}
            with patch.object(search, "load_datasets", return_value=test):
                search.finalize(folder, backend, settings, datasets)
                search.finalize(folder, backend, settings, datasets)
            self.assertEqual(sum(request.get("inputs") == ["LawBench test"] for _, request in backend.calls), 1)
            self.assertEqual(search.read_json(folder / "final_eval/selection.json")["candidate"], "H001")
            with self.assertRaisesRegex(ValueError, "frozen"):
                search.run_search(folder, backend, settings, datasets, 1)

    def test_rejects_known_search_text_and_ids_in_generated_code(self):
        proposal = {field: "change" for field in search.PROPOSAL_FIELDS}
        proposal["parent_id"] = "seed"
        history = [{"id": "seed", "source": search.PROJECT / "agents" / "no_memory.py"}]
        for literal in ("Law-Q001", examples()["LawBench"]["val"][0]["raw_question"]):
            with self.subTest(literal=literal):
                proposal["code"] = f"forbidden = {literal!r}"
                with self.assertRaisesRegex(ValueError, "search problem"):
                    search.validate_proposal(proposal, history, examples())

    def test_dataset_names_are_rejected_in_source_but_allowed_in_proposal_notes(self):
        proposal = {field: "Observed a regression on LawBench" for field in search.PROPOSAL_FIELDS}
        proposal["parent_id"] = "seed"
        history = [{"id": "seed", "source": search.PROJECT / "agents" / "no_memory.py"}]
        for source in ('# LawBench\npass', 'prompt = "Symptom2Disease task"', 'class RetrieveUSPTO: pass'):
            with self.subTest(source=source):
                with self.assertRaisesRegex(ValueError, "dataset names"):
                    search.validate_proposal({**proposal, "code": source}, history, examples())
        search.validate_proposal({**proposal, "code": "class GeneralHarness: pass"}, history, examples())

    def test_custom_predict_uses_shared_final_answer_extractor(self):
        proposal = {field: "change" for field in search.PROPOSAL_FIELDS}
        proposal["parent_id"] = "seed"
        history = [{"id": "seed", "source": search.PROJECT / "agents" / "no_memory.py"}]
        header = "from ..memory_system import extract_json_field as extract\nclass Harness:\n"
        proposal["code"] = header + '    def predict(self, response):\n        return extract(response, "reasoning"), {}\n'
        with self.assertRaisesRegex(ValueError, "final_answer"):
            search.validate_proposal(proposal, history, examples())
        proposal["code"] = proposal["code"].replace('"reasoning"', '"final_answer"')
        search.validate_proposal(proposal, history, examples())

    def test_solver_protocol_only_forwards_text_to_the_fixed_llm(self):
        script = """
import json
import sys
for i in range(2):
    print(json.dumps({"kind": "llm", "id": i, "prompt": str(i)}), flush=True)
replies = [json.loads(sys.stdin.readline()) for _ in range(2)]
print(json.dumps({"kind": "result", "value": sorted(replies, key=lambda reply: reply["id"])}), flush=True)
"""
        with subprocess.Popen([sys.executable, "-c", script], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              encoding="utf-8") as process:
            try:
                results = exchange_solver(process, lambda prompt: f"response to {prompt}",
                                          time.monotonic() + 10, max_workers=2)
            finally:
                if process.poll() is None:
                    process.kill()
            self.assertEqual(results, [{"id": index, "answer": f"response to {index}"} for index in range(2)])

    def test_solver_retries_transient_provider_errors_only(self):
        attempted = []

        def temporarily_unavailable(prompt):
            attempted.append(prompt)
            if len(attempted) < 3:
                raise ProviderHTTPError(503)
            return "answer"

        with patch("sequential_backend.time.sleep") as sleep, patch("builtins.print"):
            self.assertEqual(call_solver(temporarily_unavailable, "query"), "answer")
            self.assertEqual([call.args for call in sleep.call_args_list], [(2,), (4,)])
        with patch("sequential_backend.time.sleep") as sleep:
            def rejected(_prompt):
                raise ProviderHTTPError(402)

            with self.assertRaises(ProviderHTTPError):
                call_solver(rejected, "query")
            sleep.assert_not_called()

    def test_staged_worker_trains_and_predicts_with_no_provider_client(self):
        script = ("from pathlib import Path; "
                  "from text_classification.sequential_worker import main; "
                  "main(Path('request.json'))")
        source = search.PROJECT / "agents" / "fewshot_all.py"
        prompts = []

        def solver(prompt):
            prompts.append(prompt)
            return '{"final_answer":"mock answer"}'

        def execute(request, provider=solver):
            with tempfile.TemporaryDirectory() as temporary:
                stage = Path(temporary)
                stage_solver(stage, source, request)
                with subprocess.Popen(
                    [sys.executable, "-c", script], cwd=stage, stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE, encoding="utf-8",
                ) as process:
                    try:
                        value = exchange_solver(process, provider, time.monotonic() + 20, max_workers=2)
                        process.stdin.close()
                        self.assertEqual(process.wait(timeout=20), 0)
                    finally:
                        if process.poll() is None:
                            process.kill()
                return value

        state = execute({"phase": "train", "batch_size": 1,
                         "examples": [{"input": "Training question", "target": "training label"}]})
        self.assertIn("training label", state)
        output = execute({"phase": "predict", "max_workers": 2, "state": state,
                          "inputs": ["First evaluation question", "Second evaluation question"]})
        self.assertEqual([row["prediction"] for row in output], ["mock answer", "mock answer"])
        self.assertEqual(len(prompts), 2)
        self.assertTrue(all("training label" in prompt for prompt in prompts))
        def rejected(_prompt):
            raise ProviderHTTPError(402)

        with self.assertRaisesRegex(SolverProviderError, "HTTP 402") as failure:
            execute({"phase": "predict", "max_workers": 2, "state": state,
                     "inputs": ["Evaluation question"]}, provider=rejected)
        self.assertNotIn("private input", str(failure.exception))


if __name__ == "__main__":
    unittest.main()
