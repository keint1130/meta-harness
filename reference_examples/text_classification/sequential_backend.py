"""Isolated proposer and solver for the three-dataset sequential search."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Empty, Queue
from threading import Thread
from uuid import uuid4

import claude_wrapper
from adaptive_split import PROJECT, atomic_text, write_json
from adaptive_split_backend import Backend, CONTAINER_PROJECT, PROPOSER_MODEL

PROPOSER_TOOLS = ["Read", "Glob", "Grep"]
PROPOSER_REQUEST = (
    "Read instructions.md and latest.md in the workspace. Propose one harness. "
    "Submit the eight fields using the structured output format. "
    "Put the complete Python module in the code field without Markdown fences."
)
PROPOSAL_FIELDS = (
    "parent_id", "parent_choice_reason", "observations", "hypothesis", "modification",
    "expected_effect", "potential_side_effects",
)
PROPOSAL_SCHEMA = {
    "type": "object",
    "properties": {field: {"type": "string"} for field in (*PROPOSAL_FIELDS, "code")},
    "required": [*PROPOSAL_FIELDS, "code"],
    "additionalProperties": False,
}
WORKER_FILES = ("__init__.py", "inner_loop.py", "memory_system.py", "sequential_worker.py")
MAX_MESSAGE = 32 * 1024 * 1024
RETRYABLE_GATEWAY_STATUSES = {500, 502, 503, 504, 529}


def provider_status(exc):
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(getattr(exc, "response", None), "status_code", None)
    return status if type(status) is int and 100 <= status <= 599 else None


class SolverProviderError(RuntimeError):
    def __init__(self, exc, request_id, prompt_chars):
        status = provider_status(exc)
        name = type(exc).__name__
        # Inspect the exception for common diagnoses, but never print the
        # provider response or request body, which can contain input data.
        message = str(exc).casefold()
        if any(term in message for term in ("context_length_exceeded", "context window", "maximum context")):
            reason = "context limit"
        elif status == 402:
            reason = "billing or credit limit"
        elif status in (401, 403):
            reason = "authentication or access"
        elif status == 429:
            reason = "rate limit"
        elif status in RETRYABLE_GATEWAY_STATUSES:
            reason = "provider server error"
        else:
            reason = None
        self.details = {"provider_error": name, "http_status": status, "reason": reason,
                        "request_id": request_id, "prompt_chars": prompt_chars}
        fields = [name, f"request {request_id}", f"prompt {prompt_chars:,} characters"]
        if status:
            fields.append(f"HTTP {status}")
        if reason:
            fields.append(reason)
        super().__init__("Solver provider failed: " + ", ".join(fields) + ".")


def call_solver(llm, prompt):
    # The shared client already retries rate limits and timeouts.
    for delay in (2, 4, None):
        try:
            return llm(prompt)
        except Exception as exc:
            status = provider_status(exc)
            connection_error = type(exc).__name__ in {"APIConnectionError", "ConnectError", "RemoteProtocolError"}
            if delay is None or not (status in RETRYABLE_GATEWAY_STATUSES or connection_error):
                raise
            detail = f"HTTP {status}" if status else type(exc).__name__
            print(f"[solver] {detail}; retrying the request in {delay}s", flush=True)
            time.sleep(delay)


def stage_solver(stage, source, request):
    stage.chmod(0o755)
    code = stage / "text_classification"
    agents = code / "agents"
    agents.mkdir(parents=True)
    for filename in WORKER_FILES:
        shutil.copyfile(PROJECT / filename, code / filename)
    # Candidate code gets the callable interface. The actual provider client
    # and its dependencies are used only by the host.
    atomic_text(code / "llm.py", "from typing import Protocol\n\n"
                "class LLMCallable(Protocol):\n"
                "    def __call__(self, prompt: str) -> str: ...\n")
    shutil.copyfile(PROJECT / "agents" / "fewshot_memory.py", agents / "fewshot_memory.py")
    shutil.copyfile(source, agents / "harness.py")
    write_json(stage / "request.json", request)


def receive_lines(pipe, queue):
    try:
        while line := pipe.readline(MAX_MESSAGE + 1):
            if len(line) > MAX_MESSAGE:
                queue.put(ValueError("Solver response exceeds the allowed size."))
                return
            queue.put(line)
    finally:
        queue.put(None)


def exchange_solver(process, llm, deadline, max_workers=1):
    messages = Queue()
    Thread(target=receive_lines, args=(process.stdout, messages), daemon=True).start()
    pool = ThreadPoolExecutor(max_workers=max_workers)
    inflight = {}
    provider_failures = {}
    try:
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Solver worker timed out.")
            try:
                line = messages.get(timeout=remaining)
            except Empty as exc:
                raise TimeoutError("Solver worker timed out.") from exc
            if line is None:
                raise RuntimeError("Solver worker exited without a result.")
            if isinstance(line, Exception):
                raise line
            if isinstance(line, tuple):
                request_id, call = line
                prompt_chars = inflight.pop(request_id)
                try:
                    response = {"answer": call.result()}
                except Exception as exc:
                    provider_failures[request_id] = SolverProviderError(exc, request_id, prompt_chars)
                    response = {"error": type(exc).__name__}
                process.stdin.write(json.dumps({"id": request_id, **response}) + "\n")
                process.stdin.flush()
                continue
            message = json.loads(line)
            if message["kind"] == "failure" or (message["kind"] == "result" and not inflight):
                try:
                    process.stdin.write('{"stop":true}\n')
                    process.stdin.flush()
                except BrokenPipeError:
                    pass
                if message["kind"] == "failure":
                    failed_request = message.get("request_id")
                    if type(failed_request) is int and failed_request in provider_failures:
                        raise provider_failures[failed_request]
                    raise RuntimeError(f"Solver worker failed: {message.get('error', 'unknown error')}.")
                return message["value"]
            request_id = message.get("id")
            if (message["kind"] != "llm" or not isinstance(message.get("prompt"), str)
                    or type(request_id) is not int or request_id in inflight or len(inflight) >= max_workers):
                raise ValueError("Unexpected solver message.")
            inflight[request_id] = len(message["prompt"])
            call = pool.submit(call_solver, llm, message["prompt"])
            call.add_done_callback(lambda future, key=request_id: messages.put((key, future)))
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def read_proposer_result(result):
    final = None
    for line in result.stdout.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict) and event.get("type") == "result":
            final = event
    if result.returncode or final is None or final.get("is_error"):
        subtype = final.get("subtype") if final else None
        detail = f", {subtype}" if isinstance(subtype, str) and subtype.isidentifier() else ""
        raise RuntimeError(f"Claude proposer failed (exit {result.returncode}{detail}).")
    proposal = final.get("structured_output")
    if proposal is None:
        response = final.get("result")
        try:
            proposal = json.loads(response) if isinstance(response, str) else None
        except json.JSONDecodeError:
            proposals = [value for _, value in claude_wrapper._extract_json_blocks(response)]
            if len(proposals) == 1:
                proposal = proposals[0]
    if not isinstance(proposal, dict) or set(proposal) != set(PROPOSAL_SCHEMA["required"]):
        raise ValueError(
            "Claude did not return a single proposal matching the JSON schema. "
            "Resume with the same --run-name to retry the pending proposal."
        )
    return proposal, {"tokens": final.get("usage"), "cost_usd": final.get("total_cost_usd")}


class SequentialBackend(Backend):
    def __init__(self, settings, propose_timeout):
        super().__init__(PROPOSER_TOOLS, propose_timeout)
        self.settings = settings

    def propose_once(self, populate):
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise RuntimeError("Set ANTHROPIC_API_KEY before running the proposer.")
        with tempfile.TemporaryDirectory(prefix="sequential-proposer-") as temporary:
            stage = Path(temporary)
            stage.chmod(0o755)
            workspace = stage / "text_classification"
            workspace.mkdir()
            populate(workspace)
            (workspace / ".empty_plugins").mkdir()
            command = claude_wrapper.build_command(
                PROPOSER_REQUEST, model=PROPOSER_MODEL, allowed_tools=self.tools, effort="max",
            )
            command[command.index("--plugin-dir") + 1] = ".empty_plugins"
            command.extend(["--no-session-persistence", "--json-schema", json.dumps(PROPOSAL_SCHEMA)])
            result = self.run_container(
                stage, command, ("ANTHROPIC_API_KEY",), self.propose_timeout, read_only=True,
            )
        return read_proposer_result(result)

    def solve(self, source, request):
        import litellm
        from llm import LLM

        litellm.suppress_debug_info = True
        image = self.ensure_image()
        llm = LLM(model=self.settings["model"], api_base=self.settings["api_base"],
                  temperature=self.settings["temperature"])
        name = f"sequential-solver-{uuid4().hex}"
        with tempfile.TemporaryDirectory(prefix="sequential-solver-") as temporary:
            stage = Path(temporary)
            stage_solver(stage, source, request)
            command = [
                "docker", "run", "--rm", "-i", "--name", name, "--network", "none",
                "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--read-only",
                "--tmpfs", "/tmp:rw,nosuid,nodev",
                "--mount", f"type=bind,src={stage},dst=/workspace,readonly",
                "--workdir", CONTAINER_PROJECT,
                "--env", "PYTHONPATH=/workspace",
                "--env", "PYTHONDONTWRITEBYTECODE=1",
                image, "/home/node/harness-venv/bin/python", "-m",
                "text_classification.sequential_worker",
            ]
            with tempfile.TemporaryFile() as errors:
                process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                           stderr=errors, encoding="utf-8", errors="replace")
                try:
                    value = exchange_solver(process, llm, time.monotonic() + 7200,
                                            max_workers=request.get("max_workers", 1))
                    process.stdin.close()
                    if process.wait(timeout=30):
                        raise RuntimeError("Solver worker failed after reporting a result.")
                except Exception as exc:
                    errors.seek(0)
                    detail = errors.read(65536).decode("utf-8", errors="replace").strip()
                    if detail:
                        exc.add_note(detail[-2000:])
                    raise
                finally:
                    if process.poll() is None:
                        subprocess.run(["docker", "rm", "-f", name], capture_output=True,
                                       check=False, timeout=30)
                        process.kill()
                        process.wait(timeout=10)
                    process.stdin.close()
                    process.stdout.close()
        return value, {**llm.get_usage(), "cost_usd": llm.total_cost}


