"""Solver worker for the sequential search. Gold scoring and network access stay on the host."""

from __future__ import annotations

import json
import sys
from concurrent.futures import Future
from itertools import count
from pathlib import Path
from threading import Lock, Thread


class ProviderRequestFailed(RuntimeError):
    def __init__(self, request_id, error):
        super().__init__(f"Solver provider failed: {error}")
        self.request_id = request_id


def run(request, llm):
    from .inner_loop import evaluate_memory, load_memory_system, run_inner_loop

    memory = load_memory_system("agents/harness.py", llm, defined_here=True)
    if request["phase"] == "train":
        run_inner_loop(
            memory, request["examples"], lambda *_args, **_kw: True,
            mode="offline", num_epochs=1, batch_size=request["batch_size"], skip_train_eval=True,
        )
        return memory.get_state()

    memory.set_state(request["state"])
    rebuild = getattr(memory, "_rebuild_index", None)
    if callable(rebuild):
        rebuild()
    examples = [{"input": text, "target": ""} for text in request["inputs"]]
    result = evaluate_memory(memory, examples, lambda *_: False, max_workers=request["max_workers"])
    return [{key: row[key] for key in ("prediction", "context_len")}
            for row in result["predictions"]]


def main(request_path=Path("/workspace/request.json")):
    # Save the protocol stream before redirecting incidental library/candidate output.
    protocol = sys.stdout
    sys.stdout = sys.stderr
    pending = {}
    lock = Lock()
    ids = count()

    def send(message):
        print(json.dumps(message, ensure_ascii=True), file=protocol, flush=True)

    def call(prompt):
        response = Future()
        with lock:
            request_id = next(ids)
            pending[request_id] = response
            send({"kind": "llm", "id": request_id, "prompt": prompt})
        reply = response.result()
        if "error" in reply:
            raise ProviderRequestFailed(request_id, reply["error"])
        return reply["answer"]

    def receive():
        for line in sys.stdin:
            reply = json.loads(line)
            if reply.get("stop"):
                break
            with lock:
                pending.pop(reply["id"]).set_result(reply)
        with lock:
            for response in pending.values():
                response.set_exception(RuntimeError("Solver provider connection closed."))

    request = json.loads(request_path.read_text(encoding="utf-8"))
    receiver = Thread(target=receive, daemon=True)
    receiver.start()
    try:
        send({"kind": "result", "value": run(request, call)})
    except ProviderRequestFailed as exc:
        send({"kind": "failure", "error": type(exc).__name__, "request_id": exc.request_id})
        raise
    except Exception as exc:
        send({"kind": "failure", "error": type(exc).__name__})
        raise
    finally:
        receiver.join(timeout=15)


if __name__ == "__main__":
    main()
