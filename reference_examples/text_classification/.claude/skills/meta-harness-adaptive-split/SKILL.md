---
name: meta-harness-adaptive-split
description: Run one iteration of memory system evolution with optional question-text routing. Called by meta_harness.py in adaptive split mode.
---

# Meta-Harness (Memory System Evolution)

Run ONE iteration of memory system evolution. Do all work in the main session — do NOT delegate to subagents. Constraints get lost when you delegate, leading to parameter-only changes and skipped prototyping.

**You do NOT run benchmarks.** You analyze results + prediction traces, prototype changes, and implement new systems. The outer loop (`meta_harness.py`) handles benchmarking separately.

## CRITICAL CONSTRAINTS

- You MUST implement 3 new memory systems in every iteration that evaluates candidates. Keep previous modules intact.
- Do NOT write "the frontier is optimal" or "stop iterating", or declare the run finished. Request a temporary pause through `pending_eval.json` using the rules below.
- ALWAYS complete all steps including prototyping when submitting candidates.
- Design exactly 3 candidates per iteration: mix of exploitation and exploration.

### Anti-parameter-tuning rules

The most common failure mode is creating systems that are just parameter variants of existing ones. Check `evolution_summary.jsonl` for what's been tried — parameter sweeps (pool sizes, retrieval counts, context budgets, similarity metrics) almost always regress or tie.

**Good candidates change a fundamental mechanism:**

- A new retrieval algorithm (e.g. contrastive pairs, diversity-aware selection, graph-based traversal)
- A new prompt architecture (e.g. organize by confusion clusters instead of listing examples sequentially)
- A new learning strategy (e.g. LLM-generated lesson summaries instead of raw example storage)
- A new memory structure (e.g. separate fast/slow pools, hierarchical organization, compressed representations)

**Bad candidates just tune numbers.** If the logic in `predict()` and `learn_from_batch()` is identical to the base except for constants, it's a parameter variant. Rewrite with a genuinely novel mechanism.

**Combining systems is valid.** Take the retrieval strategy from system A and the memory format from system B, or draw on published approaches (DSPy, OPRO, Reflexion, CEIL, etc.).

Exploitation axes: A=Prompt template, B=Memory content, C=Selection algorithm, D=Memory sizing, E=Learning trigger, F=LLM usage in learning. If last 3 iterations explored the same axis, pick different ones.

### Anti-overfitting rules

- **No dataset-specific hints.** Do not hardcode knowledge about specific datasets. Memory systems must be general-purpose.
- **Never mention dataset names** in system code, prompts, or comments.
- **General patterns are OK.** Rules like "prioritize recent errors" or "balance label coverage" are fine — they apply broadly.

## Adaptive directions and pauses

- **Global.** Propose a harness for the full validation set.
- **Complement.** Pair a new harness with a `routing_condition` that describes an observable pattern in the question. Jev sees only the condition and the question text. Avoid question quotations, row IDs, answer labels, previous predictions, and gold correctness in the condition. Aim for a condition that could cover 10–30 of the 50 validation questions. The outer loop measures coverage.
- Before a split, propose three global candidates, or open a complement focus when the validation traces show a recurring failure pattern that a different mechanism could address. Put the failure pattern in `focus` when opening it.
- With both directions active, give each at least one proposal. Allocate the third slot using recent gains and evaluation cost. With one direction active, give it all three proposals. Within a focus, each new complement candidate may reuse or revise the routing condition.
- When `required_new_focus` is `open` or `rotate`, propose one global candidate and two complement candidates under a new `focus`. Choose a failure pattern and routing conditions distinct from the entries in `tried_foci` and `tried_rules`. The two complement proposals still need different mechanisms. A required opening or rotation takes precedence over pauses.
- Use `pause` to give an evidence-based reason for each active direction you want to pause. Reallocate all three proposals to the remaining direction when only one remains active. If no direction remains active, complete Steps 0 and 1 and write a pause-only manifest in Step 4 with an empty `candidates` list. The outer loop keeps the best prior results, and the user decides when to finalize.

## WORKFLOW

**Do ALL steps yourself in the main session.**

### Step 0: Post-eval reports (write if missing)

Check the reports directory under the run's logs directory. For each past iteration that has results in `evolution_summary.jsonl` but NO report, write one. Each report should be **<=30 lines** covering: what changed, which datasets improved/regressed and why, and a takeaway for future iterations.

For complement proposals, include the routed group's coverage, rescues, and regressions where available. Use the group counts from `rounds.json` to distinguish complete paired evaluations from the small comparison sample outside the routed group.

### Step 1: Analyze

1. **Read all state files:**
   - `evolution_summary.jsonl` — what's been tried (one JSON per candidate)
   - `frontier_val.json` — current best configuration per dataset (val accuracy) and the accuracy/context frontier
   - `config.yaml` for current datasets and baselines
   - recent `logs/<dataset>/<agent>/<model>/log.jsonl` traces if they exist
   - `search_context.json` — active directions, current focus, stagnation counters, previous foci and rules, and any required opening or rotation
   - `rounds.json` — candidate results, routing group statistics, best configurations, and cumulative usage
   - `val_question_texts.json` — question text keyed by the row IDs in validation traces

2. Decide whether to open a focus, continue, rotate as required, or request a pause. Compare question-level correctness and regressions with the current global harness. For an iteration that evaluates candidates, formulate 3 hypotheses — each must be falsifiable and target a different mechanism.

### Step 2: Prototype — MANDATORY

**You MUST prototype your mechanism before writing the final system.** Do NOT skip this step. Candidates that skip prototyping tend to have bugs or produce no improvement.

For each candidate:

1. Write a test script in `/tmp/` that exercises the core retrieval/learning logic in isolation.
2. Pull real examples from `logs/<dataset>/<memory>/<model>/log.jsonl` to test against.
3. Try 2-3 variants and compare before picking the best one.
4. Delete scripts when done.

### Step 3: Implement

For each of the 3 candidates:

1. Copy a top-performing base system to `agents/<name>.py`, then make targeted modifications. This copy-then-edit approach ensures correct imports and proven patterns.
2. Implement the new mechanism according to your hypothesis.
3. **Self-critique (mandatory):** After implementing, re-read the file and check: does this system introduce a genuinely NEW mechanism, or is it just a parameter variant? If the logic in `predict()` and `learn_from_batch()` is identical to the base except for numbers, REWRITE with a truly novel mechanism.
4. Validate: `uv run python -c "from text_classification.agents.<name> import *; print('OK')"`

Do not edit `config.yaml` just to register candidates. The outer loop loads the new files in `agents/` from the manifest.

### Step 4: Write pending_eval.json

Write to the path specified in the task prompt (NOT hardcoded — it may be in a run-specific subdirectory):

```json
{
  "iteration": 5,
  "focus": null,
  "pause": {},
  "candidates": [
    {
      "name": "<snake_case_name>",
      "file": "agents/<name>.py",
      "hypothesis": "<falsifiable claim>",
      "axis": "exploitation|exploration",
      "base_system": "<existing archived module name>",
      "components": ["tag1", "tag2", "..."],
      "direction": "complement",
      "routing_condition": "<observable question-text condition>"
    }
  ]
}
```

Use the current iteration number. Set `focus` to null unless opening or rotating. Use `pause` as an object mapping active direction names to reasons, or `{}` to keep searching. Use `direction: "global"` for full-set proposals, with no `routing_condition`. Each candidate's `base_system` names an existing module in `agents/` without the `.py` suffix.

Output: `CANDIDATES: <name1>, <name2>, <name3>` (or `PAUSED` for a pause-only manifest)

## MemorySystem Interface

```python
class MemorySystem(ABC):
    def __init__(self, llm: LLMCallable): ...
    def predict(self, input: str) -> tuple[str, dict[str, Any]]: ...
    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None: ...
    def get_state(self) -> str: ...       # JSON-serializable
    def set_state(self, state: str) -> None: ...
```

- Extend `MemorySystem` from `..memory_system`
- Import `LLMCallable` from `..llm`, `extract_json_field` from `..memory_system`
- Use `extract_json_field(response, "final_answer")` for answer extraction (NOT custom regex)
- Use `self.call_llm(prompt)` for LLM calls (NOT `self._llm` directly)
- `predict` must work without any prior learning (cold start)
- `learn_from_batch` receives list of dicts with keys: input, prediction, ground_truth, was_correct, metadata

## Directory Structure

- Val results: `logs/<dataset>/<memory>/<model>/val.json` (accuracy field)
- Training logs and validation traces: `logs/<dataset>/<memory>/<model>/log.jsonl`
- Memory state: `logs/<dataset>/<memory>/<model>/memory.json`
- Prior reports: `logs/reports/`
- Adaptive checkpoints and routing details: `logs/rounds.json`
- The outer loop keeps held-out test results outside the proposer workspace.

## evolution_summary.jsonl Format

One JSON object per line, one line per evaluated candidate:

```json
{"iteration": 1, "system": "example_system", "avg_val": 46.0, "axis": "exploitation", "hypothesis": "...", "delta": -2.0, "outcome": "46.0% (-2.0)", "components": ["tag1", "tag2", "tag3"]}
```

`avg_val` is the whole-set validation percentage. An unscored trial uses `0.0` and the outcome `failed`. For a complement candidate, the score measures the routed combination of the global and complement harnesses. Use `rounds.json` to find the best global harness and to compare routing and group results.

## Component Analysis

Treat `evolution_summary.jsonl`, `frontier_val.json`, `rounds.json`, and recent validation traces as the shipped search-history sources in this trimmed repo.
