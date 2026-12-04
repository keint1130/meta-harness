---
name: meta-harness-adaptive-portfolio
description: Run one iteration of memory system evolution across full validation and fixed complement groups.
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

## Global search, fixed groups, and pauses

- **Global.** Improve correct predictions on all validation questions. Use `group: "global"`.
- **Complement.** Improve correct predictions on one fixed validation group. Use the group's ID. Start from the group best or justify a different archived base with evidence from the group's remaining errors. Compare all proposals for this group on the same rows. Use rescue and loss counts, and report new coverage separately from the group score.
- Look for a recurring failure pattern across the best global harness, frontier alternatives, and other evaluated harnesses. Use `question_coverage.json` to identify rarely solved questions and to distinguish missing evaluations from errors.
- Open at most one new group per iteration and keep at most two groups active. In `new_group`, give its new ID, describe the failure pattern in `focus`, and state a `condition` observable from the question text. Avoid quotes, row IDs, answer labels, previous outputs, and gold correctness in the condition. Aim for 10–30 of the 50 questions. The outer loop uses Jev's score strictly above 0.4 to fix the group membership. Groups may overlap.
- Give each active direction at least one of the three proposal slots, including any new group. Allocate the remaining slots using recent gains and likely evaluation cost. Keep an existing group's membership and condition fixed while improving mechanisms within it.
- When `required_new_group` is true, propose a new group and allocate it at least one slot. Inspect `tried_groups` for earlier outcomes. After an out-of-range proposal, revise its condition. When replacing a retired group, target a different failure pattern.
- Use `pause` to give an evidence-based reason for each direction to pause. A required group opening takes precedence over pauses. If no direction remains active, complete Steps 0 and 1 and submit an empty candidate list. The user decides when to resume and finalize.

## WORKFLOW

**Do ALL steps yourself in the main session.**

### Step 0: Post-eval reports (write if missing)

Check the reports directory under the run's logs directory. For each past iteration that has results in `evolution_summary.jsonl` but NO report, write one. Each report should be **<=30 lines** covering: what changed, which datasets improved/regressed and why, and a takeaway for future iterations.

For complement proposals, include the fixed group's score, rescues and regressions, and new coverage. Use `coverage_progress.md` and `rounds.json` to identify which group was evaluated and which candidate holds its best score.

### Step 1: Analyze

1. **Read all state files:**
   - `evolution_summary.jsonl` — what's been tried (one JSON per candidate)
   - `frontier_val.json` — current best configuration per dataset (val accuracy) and the accuracy/context frontier
   - `config.yaml` for current datasets and baselines
   - recent `logs/<dataset>/<agent>/<model>/log.jsonl` traces if they exist
   - `search_context.json` — active directions, fixed question IDs, group bests, stagnation counters, and required transitions
   - `coverage_progress.md` — group best updates and new coverage by candidate
   - `question_coverage.json` — evaluated harness count, correct harness count, and correct harness names per question
   - `rounds.json` — candidate results, routing group statistics, best configurations, and cumulative usage
   - `val_question_texts.json` — question text keyed by the row IDs in validation traces

2. Decide whether to open a group, continue, replace a retired group as required, or request a pause. Compare question-level correctness with each direction's best harness. For an iteration that evaluates candidates, formulate 3 hypotheses — each must be falsifiable and target a different mechanism.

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
  "new_group": {
    "id": "new_group_id",
    "focus": "<recurring failure pattern>",
    "condition": "<observable question-text condition>"
  },
  "pause": {},
  "candidates": [
    {
      "name": "<snake_case_name>",
      "file": "agents/<name>.py",
      "hypothesis": "<falsifiable claim>",
      "axis": "exploitation|exploration",
      "base_system": "<existing archived module name>",
      "components": ["tag1", "tag2", "..."],
      "group": "new_group_id",
      "description": "<concise description of the mechanism and intended strengths>"
    }
  ]
}
```

Use the current iteration number. Set `new_group` to null when continuing existing directions. Use `pause` as a map from direction IDs to reasons, or `{}` to keep searching. Use `group: "global"` for full validation and a group ID for complement proposals. Each candidate's `base_system` names an archived module in `agents/` without the `.py` suffix.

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

- Full val results: `logs/<dataset>/<memory>/<model>/val.json`
- Fixed-group results: `logs/<dataset>/<memory>/<model>/group_val.json`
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

`avg_val` is the whole-set validation percentage. A group trial uses `0.0` with a group score or a failure reason in `outcome`. Use `coverage_progress.md`, `rounds.json` and `group_val.json` for group results.

## Component Analysis

Treat `evolution_summary.jsonl`, `frontier_val.json`, `rounds.json`, and recent validation traces as the shipped search-history sources in this trimmed repo.
