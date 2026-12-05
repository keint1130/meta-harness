# Text Classification

Minimal text classification reference experiment for Meta-Harness. The outer loop writes candidate memory systems to `agents/`; the inner loop evaluates them on the datasets in `config.yaml`.

## Quick Start

### Sequential search across three datasets

```bash
uv run python meta_harness.py --sequential-search --run-name sequential-01 --iterations 20
uv run python meta_harness.py --sequential-search --run-name sequential-01 --test
```

Each iteration proposes one shared harness and evaluates all search examples
from LawBench (50), Symptom2Disease (50), and USPTO (30). The two fixed
baselines are evaluated first. Each dataset starts with fresh memory and uses
one offline training pass. Reusing the run name resumes an incomplete
candidate and runs the requested number of additional iterations. Final
evaluation freezes one highest-mean harness and uses its saved trained
states. Ties for final selection go to the first recorded ranking entry in
iteration order, with baseline IDs ordered alphabetically.

Requires a Linux Docker engine for live runs. Put the credentials in the
repository-root `.env` (copy `.env.example` if needed):

```dotenv
ANTHROPIC_API_KEY=
OPENROUTER_API_KEY=
```

The launcher loads these values automatically on the machine running the
experiment, including when invoked from a different working directory.
Existing shell variables take precedence, followed by an optional
`reference_examples/text_classification/.env`, then the repository-root
`.env`. Both files are ignored by Git.

The proposer sees a temporary read-only view of the completed search
history and the labeled training split. Candidate containers have no network
or provider keys. They receive labeled examples only in training and unlabeled
inputs in prediction. The host forwards solver prompts and grades results.
The source check rejects benchmark names, exposed search IDs, direct text copies,
and common literal hashes. A custom `predict` must use the shared
`extract_json_field` helper for the solver's `final_answer`. These checks do not
certify that search-data memorization is absent.

See `logs/sequential-search/<run-name>/candidate_results.md` for all candidate
scores and `best.md` for overall and dataset-specific records and ties. Both
refresh after each completed evaluation. `events.jsonl` records run progress
and usage. The launcher prints phase start and completion messages and elapsed
time every 30 seconds during long proposer, training, or evaluation phases.
Transient solver connection and server errors get bounded retries. A failed
provider request records the error type, HTTP status when available, request
number, and prompt size in `events.jsonl` without the prompt or response body.
`candidates/<id>/predictions.jsonl` holds solver answers, correctness,
and measured context length. Final results are under `final_eval/`.

The run exports `summary.json`, `evolution_summary.jsonl`, and
`frontier_val.json` for the existing analysis tools. It renders the combined
and per-dataset accuracy–context diagrams when the search invocation finishes.
The combined plot weights the datasets equally and includes measured zero
context. Pass `--include-zero-context` to `plot_pareto.py` when replotting a
compatibility export or an older run for comparison.

### LawBench search with fixed complement groups and a routing portfolio

The control generates three full-validation harnesses per iteration. The
portfolio run shares iteration 1 with that control. Later iterations still
generate three harnesses, allocated among global search and up to two fixed
complement groups. Each new group uses Jev scores above 0.4 and accepts 10–30
validation questions. Its question IDs stay fixed while candidates improve.

```powershell
uv run python meta_harness.py --split-control --run-name law-portfolio-control-1 --iterations 4
uv run python meta_harness.py --adaptive-portfolio --run-name law-portfolio-1 --warmup-from law-portfolio-control-1 --iterations 3
```

`coverage_progress.md` shows group sizes, best harnesses, changes in correct
counts, stagnation and new coverage by validation question ID.
`question_coverage.json` records evaluated and successful harness counts and
names. The accuracy/context frontier uses full-validation results. Partial
results are in `group_val.json` in the corresponding legacy harness directory.
The standard `--baseline-only`, `--iterations` and `--resume-pending` options
operate on the saved run.

For the initial trial, check whether the same fixed group has been evaluated
in two completed iterations. If necessary, append one iteration to each run
at a time (without repeating `--warmup-from`), stopping when that condition is
met or both runs reach iteration 7. Select routing once at the final common
checkpoint. The examples below use checkpoint 4.

```powershell
uv run --with 'sentence-transformers>=3,<6' python meta_harness.py --adaptive-portfolio --run-name law-portfolio-1 --select-routing --at-iteration 4
uv run python meta_harness.py --compare-runs law-portfolio-control-1 law-portfolio-1
```

To apply the same routing selection to the control's saved validation results:

```powershell
uv run --with 'sentence-transformers>=3,<6' python meta_harness.py --split-control --run-name law-portfolio-control-1 --select-routing --at-iteration 4
```

The selection uses saved validation predictions and local BGE-M3 question
embeddings. A first embedding run requires access to the pinned Hugging Face
model or a populated local model cache. It uses the same neutral Jev task,
evidence policy and Noul question as the clustering experiment's per-harness
nearest-three condition with answers. Each reference includes the instruction,
observed correctness and the harness's actual final output. Each request scores
one harness so its result can be reused across trials. Scores are cached per
Jev model and request. Use a new run name to repeat a completed selection with
this prompt. The selection report lives at
`routing_selections/000004.json` and records each trial, routed accuracy lower
bound, unevaluated assignments, oracle coverage and Jev usage. Each trial
records the portfolio size it started from. After an acceptance, previously
rejected candidates can be retried using their cached scores. Repeating the
command resumes an interrupted selection. An older single-pass report is
archived under `routing_selections/single-pass/` when reselecting an unfrozen
checkpoint with matching validation evidence and prompt.

To explicitly freeze and evaluate the selected checkpoint on the held-out set:

```powershell
uv run python meta_harness.py --split-control --run-name law-portfolio-control-1 --test --at-iteration 4
uv run --with 'sentence-transformers>=3,<6' python meta_harness.py --adaptive-portfolio --run-name law-portfolio-1 --test --at-iteration 4
```

The portfolio test writes the full anchor result and a `portfolio-routed`
result under `results/LawBench/`. The routed result includes each harness's
assigned question count, correct count, and rescues and losses relative to the
anchor. Repeating a completed test command refreshes these reports from the
saved results and predictions.

To measure the effect of filling in unevaluated validation predictions at a
saved checkpoint, run the supplemental evaluation. The first command lists
the required predictions and training jobs. The second fills them in and
repeats portfolio selection with the enlarged validation evidence.

```powershell
uv run python supplement_portfolio_val.py --run-name law-portfolio-1 --at-iteration 20 --dry-run
uv run --with 'sentence-transformers>=3,<6' python supplement_portfolio_val.py --run-name law-portfolio-1 --at-iteration 20
```

The report is `supplemental_val/000020/summary.json` inside the run directory.
The supplemental directory keeps its own predictions and selection output.
Repeating the second command reuses completed predictions and matching Jev
requests.

Run the portfolio follow-up experiments from the same directory:

```powershell
uv run python evaluate_portfolio_followup.py frontier-test --dry-run
uv run python evaluate_portfolio_followup.py frontier-test
uv run --with 'sentence-transformers>=3,<6' python evaluate_portfolio_followup.py holdout-route
uv run --with 'sentence-transformers>=3,<6' python evaluate_portfolio_followup.py holdout-test
```

`frontier-test` freezes the validation frontier plus enough additional
observed contributors to cover the same validation questions as the full
pool. It reuses the original training states and existing test predictions.
`holdout-route` applies the same code pool to a fixed 150/50 split of the
original 200 training rows (default seed 42). It trains fresh memory with
the 150 retained rows. It obtains Jev reference evidence by applying that
memory to the original validation file, now the search split. It selects
the portfolio on the new 50 rows. The solver receives question text alone
for search, new validation, and test; the host grades its answers.
`holdout-test` uses the selected portfolio and the same rebuilt memories.

Both follow-ups save their plan, predictions, and summary under
`followup/` in the source run. Use `--dry-run` to inspect either plan.
Pass `--include-supplemental-winner` to add the winner of the full-val
supplement, and use the same flags for both holdout commands.

### Paired LawBench search with adaptive splitting

Run the paired experiment from this directory. It uses the Docker Linux engine
for both proposer and solver isolation. The first live run builds its image
from `adaptive_split.Dockerfile` and the copied `uv.lock`. Use the credentials
described below for Claude Code, the solver, and Jev.

To evaluate and save only `no_memory` and `fewshot_all` on all 50 validation
questions, run:

```powershell
uv run python meta_harness.py --adaptive-split --run-name law-adaptive --baseline-only
```

This step uses the solver. Repeating it or starting the search with the same
run name reuses the saved baseline snapshot at `rounds/000000.json`.

```powershell
uv run python meta_harness.py --split-control --run-name law-control --iterations 7
uv run python meta_harness.py --adaptive-split --run-name law-adaptive --warmup-from law-control --iterations 6
uv run python meta_harness.py --split-control --run-name law-control --iterations 5
uv run python meta_harness.py --adaptive-split --run-name law-adaptive --iterations 5
uv run python meta_harness.py --compare-runs law-control law-adaptive
```

The adaptive run imports the baselines and iteration 1 of the control. That is
why it adds six iterations during its first invocation. `--iterations` is the
maximum number of additional iterations per invocation. Comparisons report
common completed checkpoints up to iteration 20. If an evaluation is
interrupted, reuse the mode and run name with `--resume-pending --iterations 1`.
The pending iteration counts toward the additional limit. A proposer pause
leaves the run available for another invocation.

Run held-out evaluation explicitly at a common checkpoint when ready to freeze:

```powershell
uv run python meta_harness.py --split-control --run-name law-control --test --at-iteration 12
uv run python meta_harness.py --adaptive-split --run-name law-adaptive --test --at-iteration 12
uv run python meta_harness.py --compare-runs law-control law-adaptive
```

Checkpoints and final results live under `logs/lawbench-adaptive-split/<run-name>/`.
Completed checkpoints export the original `evolution_summary.jsonl`,
`frontier_val.json`, `summary.json`, and
`LawBench/<system>/<model>/{val.json,memory.json,log.jsonl}` layout. The frontier uses validation accuracy and mean memory
context characters, measured over the selected predictions in routed runs.
Claude transcripts are saved locally under `claude_sessions/`.
The proposer receives the search summaries, reports, and per-system
validation logs and memory states in its staged workspace. Routing details
and the selected global and routed configurations are in the checkpoints.
Explicit test finalization writes `frontier.json` and
`results/LawBench/<system>/<model>/test.json`.
Search checkpoints report cumulative usage. `search` is the solver usage for
validation evaluation and `proposer` is the Claude Code usage for generating
candidates. Training and Jev usage have their own fields. The test
record also includes routing, selected solver calls, full single-harness
evaluation, and extra work for oracle measurement. Held-out answers stay with
the host scorer, which saves graded predictions under `test_predictions/`.
Each checkpoint records
usage from the saved evaluations and provider responses. Missing provider
cost information is shown as unavailable. The shared warmup's recorded cost
is attributed to each arm for comparison.

By default Jev uses `typesafe/jev-1.14` with the pinned served snapshot
`typesafe/jev-1.14-20261014`. If your provider serves a different snapshot,
set `--jev-model` and `--jev-served-model` for both runs from the start.

### Original text-classification example

Install:

```bash
cd reference_examples/text_classification
uv sync
```

Set the provider credentials before running the evolution loop. On PowerShell,
prompt for them without echoing the values or placing them in shell history:

```powershell
$env:ANTHROPIC_API_KEY = Read-Host "Anthropic API key" -MaskInput
$env:OPENROUTER_API_KEY = Read-Host "OpenRouter API key" -MaskInput
```

On Bash, use silent prompts:

```bash
read -rsp "Anthropic API key: " ANTHROPIC_API_KEY && echo
read -rsp "OpenRouter API key: " OPENROUTER_API_KEY && echo
export ANTHROPIC_API_KEY OPENROUTER_API_KEY
```

The proposer requires the Claude Code CLI on `PATH` and pins
`claude-opus-4-6` rather than the moving `opus` alias.

Run one search iteration:

```bash
uv run python meta_harness.py --iterations 1
```

Run one memory system on one dataset:

```bash
RUN=logs/manual
OUT="$RUN/Symptom2Disease/fewshot_all/gpt-oss-120b"
mkdir -p "$OUT"
PYTHONPATH=.. uv run python -m text_classification.inner_loop \
  --memory fewshot_all \
  --dataset Symptom2Disease \
  --model openrouter/openai/gpt-oss-120b \
  --val-output "$OUT/val.json" \
  --save-memory "$OUT/memory.json"
uv run python benchmark.py --logs-dir "$RUN" --results
```

By default this uses the model in `config.yaml` (`openrouter/openai/gpt-oss-120b`). To target another provider or any OpenAI-compatible endpoint, override `--model` and optionally `--api-base`.

Print the benchmark summary:

```bash
uv run python benchmark.py --results
```

Evolution uses validation results only. Finalize a named run explicitly after
selection is complete:

```bash
uv run python meta_harness.py --run-name my-run --test
```

### Plot evolution accuracy

For the 20-iteration offline run, plot the two baselines at iteration 0, both
candidates from every iteration, and the cumulative best validation accuracy:

```bash
uv run python plot_evolution.py --show
```

The PNG is saved beside the run summary as
`logs/offline-1epoch-20iter/evolution_accuracy.png`. Use `--summary` and
`--output` to plot a different run or choose another output path.

Plot the accuracy/context-length trade-off and its Pareto frontier:

```bash
uv run python plot_pareto.py --show
```

This saves `logs/offline-1epoch-20iter/accuracy_context_pareto.png`.

Test results are written under `logs/my-run/results/` and printed at the end.
Finalization permanently blocks more evolution under that run name. The test
data is included in this public repository, so this is operational isolation,
not access control.

Run provider-free tests:

```bash
PYTHONPATH=.. uv run python -m unittest discover -s tests -v
```

## Layout Notes

- `agents/` contains the baselines and generated candidates.
- `.claude/skills/meta-harness/SKILL.md`: main proposer prior used by `meta_harness.py`.

## Runtime And Cost

### Reevaluate the main-clean LawBench candidates

Run from this directory with an OpenRouter API key configured.

```powershell
uv run --with 'sentence-transformers>=3,<6' python evaluate_clean_portfolio.py all
```

The default source is main-clean's `lawbench-all-01`, with its 60 proposals and
two baselines. The script archives code and saved memory, reevaluates every
candidate on all 50 validation questions, recomputes the accuracy/context frontier,
and greedily adds candidates that extend its observed oracle. It evaluates this
candidate pool on all 100 test questions and selects routing configurations using
strict improvement and improvement-first tie acceptance. Both rules consider
only positive observed oracle gains. The same comparisons use a rebuilt
150-example memory and the seed-42 holdout of 50 original training examples.

Results and resumable predictions are saved under
`logs/lawbench-main-clean-reeval/main-clean-lawbench-01/`.
Actions `val`, `pool-test`, `routing-test`, `holdout-route`, and
`holdout-test` run individual stages. `--dry-run` archives and checks inputs.
`--source-project`, `--source-run`, and `--output` override the defaults.

The release default uses OpenRouter (`openrouter/openai/gpt-oss-120b`). If you want a different provider or your own OpenAI-compatible endpoint, pass `--model` and optionally `--api-base`, or change `config.yaml`. The paper experiments used a local `vllm` deployment of `gpt-oss-120b`, MXFP4 quantized, with `max-model-len=32768`. API-backed runs may perform differently from that setup.

## Release Notes

- `config.yaml` is the source of truth for datasets, models, and active memory systems.
- The public release includes the MCE paper datasets for this experiment under `data/`, so there is no runtime clone step.
- `inner_loop.py` still uses package-mode imports, so the single-candidate command above keeps `PYTHONPATH=..` when run from this directory.
- `benchmark.py` is the sweep/orchestration layer used by `meta_harness.py`; `inner_loop.py` is the single memory-system evaluator that `benchmark.py` dispatches.
