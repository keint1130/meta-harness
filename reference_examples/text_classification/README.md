# Text Classification

Minimal text classification reference experiment for Meta-Harness. The outer loop writes candidate memory systems to `agents/`; the inner loop evaluates them on the datasets in `config.yaml`.

## Quick Start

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

The release default uses OpenRouter (`openrouter/openai/gpt-oss-120b`). If you want a different provider or your own OpenAI-compatible endpoint, pass `--model` and optionally `--api-base`, or change `config.yaml`. The paper experiments used a local `vllm` deployment of `gpt-oss-120b`, MXFP4 quantized, with `max-model-len=32768`. API-backed runs may perform differently from that setup.

## Release Notes

- `config.yaml` is the source of truth for datasets, models, and active memory systems.
- The public release includes the MCE paper datasets for this experiment under `data/`, so there is no runtime clone step.
- `inner_loop.py` still uses package-mode imports, so the single-candidate command above keeps `PYTHONPATH=..` when run from this directory.
- `benchmark.py` is the sweep/orchestration layer used by `meta_harness.py`; `inner_loop.py` is the single memory-system evaluator that `benchmark.py` dispatches.
