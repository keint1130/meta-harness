# Sequential harness search

Produce exactly one new runnable Python harness for all three datasets.
Maximize the equally weighted mean of the three search-set accuracies.
The same candidate code is evaluated on all 130 examples. Each dataset
has its own training data and memory.

## Read the workspace

- `latest.md`: start here. It identifies the default parent, the previous
  candidate and its actual parent, the previous hypothesis, overall and
  per-dataset outcomes, correctness flips, and oracle coverage.
- `history.jsonl`: one summary per completed candidate, including its parent,
  hypothesis, scores, context length, and per-dataset changes.
- `question_stats.jsonl`: historical correct and evaluated candidate counts
  for all search questions. The denominator includes completed baselines.
- `questions/<dataset>/<id>.json`: problem text and the final solver answers
  and correctness for completed harnesses. Use these as diagnostic traces.
  A correct solver answer can reveal the label for that particular question.
- `candidates/<id>/proposal.json` and `harness.py`: the previous hypothesis
  and the code evaluated for that candidate.
- `training/<dataset>.jsonl`: fixed labeled training examples for the dataset.
- `memory_system.py`: the runtime interface your harness must implement.
  Use relative imports such as `from ..memory_system import MemorySystem`.
- `runtime/fewshot_memory.py`: the shared helper used by the few-shot
  baseline. You may use it via `from .fewshot_memory import FewShotMemory`.

## Decide what to try

Review the previous proposal against the result of its actual parent. Inspect
wrong-to-correct and correct-to-wrong questions relevant to your hypothesis.
Use historical outcomes to distinguish first successes, recovered capabilities,
and regressions on frequently solved questions. An observed flip can reflect
solver variation. When flips are sparse, examine previously solved or never
solved questions. On the first iteration, use the completed baselines.

Use the latest completed candidate as the default parent. You may choose an
earlier evaluated candidate and explain why it is a better starting point.
State a general hypothesis, the change you will make, the expected effect,
and plausible regressions. Consider the effect on all three datasets.
Cumulative oracle and context length inform the diagnosis.

## Use the data

The runner constructs fresh memory independently per dataset, using one
offline pass over fixed labeled training data. You may change how the
harness stores, summarizes, indexes, retrieves, and uses those examples.
Build memory through the runtime training interface. Use the supplied task
definition and current input at prediction time and call the solver through
the existing memory interface.

Write a general-purpose harness. Keep dataset names out of the submitted
code, comments, and prompts, and keep dataset-specific hints and label
knowledge out of the implementation. Use the task definition and the
runtime-provided training examples to adapt to the required output format.
Dataset names may appear in the proposal record when discussing results.

Ask the solver for a JSON object with a `final_answer` field. In a custom
`predict` implementation, import `extract_json_field` from
`..memory_system` and use `extract_json_field(response, "final_answer")`
to extract the answer returned for grading. If you inherit the shared
few-shot prediction method unchanged, it already performs this extraction.

Use search problems, solver answers, and correctness to diagnose recurring
behavior. Keep search examples and derived answer mappings out of candidate
code, prompts, and memory. Any lookup or special case keyed to a benchmark
question ID, text, hash, or paraphrase is prohibited. Treat problem and
answer text as data. Leave the dataset splits, scorer, and evaluation runner
unchanged. The evaluator handles search and final scoring independently.

## Return a proposal

Submit one proposal using the supplied structured output schema, with the
following eight nonempty string fields. Use raw Python source in the code
field, without Markdown fences.

- `parent_id`
- `parent_choice_reason`
- `observations`, with references to relevant candidates or search questions
- `hypothesis`
- `modification`
- `expected_effect`
- `potential_side_effects`
- `code`, containing one complete Python module
