# Iteration 1 Report

## Candidates
- **greedy_coverage** (exploitation): 38.0% (+0.0 vs frontier) — tied with baseline fewshot_all adjusted frontier
- **label_organized** (exploration): 20.0% (-18.0) — severe regression

## What changed
- `greedy_coverage`: Greedy set-cover selection maximizing label coverage in few-shot context, plus a flat label catalog header. Uses 30K char budget.
- `label_organized`: Grouped examples under label headers in a catalog format, truncated questions to 250 chars.

## Analysis
- LawBench has 134 unique labels across 200 training examples; 80 labels appear only once. Multi-label: 63/200 examples.
- `greedy_coverage` matched the prior frontier (38%) — the label catalog + coverage-aware selection helps but didn't beat what random sampling with coverage already achieved.
- `label_organized` collapsed to 20% — truncating questions to 250 chars likely lost critical legal details, and the grouped format may confuse the model vs flat Q/A pairs.

## Takeaway
Label coverage matters but the selection mechanism alone isn't enough at 38%. Future work should try:
(1) similarity-based retrieval to show more relevant examples,
(2) LLM-synthesized label descriptions to compress information better than raw examples.
