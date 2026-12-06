# Iteration 17 Report

## Candidates
- **self_consistency_coverage** (exploitation): 53.6% (+0.0) — TIED frontier
- **compressed_deep_coverage** (exploration): 48.4% (-5.2) — regressed

## Analysis

### self_consistency_coverage
Two LLM calls with different example orderings (reverse vs shuffle), disagreements resolved via BM25 neighbor voting. Tied frontier at 53.6% — identical per-dataset scores to coverage_bm25 (S2D 88%, LawBench 46%, USPTO 26.7%). The 2x LLM cost yielded zero improvement, suggesting that ordering perturbation doesn't produce useful diversity for this model.

### compressed_deep_coverage
Two-tier prompt (5 full-text BM25 anchors + 150-char truncated coverage). Regressed -5.2%. Continues the pattern from iterations 6, 14, 16 where tiered/hybrid approaches consistently hurt. Mixing display formats confuses the LLM or the budget tradeoff isn't worthwhile.

## Takeaway
Fifth straight iteration with no improvement over the 53.6% frontier. Tiered prompt approaches (4 failures now) should be abandoned. Self-consistency with ordering perturbation doesn't help — any future multi-call approach needs to give the LLM qualitatively different information per call, not the same examples in different order.
