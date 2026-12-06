# Iteration 18 Report

## Candidates
- **predict_verify_coverage** (exploitation): 52.9% (-0.7) — regressed
- **dual_strategy_coverage** (exploration): 53.6% (+0.0) — TIED frontier

## Per-dataset breakdown
| System | USPTO | S2D | LawBench | Avg |
|--------|-------|-----|----------|-----|
| predict_verify_coverage | 26.67% | 88% | 44% | 52.9% |
| dual_strategy_coverage | 26.67% | 88% | 46% | 53.6% |
| frontier (coverage_bm25) | 26.67% | 88% | 46% | 53.6% |

## Analysis

### predict_verify_coverage
Two-phase: broad coverage classification then focused 5-label verification with full-text examples. Lost 2% on LawBench (44% vs 46%) because the verification phase's candidate assembly misses the correct label when the initial prediction is wrong AND the correct label isn't in the top-5 BM25 neighbors. The 2x LLM cost isn't justified.

### dual_strategy_coverage
Ensembles coverage-breadth and BM25-depth strategies, resolving disagreements via neighbor voting. Identical per-dataset scores to coverage_bm25 despite 2x LLM cost. The two strategies agree on most inputs; when they disagree, neighbor voting doesn't reliably pick the right answer.

## Takeaway
Seventh iteration stuck at 53.6%. All multi-call approaches (self_consistency, predict_verify, dual_strategy) fail to improve — the bottleneck is retrieval/representation quality, not inference strategy. Next iteration should target the retrieval algorithm itself or the information encoded in memory, not prompt engineering or multi-pass prediction.
