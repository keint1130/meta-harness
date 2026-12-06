# Iteration 15 Report

## Candidates

1. **stepwise_coverage** (exploitation, 49.3%, -4.3)
   - Added structured chain-of-thought reasoning (enumerate 3 candidates, compare, choose)
   - Regressed across all sparse-regime tasks: LawBench 40% (vs 46%), USPTO 20% (vs 26.7%)
   - S2D held at 88%

2. **calibrated_coverage** (exploration, 53.6%, +0.0)
   - Added self-calibration warnings from training prediction bias tracking
   - Perfectly tied coverage_bm25 on all 3 datasets (26.7/88/46)
   - Calibration mechanism had no effect — likely because only 1 epoch of training doesn't accumulate enough prediction data for meaningful calibration

## Per-dataset breakdown
| Dataset | stepwise_coverage | calibrated_coverage | frontier |
|---|---|---|---|
| USPTO | 20.0% | 26.7% | 26.7% |
| S2D | 88.0% | 88.0% | 88.0% |
| LawBench | 40.0% | 46.0% | 46.0% |

## Takeaways
- Structured reasoning in the prompt hurts sparse-regime accuracy — the extra output format complexity reduces the model's ability to pattern-match from examples
- Calibration from training errors needs more data than 1 epoch provides to be useful
- The 53.6% frontier (coverage_bm25) remains unbeaten for 3 iterations
- Key bottleneck: sparse regime (LawBench 46%, USPTO 26.7%) — need fundamentally different approaches
