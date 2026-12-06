# Iteration 10 Report

## Candidates
- **metric_router** (exploitation): Routed between Jaccard+diversity (dense) and TF-IDF+cap+hints (sparse) based on label density. Achieved 50.4% avg.
- **ensemble_predict** (exploration): Two independent LLM calls with different retrieval strategies, disagreement resolved by neighbor voting. Achieved 49.1% avg.

## Per-dataset breakdown
| System | USPTO | S2D | LawBench | Avg |
|--------|-------|-----|----------|-----|
| metric_router | 23.3% | 88% | 40% | 50.4% |
| ensemble_predict | 23.3% | 88% | 36% | 49.1% |

## Analysis
- metric_router successfully combined per-dataset bests via density routing, tying the theoretical ceiling of combining individual dataset champions.
- ensemble_predict regressed on LawBench (36% vs 40%): neighbor-based tie-breaking for disagreements was unreliable in the sparse label regime, sometimes overriding a correct TF-IDF prediction with an incorrect Jaccard one.
- The dual-call approach consumed 2x LLM budget without improving accuracy — independent parallel calls don't add signal when both strategies see the same training data.

## Takeaway
Routing is the right framework when strategies have complementary strengths. Multi-call approaches need a more principled resolution mechanism than neighbor voting — the value of a second call depends on how it processes the first call's output, not just generating an independent opinion.
