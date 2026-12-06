# Iteration 6 Report

## Candidates
- **difficulty_aware** (exploitation): Tracks per-example helpfulness from training predictions, boosting examples seen during correct preds. Avg 49.1% (+0.0).
- **dual_budget** (exploration): Non-uniform context allocation — full text for top-10 anchors, truncated for rest. Avg 47.1% (-2.0).

## Per-dataset breakdown
| Dataset | difficulty_aware | dual_budget | frontier (49.1%) |
|---------|-----------------|-------------|-------------------|
| USPTO | 23.3% | 23.3% | 23.3% |
| Symptom2Disease | 86.0% | 82.0% | 86-88% |
| LawBench | 38.0% | 36.0% | 38.0% |

## Analysis
- **difficulty_aware** tied the frontier for the 4th consecutive time. With batch_size=1 offline training, the helpfulness feedback loop accumulates too slowly to differentiate from raw similarity. The weighting signal is weak when each example is only "seen in context" once.
- **dual_budget** regressed on both S2D (-6pp vs compact_retrieval) and LawBench (-2pp). Truncating examples lost discriminative details, and the anchor/truncated split didn't recover enough label coverage to compensate.
- After 6 iterations, 4 different systems tie at 49.1% average. All use TF-IDF or Jaccard similarity with label diversity pass. The retrieval algorithm is saturated.

## Takeaway
The plateau at 49.1% persists across Jaccard, TF-IDF, MMR, confusion-boosting, difficulty-weighting, and dual-budget approaches. The core bottleneck is the PROMPT ARCHITECTURE (open-ended classification from flat example lists) and possibly the RETRIEVAL UNIT (individual examples vs. structured neighborhoods). Iteration 7 must change the classification paradigm itself, not the retrieval scoring function.
