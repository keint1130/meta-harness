# Iteration 2 Report

## Candidates
- **hybrid_retrieval** (exploitation): 46.0% (+0.0 vs frontier) — matched frontier, became new best
- **two_pass_classify** (exploration): 44.0% (-2.0) — slight regression but strong Pareto point

## What changed
- `hybrid_retrieval`: Replaced random backfill in greedy_coverage with character bigram Jaccard similarity backfill. Coverage phase gets 60% budget, similarity backfill gets 40%.
- `two_pass_classify`: Two-pass architecture — Pass 1 narrows to 7 candidate labels using just the label list, Pass 2 classifies with focused examples for those candidates only.

## Analysis
- hybrid_retrieval achieved 46% using 30K chars. The similarity backfill added +8% over greedy_coverage (38%), showing query relevance matters alongside label coverage.
- two_pass_classify achieved 44% with only 6.6K chars — a 4.6x context reduction for only 2% accuracy loss. Strong Pareto point: the narrowing step effectively filters irrelevant labels.
- two_pass_classify's weakness: if Pass 1 misses the correct label, Pass 2 can't recover. With 134 labels, narrowing to 7 is aggressive.
- Character bigram Jaccard is a crude similarity metric for Chinese text but still helped significantly.

## Takeaway
Both retrieval relevance (hybrid) and context efficiency (two-pass) improved over iteration 1.
Next: explore (1) error-aware learning that targets the model's actual confusion patterns, (2) memory structures that enable broad coverage with limited context.
