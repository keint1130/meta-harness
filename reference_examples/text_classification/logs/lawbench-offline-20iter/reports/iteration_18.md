# Iteration 18 Report

## Candidates
- **knn_label_boost_memory** (exploitation): 48.0% (+0.0) — tied frontier
- **contrastive_pair_memory** (exploration): 44.0% (-4.0) — regressed

## What changed
- knn_label_boost: Added kNN label voting (top-10 nearest, similarity-weighted) to produce a label prior that narrows 134-label search space. Boosted Phase 2 similarity scores for examples matching kNN-predicted labels (2.0x top-3, 1.5x next-2).
- contrastive_pair: Pre-computed similar-text/different-label pairs and showed them as explicit contrastive examples in a three-phase selection (coverage → contrastive → similarity).

## Results analysis
- knn_label_boost tied frontier at 48%. The label prior hint and retrieval boosting didn't improve over base hybrid but didn't hurt either. Suggests kNN adds useful signal but the ceiling may be elsewhere.
- contrastive_pair regressed 4pp. Three-phase selection with explicit pairing cut into the similarity budget without providing enough disambiguation benefit. Paired formatting was likely confusing rather than clarifying.

## Takeaway
kNN label voting is a viable mechanism (doesn't regress) but alone doesn't break 48%. Contrastive pair formatting hurts — explicit pairing wastes context. Future iterations should combine multiple proven 48%-tier mechanisms (kNN, CoT, hybrid retrieval) rather than adding new selection phases.
