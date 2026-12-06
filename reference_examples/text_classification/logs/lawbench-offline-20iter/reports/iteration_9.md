# Iteration 9 Report

## Candidates

### error_boosted_retrieval (Exploitation) — 46.0% (+0.0)
- Tracked per-example difficulty during training and boosted hard examples' similarity scores by 1.5x in Phase 2. Also preferred hard examples as coverage tiebreakers in Phase 1.
- Matched frontier but did not improve. The difficulty signal is too noisy in early training (most examples are "hard" when memory is small) and the boost factor doesn't change which labels are covered.

### mmr_retrieval (Exploration) — 44.0% (-2.0)
- Replaced Phase 2 top-k similarity with Maximal Marginal Relevance (lambda=0.7) to reduce redundancy in selected examples.
- Slightly worse than baseline. The redundancy that MMR tries to eliminate may actually be beneficial — similar examples reinforce the signal for the correct label rather than wasting budget.

## Takeaway
Selection algorithm tweaks (axis C) are exhausted — 7 iterations of C-axis changes have all tied or regressed. The coverage+similarity two-phase structure with char bigrams is near-optimal for this approach. Future iterations should change memory CONTENT (axis B) or prompt ARCHITECTURE (axis A) rather than selection mechanics.
