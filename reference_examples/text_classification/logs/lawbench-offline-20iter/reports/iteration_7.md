# Iteration 7 Report

## Candidates
- **nearest_then_cover** (exploitation): 44.0% (-2.0 from frontier)
- **ensemble_predict** (exploration): 40.0% (-6.0 from frontier)

## What changed
- `nearest_then_cover`: Reversed hybrid_retrieval's phase order — similarity selection first (60% budget), then coverage backfill (40%). Hypothesis was that the label catalog provides sufficient label awareness and query-relevant examples matter more.
- `ensemble_predict`: 3 independent LLM calls with different selection strategies (pure similarity, pure coverage, hybrid) and majority vote. Each call got 33% of the budget.

## Analysis
- nearest_then_cover regressed 2%. Similarity-first consumed 60% of budget on examples that may not cover important labels. Coverage backfill with only 40% budget covered fewer labels than hybrid_retrieval's 60%. This confirms that front-loading coverage is important — the label catalog alone isn't sufficient for the model to match labels without seeing examples.
- ensemble_predict regressed 6%. Each of the 3 calls got only 10K chars of examples (vs 30K for hybrid_retrieval). The budget fragmentation dramatically reduced per-call example quality. Majority vote couldn't compensate because all 3 calls were working with impoverished context.

## Takeaway
- Coverage-first ordering (hybrid_retrieval's 60/40 split) remains optimal. Reversing the order or splitting the budget across calls consistently hurts.
- The 46% plateau is now robust across 7 iterations. Selection algorithm variants (C axis) are exhausted. Future work must change a different axis entirely — potentially memory content (B), learning triggers (E), or LLM-in-learning (F) with improved implementation over error_rule_learner's attempt.
