# Iteration 12 Report

## Candidates
- **discriminative_prompt** (exploitation): Added per-label discriminative term features to sparse-regime prompt
- **adaptive_context_bm25** (exploration): Dynamic context budget per query based on BM25 score concentration

## Results
- discriminative_prompt: 46.7% (-5.1) — heavy regression across all datasets
- adaptive_context_bm25: 48.4% (-3.4) — regression, especially on sparse tasks

## Analysis
discriminative_prompt's per-label term statistics added noise rather than signal. The extra
prompt content consumed budget that would have been better spent on examples. The
statistical features (term frequency ratios) don't translate into useful LLM reasoning.

adaptive_context_bm25's confidence-based budget sizing backfired: shrinking the budget for
"confident" queries actually removed useful examples, while expanding for uncertain queries
added low-relevance noise. The fixed 30000-char budget remains hard to beat.

## Takeaway
Both prompt-engineering (adding features) and context-sizing (dynamic budget) have now
regressed. The frontier (bm25_retrieval at 51.8%) is robust. Future work should target
novel mechanisms in the prediction pipeline or memory content, not prompt decoration or
budget tuning. Axes B (memory content) and F (LLM in learning) are underexplored.
