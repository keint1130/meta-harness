# Iteration 17 Report

## Candidates
1. **label_name_boost_guide** (46%, -6%) — BM25 retrieval boosted by query-to-label-name character overlap. Hypothesis: charge name characters in case text would improve retrieval precision.
2. **top3_selftest_guide** (52%, +0%) — Extracted top-3 predictions during self-test instead of top-1. Hypothesis: denser confusion matrix from runner-up predictions would improve contrastive synthesis.
3. **confusion_aware_retrieval_guide** (44%, -8%) — Combined top-3 confusion, label-name boosting, and confusion-injected example selection. Hypothesis: synergistic combination of three mechanisms would beat each individually.

## Results
Only top3_selftest_guide matched the frontier at 52%. The other two regressed.

## Analysis
- **Label-name boost hurt:** Boosting BM25 by label-name overlap introduced bias toward labels with common characters (e.g., 诈骗 appears in many charge names), degrading retrieval precision for ambiguous queries.
- **Top-3 self-test tied:** 2.2x more confusion pairs (32 vs ~15) enabled broader contrastive synthesis, but the additional pairs were lower-confidence and didn't translate to accuracy gains on val.
- **Combined approach worst:** Stacking three mechanisms created interactions that hurt retrieval quality. The label-name boost was already harmful alone; adding confusion-injection compounded the problem.

## Takeaway
Top-3 confusion extraction matches but doesn't beat the frontier. Retrieval-level modifications (boosting, injection) consistently regress. Future work should explore changes to guide CONTENT or PREDICTION architecture rather than retrieval scoring.
