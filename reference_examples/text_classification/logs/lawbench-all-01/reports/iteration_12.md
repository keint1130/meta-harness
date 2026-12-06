# Iteration 12 Report

## Systems tested
1. **relevance_ordered_guide** (exploitation, 48%): Sorted guide entries by BM25 label relevance per query, exploiting positional attention bias. -4% vs frontier.
2. **confusion_cluster_guide** (exploration, 48%): Grouped confused labels into clusters and synthesized cluster-level comparative guides. -4% vs frontier.
3. **iterative_refine_guide** (exploration, 48%): Two-pass learning (synthesize → self-test with guide → resynthesize residual). -4% vs frontier.

## Analysis
- relevance_ordered_guide: Dynamic guide ordering didn't help — sorting 134 entries per query adds computation but the LLM likely processes the full context regardless of order at this scale.
- confusion_cluster_guide: Cluster-level descriptions were too abstract. Pairwise distinctions (iter 9, 46%) were already marginal; abstracting further to clusters diluted the signal.
- iterative_refine_guide: Second-pass resynthesis didn't improve because the guide-present self-test has different error patterns than guide-absent self-test. Residual confusion changes when the guide is present, making the refinement target a moving target.

## Takeaway
All three iteration 12 systems scored 48%, -4% from frontier. Guide-level modifications (ordering, clustering, iterative refinement) are exhausted. Need fundamentally different approaches: change the prompt architecture, the example format, or the prediction strategy itself.
