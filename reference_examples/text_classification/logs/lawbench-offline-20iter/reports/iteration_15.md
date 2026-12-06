# Iteration 15 Report

## Candidates
- **anchor_expand_retrieval** (exploitation): 46% (-2% vs frontier)
- **analytical_framework_prompt** (exploration): 0% (failed)

## Analysis

**anchor_expand_retrieval**: Pseudo-relevance feedback — using top-5 similar examples' labels to expand retrieval with same-label examples — tied hybrid_retrieval at 46% but didn't beat the 48% frontier. The anchor label expansion added complexity without benefit; when anchors are wrong (64.5% of cases), the expanded examples introduce noise.

**analytical_framework_prompt**: Complete failure (0%). The structured legal analysis framework and domain-specific formatting (Case/Charge instead of Q/A) broke the JSON extraction pipeline. The system returned no valid predictions. This confirms that prompt format changes are high-risk — the extraction logic depends on specific output patterns.

## Takeaways
1. Pseudo-relevance feedback is unreliable when anchor accuracy is low (35.5%).
2. Prompt format changes that deviate from the proven Q/A + JSON pattern are catastrophically fragile.
3. The 48% ceiling has persisted for 4 iterations — a fundamentally different mechanism is needed.
4. Cross-referencing the other run: BM25 retrieval achieved 53.6% there vs 46% for bigram Jaccard here. The retrieval algorithm itself is the bottleneck.
