# Iteration 9 Report

## Candidates
1. **tiered_label_guide** (exploitation, 42%) — Label-level BM25 scoring with 3-tier context allocation: top 15 labels get description + example, next 35 description only, rest names only.
2. **pairwise_distinction_guide** (exploration, 46%) — LLM-synthesized pairwise distinction notes for text-similar label pairs, detected via centroid cosine similarity.
3. **compressed_exemplars_guide** (exploration, 46%) — LLM-compressed case summaries (~80 chars) to fit 3x more examples in context.

## Results
All three regressed from the 50% frontier. No improvement.

## Analysis
- **tiered_label_guide at 42%**: Dynamic tier allocation by query reduced to only 15 labels getting full treatment, starving the long-tail. The frontier's uniform guide (description for all 134) is more robust.
- **pairwise_distinction_guide at 46%**: Distinction notes added ~1K chars of context overhead for marginal disambiguation value. Similar-text labels detected by centroid cosine aren't necessarily the labels the model confuses.
- **compressed_exemplars_guide at 46%**: Despite fitting ~3x more examples, compressed summaries lost legally-relevant detail. Higher example count doesn't compensate for lower per-example quality.

## Takeaway
The frontier's balance — compact synthesized guide for all 134 labels + full-detail BM25 examples — is hard to beat by adding more prompt sections or compressing examples. Improvements likely need to target the quality of the guide descriptions themselves (only 31/134 are LLM-synthesized; 80 are raw snippets from single-example labels) or fundamentally change how retrieval interacts with the guide.
