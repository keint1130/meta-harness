# Iteration 17 Report

## Candidates
1. **stripped_unigram_memory** (exploitation, 46%): Replaced bigram Jaccard with boilerplate-stripped unigram Jaccard for retrieval similarity. Hypothesized Chinese character-level semantics + noise removal would improve retrieval recall.
2. **candidate_comparison_memory** (exploration, 44%): Organized similarity-phase examples by candidate label in a structured comparison format instead of flat listing.

## Results
- stripped_unigram_memory: 46% (-2% vs frontier) — unigram similarity didn't outperform bigrams; boilerplate stripping provided no measurable benefit
- candidate_comparison_memory: 44% (-4% vs frontier) — structured comparison format hurt; flat example lists remain more effective

## Analysis
Both retrieval similarity variants (bigram, unigram, stripped) converge to ~46%. The similarity metric itself is not the bottleneck — 13 retrieval variants have been tested across iterations and none broke 48%. The frontier plateau at 48% persists across 3 systems (cot_exemplar, corrective_cot, forced_reasoning) that all share the same hybrid selection base, suggesting the limit is in the selection architecture or prompt structure, not retrieval scoring.

## Takeaway
Future iterations should avoid further retrieval scoring changes (axis C is exhausted with 20+ variants). Focus on axes B (memory content/structure) and novel prompt architectures (axis A) that change HOW information is organized, not how it's scored.
