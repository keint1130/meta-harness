# Iteration 8 Report

## Candidates
1. **guide_contrastive_fusion** (exploitation, 46%) — Fused llm_distilled_guide (50%) with confusion_contrastive (46%). Added both synthesized guide descriptions and confusion-tracked contrastive pairs.
2. **progressive_distillation** (exploration, 40%) — Progressive label synthesis during training, including single-example synthesis for full coverage.
3. **sentence_retrieval_guide** (exploration, 42%) — Sentence-level BM25 retrieval with distilled guide.

## Results
All three candidates regressed from the 50% frontier. No improvement.

## Analysis
- **guide_contrastive_fusion at 46%**: The contrastive section consumes context budget that the guide would use more effectively. In offline mode, the confusion matrix is mostly empty (was_correct is unreliable), so the contrastive mechanism adds little value while stealing budget from BM25 examples.
- **progressive_distillation at 40%**: Synthesizing descriptions incrementally (including from single examples) produced lower-quality descriptions than the batch synthesis approach, which can compare multiple examples.
- **sentence_retrieval_guide at 42%**: Sentence-level granularity lost cross-sentence context needed for legal charge classification. Cases require holistic understanding, not sentence fragments.

## Takeaway
The llm_distilled_guide's strength comes from its efficient use of context: compact synthesized guide + BM25 examples fill the budget well. Combining multiple mechanisms is counterproductive when they compete for the same context budget. Future work should find ways to improve context efficiency (more signal per character) rather than adding competing sections.
