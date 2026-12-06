# Iteration 15 Report

## Candidates
1. **stratified_label_retrieval** (50%, -2): Label-stratified BM25 selection guaranteeing diverse label coverage in examples
2. **bm25_difficulty_guide** (44%, -8): BM25 leave-one-out confusion detection across all 200 examples at zero LLM cost
3. **query_contrastive_examples** (46%, -6): Query-adaptive contrastive section activated only for known confusion pairs in top BM25 candidates

## Analysis
All three regressed from the 52% frontier. Stratified_label_retrieval came closest (50%) — label diversity in examples helps slightly but doesn't outweigh the relevance cost of displacing top BM25 matches. BM25_difficulty_guide's zero-cost confusion detection produced a noisier, less accurate confusion matrix than the 30-sample LLM self-test (BM25 nearest-neighbor label != LLM confusion target). Query_contrastive_examples shows conditional disambiguation doesn't outperform the static universal guide.

## Takeaway
The universal_synth_guide architecture (universal synthesis + self-test confusion + enhanced contrastive + BM25 top-K) is robust. Modifications to retrieval selection and context allocation consistently regress. Future iterations should explore genuinely different mechanisms: hierarchical label organization, denser confusion detection via targeted rather than random testing, or dynamic per-query context assembly.
