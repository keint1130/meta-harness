# Iteration 6 Report

## Candidates
- **ngram_bm25_retrieval** (32%, -14%): Character bigram+unigram BM25 tokenization
- **structured_legal_cot** (32%, -14%): 3-step legal analysis chain-of-thought prompt
- **knn_label_prior** (36%, -10%): BM25 k-NN label voting as soft prior

## What happened
All three regressed significantly from the 46% frontier.

**ngram_bm25_retrieval:** Bigram tokenization hurt retrieval quality. Chinese
character-level BM25 works better than bigram BM25 because legal texts share
many individual characters across different charge types, making unigram
matching more discriminative.

**structured_legal_cot:** The 3-step reasoning prompt (identify acts, analyze
elements, match charges) was worse than direct classification. The extra
structure consumed context and the model's intermediate reasoning introduced
error propagation across steps.

**knn_label_prior:** Injecting BM25-based label frequency priors confused the
model rather than helping. The prior duplicated signal already present in
the BM25-retrieved examples, and the frequency normalization introduced noise.

## Key takeaway
The 46% frontier has held for 4 iterations. Tokenization (C), prompt
restructuring (A), and statistical priors (B) all regress. A critical
discovery: both frontier systems' learning mechanisms (confusion tracking,
lessons) are dead in offline mode. The next breakthrough likely requires
making the learning phase actually use the LLM (axis F).
