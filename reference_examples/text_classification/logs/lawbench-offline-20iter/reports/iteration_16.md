# Iteration 16 Report

## Candidates
- **bm25_hybrid_memory** (exploitation): BM25 scoring in Phase 2 similarity retrieval → 40% (-8%)
- **coverage_trunc_bm25** (exploration): Coverage-first with truncated 200-char examples + BM25 per-label ranking → 42% (-6%)

## Analysis
Both candidates regressed significantly. BM25 scoring has now been tried in three forms (tfidf_retrieval iter 4 at 34%, bm25_hybrid iter 16 at 40%, coverage_trunc_bm25 at 42%) and consistently underperforms character bigram Jaccard. The IDF weighting that should help in theory likely hurts because Chinese legal texts share domain-specific vocabulary that IDF downweights — but those shared terms carry classification signal.

Truncation to 200 chars (coverage_trunc_bm25) performed slightly better than full BM25, suggesting that fitting more examples with shorter text can partially compensate for worse retrieval, but not enough to overcome BM25's weaknesses.

## Takeaway
Bigram Jaccard is the right similarity metric for this domain. Future work should vary mechanisms AROUND the proven retrieval, not replace it. The 48% frontier (cot_exemplar_memory) has held for 5 iterations — the +2% over hybrid_retrieval comes purely from prompt instruction wording, not from any CoT mechanism (0 reasoning entries in offline mode).
