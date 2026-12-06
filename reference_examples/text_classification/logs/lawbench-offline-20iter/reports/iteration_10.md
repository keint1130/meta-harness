# Iteration 10 Report

## Candidates

### rrf_retrieval (exploitation) — 38% (-8%)
Replaced Phase 2 top-k bigram similarity with Reciprocal Rank Fusion of text bigram similarity and label-name character overlap.

**Why it regressed:** Label-name character overlap is not a useful retrieval signal. Chinese charge names share many characters (e.g., 盗窃 vs 抢劫 share no chars, but 伪造... variants share many). Fusing a noisy signal with a decent one dragged down performance. This joins tfidf_retrieval (34%) as further evidence that modifying the similarity metric hurts — character bigram Jaccard is simple but surprisingly hard to beat.

### query_first_prompt (exploration) — 44% (-2%)
Placed the query before examples so the model reads examples with the classification target in mind.

**Why it regressed slightly:** The LLM likely processes the full context regardless of order. Putting the query first may have slightly confused the example parsing. Combined with similarity-ascending ordering (most relevant examples near the instructions/bottom), the signal was mixed.

## Takeaway
Retrieval signal changes (tfidf, rrf) consistently regress. Prompt ordering changes provide marginal or negative value. The next breakthrough likely requires a fundamentally different mechanism — either multi-call architectures or richer memory content — rather than tweaking the single-call selection or prompt template.
