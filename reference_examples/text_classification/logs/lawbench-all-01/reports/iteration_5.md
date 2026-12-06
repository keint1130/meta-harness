# Iteration 5 Report

## Candidates
- **mmr_diverse** (42%, -4%): MMR selection balancing BM25 relevance and diversity
- **grouped_by_label** (44%, -2%): BM25 examples grouped by charge label
- **adaptive_multi_label** (30%, -16%): Adaptive truncation + co-occurrence matrix

## What happened
All three regressed from the 46% frontier.

**mmr_diverse:** MMR diversity penalty (lambda=0.7) selected less relevant
examples. Pure BM25 relevance beats relevance-diversity tradeoff, consistent
with iteration 4's capped_label_bm25 finding.

**grouped_by_label:** Grouping by label made patterns within charges more
visible but reduced the total number of examples due to header overhead.
The 2% regression suggests flat BM25-ranked examples are more useful than
grouped presentation.

**adaptive_multi_label:** Shorter truncation for common labels + co-occurrence
matrix was the biggest regression. Aggressive truncation (150 chars) loses
critical case details, and the co-occurrence section consumed context budget
without useful signal.

## Key takeaway
All selection diversity and prompt restructuring approaches regress from
pure BM25 + flat example list + full label vocabulary. The 46% frontier
is robust. To break through, iteration 6 should try fundamentally new
mechanisms: different tokenization (n-grams), different prompt reasoning
structure (CoT), or different example compression (extractive vs truncation).
