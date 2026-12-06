# Iteration 9 Report

## Candidates
- **ilf_retrieval** (exploitation): IDF*ILF weighting to upweight label-discriminative terms
- **adaptive_coverage** (exploration): Switch strategy based on label density

## Results
- ilf_retrieval: 45.3% (-3.8) — USPTO 20%, S2D 84%, LawBench 32%
- adaptive_coverage: 46.7% (-2.4) — USPTO 20%, S2D 88%, LawBench 32%

## Analysis
**ilf_retrieval** regressed because ILF over-weighted rare terms concentrated in
few labels, distorting retrieval rankings. LawBench dropped from 38→32% and
S2D from 88→84% vs the Jaccard baseline.

**adaptive_coverage** correctly routed S2D to the dense/truncated path (88%),
but the sparse branch used ILF weighting instead of standard TF-IDF, causing
LawBench to regress (32% vs focused_similarity's 40%). USPTO also dropped
from 23.3→20% under both ILF variants.

## Takeaway
ILF weighting is a failed mechanism — don't revisit. The adaptive routing
concept in adaptive_coverage is sound but was undermined by using ILF in the
sparse branch. A router using proven per-dataset algorithms could work.
