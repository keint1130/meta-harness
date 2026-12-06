# Iteration 19 Report

## Candidates
- **label_first_coverage** (exploitation): Label-name BM25 ranking instead of example-level BM25
- **min_rank_fuse** (exploration): Min-rank fusion of label-name and example-level BM25

## Results
| System | S2D | LawBench | USPTO | Avg |
|--------|-----|----------|-------|-----|
| label_first_coverage | 88% | 36% | 16.7% | 46.9% (-6.7) |
| min_rank_fuse | 88% | 40% | 20% | 49.3% (-4.3) |
| Frontier | 88% | 46% | 26.7% | 53.6% |

## Analysis
Both systems regressed significantly. Label-name BM25 hurt LawBench (-10%) and USPTO (-10%).
Label names alone lack the textual richness needed for effective matching. Example-level
BM25 remains superior for retrieval ordering. Fusion recovered some accuracy but still
below baseline. Label-level signals are complementary at best, not a replacement.

## Takeaway
Label-name matching is a weak signal for retrieval ordering. Example-level BM25 is
robust. Future work should focus on improving what happens AFTER retrieval (prompt
structure, learning mechanisms) rather than alternative retrieval scoring.
