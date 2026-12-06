# Iteration 14 Report

## Candidates
1. **relevance_window_coverage** (exploitation): 50.2% avg (-3.4 from frontier 53.6%)
2. **label_roster_bm25** (exploration): 42.4% avg (-11.2 from frontier)

## Per-dataset breakdown
| System | USPTO | S2D | LawBench |
|--------|-------|-----|----------|
| coverage_bm25 (frontier) | 26.7 | 88.0 | 46.0 |
| relevance_window_coverage | 26.7 | 88.0 | 36.0 |
| label_roster_bm25 | 3.3 | 88.0 | 36.0 |

## Analysis
- **relevance_window_coverage** hurt LawBench badly (-10 points). The sliding window approach selects query-relevant chunks, but the document openings that sentence-boundary truncation preserves apparently contain the most classification-relevant content (case type, domain indicators). Optimizing for query term overlap surfaces procedural overlap instead.
- **label_roster_bm25** catastrophically failed on USPTO (3.3%) and regressed on LawBench (36%). Showing bare label names without examples provides insufficient signal — the LLM needs actual example content to make classification decisions, not just a label vocabulary list.

## Takeaway
Don't mess with coverage_bm25's truncation approach — first-300-chars works because classification-relevant content appears early in documents. Focus on improving retrieval quality or learning mechanism instead.
