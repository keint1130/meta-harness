# Iteration 11 Report

## Candidates
- **candidate_rerank** (exploitation): Ranking prompt with explicit candidate comparison. Avg 48.2% (-3.6)
- **bm25_retrieval** (exploration): BM25 scoring with term frequency and length normalization. Avg 51.8% (-0.0)

## Per-dataset results
| System | USPTO | S2D | LawBench | Avg |
|--------|-------|-----|----------|-----|
| bm25_retrieval | 23.3% | 88% | 44% | 51.8% |
| candidate_rerank | 16.7% | 88% | 40% | 48.2% |
| frontier (pre) | 23.3% | 88% | 40% | 50.4% |

## Analysis
- **bm25_retrieval** matched frontier on USPTO/S2D and improved LawBench from 40% to 44%. BM25's term frequency tracking and document length normalization outperformed TF-IDF cosine on Chinese legal text where document lengths range 30-9784 chars. Now the frontier leader.
- **candidate_rerank** regressed on USPTO (16.7% vs 23.3%). The ranking prompt format confused the model on ultra-sparse tasks where candidate labels are chemical SMILES strings. S2D and LawBench were unaffected.

## Takeaway
BM25 scoring is superior to TF-IDF cosine for variable-length documents. Ranking/comparison prompts hurt when labels are complex structured strings. Future work should focus on improving the ultra-sparse regime (USPTO: 1 ex/label, LawBench: 1.4 ex/label).
