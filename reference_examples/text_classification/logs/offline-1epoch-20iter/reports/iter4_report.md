# Iteration 4 Report

## Candidates
- **tfidf_retrieval** (exploitation): TF-IDF cosine similarity instead of Jaccard. Avg 49.1% (+0.0).
- **compact_retrieval** (exploration): Truncate examples to 200 chars in prompt. Avg 48.4% (-0.7).

## Per-dataset breakdown
| Dataset | tfidf | compact | sim_retrieval (frontier) | fewshot_all |
|---------|-------|---------|--------------------------|-------------|
| USPTO | 23.3% | 23.3% | 23.3% | 20.0% |
| Symptom2Disease | 86.0% | 88.0% | 88.0% | 80.0% |
| LawBench | 38.0% | 34.0% | 36.0% | 28.0% |

## Analysis
- **tfidf_retrieval** tied overall but traded 2pp on Symptom2Disease (-2pp vs sim_retrieval) for 2pp on LawBench (+2pp). IDF weighting didn't differentiate enough from Jaccard on these corpora — most domain vocabulary has similar df distributions within each dataset.
- **compact_retrieval** matched Symptom2Disease (88%) but lost 2pp on LawBench (34% vs 36%). Truncation hurt LawBench where crime case details are crucial for distinguishing similar charges. Fitting more examples didn't compensate for losing discriminative text.
- USPTO remained frozen at 23.3% across all similarity-based systems — the 50 training examples and generation-style task limit retrieval-based gains.

## Takeaway
Similarity metric changes (Jaccard vs TF-IDF) produce negligible differences. Context compression via truncation hurts tasks needing full text. The frontier is stuck at 49.1% — next steps should target fundamentally different mechanisms: how examples are organized in the prompt, or using training-time signal (confusion patterns) to inform prediction-time behavior.
