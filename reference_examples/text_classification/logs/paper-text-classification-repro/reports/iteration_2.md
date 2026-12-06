# Iteration 2 Report

## Systems tested
- **knn_retrieval_memory** (exploitation): BM25-style similarity retrieval for example selection
- **label_catalog_memory** (exploration): Label catalog in prompt + diversity-first example selection

## Per-dataset results (accuracy %)
| System | USPTO | Symptom2Disease | LawBench | Avg |
|--------|-------|-----------------|----------|-----|
| fewshot_all (baseline) | 20.0 | 80.0 | 28.0 | 42.7 |
| knn_retrieval_memory | **26.7** | **86.0** | 24.0 | 45.6 (±0.0) |
| label_catalog_memory | 20.0 | 74.0 | **32.0** | 42.0 (-3.6) |

## Analysis
- **knn_retrieval_memory**: BM25 retrieval boosted USPTO (+6.7) and Symptom2Disease (+6.0) by selecting textually similar examples. LawBench regressed (-4) because similar inputs don't help when the failure mode is wrong label names, not wrong reasoning. Overall tied baseline.
- **label_catalog_memory**: Catalog of exact label names helped LawBench (+4) as predicted. But diversity-first selection hurt Symptom2Disease (-6), likely because with only 22 labels, ensuring one example per label wastes budget vs. BM25 which picks the most relevant ones. USPTO unchanged.

## Takeaway
BM25 retrieval and label catalog each solve different problems. BM25 helps where input similarity predicts output (USPTO, Symptom2Disease). Label catalog helps where exact-match label vocabulary is the bottleneck (LawBench). Combining both mechanisms in one system is the obvious next step. Also, LawBench errors show systematic near-misses: model adds "罪" suffix or uses abbreviated crime names — post-prediction normalization could help.
