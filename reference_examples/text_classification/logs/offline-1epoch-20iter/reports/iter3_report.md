# Iteration 3 Report

## Candidates
- **taxonomy_similarity** (exploitation): Explicit label taxonomy + pure similarity retrieval. Avg 43.8% (-5.3).
- **mmr_retrieval** (exploration): Maximal Marginal Relevance selection. Avg 46.2% (-2.9).

## Per-dataset breakdown
| Dataset | taxonomy_sim | mmr | sim_retrieval | fewshot_all |
|---------|-------------|-----|---------------|-------------|
| USPTO | 13.3% | 16.7% | 23.3% | 20.0% |
| Symptom2Disease | 86.0% | 84.0% | 88.0% | 80.0% |
| LawBench | 32.0% | 38.0% | 36.0% | 28.0% |

## Analysis
- **taxonomy_similarity** regressed on all datasets. The label taxonomy section consumed ~2-3k context chars (LawBench has 143 labels). Removing the diversity pass hurt label coverage. The "classify into a category" framing was worse than "follow patterns" for USPTO (generation task). Net: label enumeration is harmful when labels are numerous or inapplicable.
- **mmr_retrieval** hurt Symptom2Disease (-4) and USPTO (-6.7) but improved LawBench (+2). The diversity penalty reduced relevance for tasks where the most similar examples are the most informative. LawBench benefited slightly because MMR surfaced examples from more crime categories, compensating for the 143-label coverage problem.
- Both systems used identical Jaccard tokenization — changing selection strategy alone isn't enough.

## Takeaway
Prompt format changes (taxonomy) and diversity-based selection (MMR) degrade accuracy vs pure similarity retrieval. The frontier is stuck at 49.1%. Next: try fundamentally different similarity metrics (TF-IDF) or prediction architectures (label space narrowing via KNN voting rather than LLM calls).
