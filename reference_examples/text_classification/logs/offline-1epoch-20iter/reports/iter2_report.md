# Iteration 2 Report

## Candidates
- **similarity_retrieval** (exploitation): Jaccard-based nearest-neighbor retrieval + label diversity pass. Avg 49.1% (+0.0 vs frontier).
- **two_stage_classifier** (exploration): Hierarchical label narrowing then focused classification. Avg 43.3% (-5.8).

## Per-dataset breakdown
| Dataset | sim_retrieval | two_stage | fewshot_all | no_memory |
|---------|--------------|-----------|-------------|-----------|
| USPTO | 23.3% | 10.0% | 20.0% | 16.7% |
| Symptom2Disease | 88.0% | 82.0% | 80.0% | 62.0% |
| LawBench | 36.0% | 38.0% | 28.0% | 4.0% |

## Analysis
- **similarity_retrieval** improved every dataset vs fewshot_all: USPTO +3.3, Symptom2Disease +8.0, LawBench +8.0. Jaccard retrieval is the dominant mechanism — showing relevant examples beats random sampling.
- **two_stage_classifier** improved over fewshot_all on Symptom2Disease (+2.0) and LawBench (+10.0), but regressed sharply on USPTO (-10.0). Stage-1 narrowing can filter out the correct label, and the extra LLM call did not outperform direct similarity retrieval overall.
- Symptom2Disease jumped from 80% to 88% with similarity retrieval — strong signal that content-aware selection matters most for medical symptoms.

## Takeaway
Similarity retrieval is clearly the best mechanism. Next steps: improve retrieval quality beyond Jaccard (TF-IDF, n-gram overlap), or enhance prompt structure while keeping similarity-based selection. Two-stage helps some high-cardinality tasks but is too unstable across domains.
