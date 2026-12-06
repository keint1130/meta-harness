# Iteration 7 Report

## Candidates
- **knn_discriminative** (exploitation): Adaptive discriminative prompt when KNN neighbors agree on candidates
- **focused_similarity** (exploration): Pure TF-IDF similarity, no diversity pass, reverse ordering, label hint

## Results
Both tied the frontier at 49.1% avg (+0.0).

| System | USPTO | S2D | LawBench | Avg |
|--------|-------|-----|----------|-----|
| knn_discriminative | 23.3 | 86.0 | 38.0 | 49.1 |
| focused_similarity | 23.3 | 84.0 | 40.0 | 49.1 |

## Analysis
- focused_similarity achieved the new LawBench frontier (40%) by using pure similarity with per-label cap of 3, sacrificing S2D (84% vs 88% frontier).
- knn_discriminative matched existing scores. Discriminative prompting didn't measurably help — likely because the agreement threshold is too conservative.
- The 49.1% avg ceiling persists across 6 systems now. Breaking it requires improving one dataset without hurting others.

## Takeaway
Different tradeoffs in S2D vs LawBench all converge to 49.1% avg. Future candidates should target LawBench (most room) or USPTO (stuck at 23.3%) with novel retrieval mechanisms rather than prompt variations.
