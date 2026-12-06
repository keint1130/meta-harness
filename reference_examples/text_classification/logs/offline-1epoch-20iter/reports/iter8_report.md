# Iteration 8 Report

## Candidates
- **centroid_retrieval** (exploitation): Label-level centroid ranking for retrieval.
- **label_grouped** (exploration): Organize examples under category headers.

## Results
- centroid_retrieval: 49.1% (+0.0) — tied frontier. USPTO 23.3%, S2D 84%, LawBench 40%.
- label_grouped: 44.4% (-4.7) — regressed badly. USPTO 13.3%, S2D 84%, LawBench 36%.

## Analysis
centroid_retrieval matched focused_similarity on LawBench (40%) and USPTO (23.3%) but
lost 4% on S2D (84% vs 88%). The centroid-level ranking didn't improve retrieval quality
over example-level TF-IDF, likely because averaging vectors washes out discriminative
detail.

label_grouped's category-header format hurt badly — especially on USPTO (13.3%, down
from 23.3%). Grouping by label wastes context when labels have only 1 example each
(USPTO=50 labels/50 examples, LawBench=143 labels/200 examples).

## Takeaway
Reorganizing prompt format (taxonomy, grouping, headers) consistently hurts. The flat
Q/A format is robust. Improvement must come from better retrieval or richer features,
not prompt restructuring. The 49.1% plateau has held for 6 consecutive iterations —
need a fundamentally different retrieval mechanism to break it.
