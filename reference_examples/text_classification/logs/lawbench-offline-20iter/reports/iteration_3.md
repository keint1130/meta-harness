# Iteration 3 Report

## Candidates
- **confusion_contrastive** (exploitation): 46.0% (+0.0) — tied frontier
- **dense_sparse_memory** (exploration): 44.0% (-2.0) — slight regression

## What changed
- `confusion_contrastive`: Added confusion matrix tracking. Three-phase retrieval: coverage (50%), contrastive pairs from confused labels (30%), similarity backfill (20%).
- `dense_sparse_memory`: Two-layer architecture: dense layer with 50-char excerpts per label + sparse layer of similarity-selected full examples.

## Analysis
- confusion_contrastive tied hybrid_retrieval (46%). With batch_size=1 offline, confusion signal is sparse — 80 labels appear only once, so error patterns don't accumulate enough during training. The contrastive budget (30%) was effectively random for most labels.
- dense_sparse_memory regressed to 44%. Truncating Chinese examples to 50 chars destroys meaning. The dense layer consumed ~8.5K chars but provided less value than full examples would have in that budget.
- Both systems used ~30K chars. The plateau at 46% across 3 iterations suggests diminishing returns from retrieval refinement alone.

## Takeaway
Selection algorithm improvements (coverage → similarity → contrastive) have plateaued at 46%. Breakthroughs likely need: (1) LLM usage during learning to synthesize knowledge beyond raw examples, (2) better text similarity than char bigrams.
