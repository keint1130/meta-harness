# Iteration 5 Report

## Candidates
- **diversity_similarity** (exploitation): 44.0% (-2.0 from frontier)
- **adaptive_context** (exploration): 40.0% (-6.0 from frontier)

## What changed
- `diversity_similarity`: Replaced hybrid_retrieval's two-phase (coverage then similarity) with unified greedy scoring: score = similarity + 0.05 * new_labels_covered. No budget split.
- `adaptive_context`: Split prompt into "Reference cases" (coverage + backfill, 65%) and "Closely related cases" (top-12 by similarity, 35%). Similarity-ascending order to place most relevant near query.

## Analysis
- diversity_similarity regressed 2% because the 0.05 diversity bonus was too small relative to similarity scores — high-similarity examples always won, undermining label coverage. The unified approach lost the explicit coverage guarantee that makes hybrid_retrieval work.
- adaptive_context regressed 6%. The 35% budget for "relevant" examples (capped at 12) wasted context on only moderately similar examples. The sectioned format ("Reference" vs "Closely related") added cognitive overhead without benefit — the model doesn't distinguish sections meaningfully.

## Takeaway
- Explicit budget splits (coverage-first) consistently outperform unified scoring that blends relevance and diversity.
- Prompt sectioning (Reference vs Relevant) doesn't help and can hurt by fragmenting the model's attention.
- The 46% ceiling persists across 5 iterations of selection algorithm tweaks. Next iteration should change *what* goes into examples (formatting/compression) or *how many times* the model is queried (architecture).
