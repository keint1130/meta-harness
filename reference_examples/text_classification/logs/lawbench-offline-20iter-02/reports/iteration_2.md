# Iteration 2 Report

## Systems tested
- **mmr_diversity_retriever** (48%, +0.0): MMR retrieval with lambda=0.5 balancing relevance + diversity
- **compressed_label_reference** (38%, -10.0): Two-section prompt with compressed snippets for all 143 labels + detailed similar examples
- **contrastive_error_memory** (40%, -8.0): Stored prediction errors as contrastive pairs, retrieved as warnings

## Key findings
- MMR tied the frontier at 48% — diversity helps but the gain over pure Jaccard (46%) is marginal (+2pp).
- compressed_label_reference regressed badly (38%). Showing all 143 labels as snippets consumed 65% of the token budget, leaving only ~10k chars for detailed examples. The model needs full examples more than a label catalog.
- contrastive_error_memory (40%) hurt performance. The contrastive warnings consumed 25% of the example budget. With only 200 train examples, there aren't enough errors to build useful disambiguation patterns, and the warning format adds noise.

## Why MMR worked best
It preserves the proven decomposed-charge prompt structure while ensuring the selected examples cover more distinct labels. With 107 singleton labels, every unique example matters.

## Takeaways for iteration 3
- Jaccard/MMR retrieval treats all terms equally — IDF weighting could improve discriminative term matching.
- All current systems do input-to-input similarity. Matching against label names (charge descriptions) could be more direct.
- Token budget allocation matters: systems that take budget away from examples (compressed_ref, contrastive) consistently regress.
- The prompt template from decomposed_charge is proven — keep it, innovate on retrieval.
