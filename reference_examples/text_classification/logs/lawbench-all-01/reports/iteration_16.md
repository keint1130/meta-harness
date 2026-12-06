# Iteration 16 Report

## Candidates
1. **taxonomy_grouped_guide** (46%, -6%) — Organized 134 labels into ~12 LLM-generated legal categories with headers. Hypothesis: hierarchical navigation would reduce decision complexity.
2. **realistic_selftest_guide** (44%, -8%) — Self-tested with full prediction prompt (guide + BM25 examples) instead of minimal prompt. Hypothesis: would find persistent hard cases.
3. **candidate_focused_guide** (42%, -10%) — Dynamic per-query context with focused "key candidates" section for top-12 BM25-voted labels plus compact fallback list.

## Results
All three regressed from the 52% frontier. None changed the frontier.

## Analysis
- **Taxonomy grouping hurt:** Adding category headers consumed context without adding discriminative information. The LLM already handles flat label lists well; imposing structure added noise.
- **Realistic self-test backfired:** Testing with the full prompt found fewer confusion pairs (the guide already disambiguates most), but those "persistent" confusions proved no more actionable for synthesis. Net effect: sparser confusion matrix, worse contrastive coverage.
- **Candidate focusing hurt:** Restricting guide detail to 12 candidates removed useful context for the remaining 122 labels. Consistent with prior finding that label vocabulary restriction always hurts.

## Takeaway
Prompt restructuring (grouping, tiering, focusing) consistently underperforms the simple flat guide+examples architecture. The 52% frontier systems all use the same flat structure. Future iterations should avoid architectural reorganization and focus on improving guide CONTENT or retrieval QUALITY.
