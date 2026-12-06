# Iteration 18 Report

## Candidates
1. **reasoning_enriched_synthesis** (44%, -8%) — Extracted LLM reasoning alongside top-3 predictions during self-test, fed confusion reasons into synthesis prompts.
2. **multi_neighbor_synthesis** (44%, -8%) — Synthesized descriptions against ALL confusion neighbors simultaneously instead of just the single most-confused.
3. **disjoint_refinement_guide** (46%, -6%) — Two-phase learning with disjoint samples: bare top-3 test → initial synthesis, guided top-3 test on different samples → re-synthesis of persistent confusions.

## Results
All three regressed from the 52% frontier. No candidate came close to matching.

## Analysis
- **Reasoning extraction backfired:** Adding reasoning traces to the synthesis prompt made descriptions longer and more verbose without adding discriminative value. The extra LLM output in self-test was noisy.
- **Multi-neighbor diluted focus:** Synthesizing against 8 neighbors simultaneously produced vague, hedged descriptions. Pairwise synthesis with the SINGLE worst confuser gives more focused, actionable descriptions.
- **Disjoint refinement couldn't overcome base degradation:** Splitting training samples into two disjoint sets reduced the quality of both phases. The initial synthesis from half the samples was weaker, and the refinement pass couldn't recover.

## Takeaway
Increasing synthesis complexity (more reasoning, more neighbors, more phases) consistently regresses. The 52% frontier's simple recipe — one self-test pass, one pairwise contrastive synthesis — is robust. Future work should explore fundamentally different architectures: guide sizing/compression, inline annotation formats, or example-level enrichment rather than synthesis pipeline modifications.
