Starting iteration 13. Let me read all state files first.Let me check existing reports and read the top-performing systems' code.Let me check the iteration 12 report and look at training logs to understand prediction patterns.Need to write the iteration 12 report. Let me also look at training traces to analyze prediction errors.Now let me examine the memory system interface and some recent system implementations for reference.Now I have a clear picture. Let me analyze the evolution state:

**Frontier**: 52% (error_driven_resynthesize, universal_synth_guide)  
**Key working mechanisms**: BM25 + LLM-synthesized guide + self-test confusion + contrastive synthesis  
**12 iterations**: Guide-level modifications (ordering, clustering, iterative refinement) exhausted at 48%. Need fundamentally different mechanisms.

Let me prototype 3 novel candidates.63/200 multi-label cases is significant (31.5%). Let me prototype the core mechanisms.Good data analysis. 63/200 multi-label cases (31.5%) is a major finding. Let me prototype the multi-label co-occurrence approach and the boundary retrieval approach.Good prototyping results. Now I'll implement all 3 candidates. Let me start with the implementations.

**Candidate 1: `decision_rule_guide`** - Decision rules for confused pairs instead of descriptions
**Candidate 2: `multi_label_aware_guide`** - Co-occurrence modeling + multi-label prompt emphasis  
**Candidate 3: `boundary_exemplar_guide`** - TF-IDF nearest-neighbor boundary examples + guideNow I'll implement all three systems in parallel.Now let me validate all three imports.All three imports validated. Now let me do the self-critique — re-read each file and verify the mechanisms are genuinely novel.I found a bug in the decision_rule_guide — operator precedence issue. Let me fix it.Now let me re-validate the imports after the fix and write the pending_eval.json.All validated. Now write pending_eval.json.CANDIDATES: decision_rule_guide, multi_label_aware_guide, boundary_exemplar_guide

**Iteration 13 summary:**

- **Frontier**: 52% (universal_synth_guide, error_driven_resynthesize)
- **Report written**: iteration_12.md (all 3 systems scored 48%, guide-level modifications exhausted)

**3 new candidates:**

1. **decision_rule_guide** (exploitation) — Replaces contrastive descriptions with structured IF/THEN decision rules for confused label pairs. Rules go in a separate section before the guide, giving the LLM prescriptive decision procedures instead of passive descriptions.

2. **multi_label_aware_guide** (exploration) — Addresses the multi-label blind spot (31.5% of cases have 2+ charges). Tracks label co-occurrence, adds inline annotations showing common charge combinations, and restructures the prompt to emphasize multi-label prediction.

3. **boundary_exemplar_guide** (exploration) — After BM25 retrieval, computes TF-IDF label centroids to find nearest-neighbor labels for the top candidates, then injects boundary examples from those neighbor labels with explicit annotations. Shows the LLM cases near decision boundaries.