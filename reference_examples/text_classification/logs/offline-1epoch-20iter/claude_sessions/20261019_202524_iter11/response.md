Starting iteration 11. Let me read the state files first.Let me check for existing reports and read the top-performing systems' code and log traces.Missing report for iteration 10. Let me read some log traces and the top-performing systems' code to understand current performance patterns.Let me read some log traces to understand error patterns, especially for LawBench and USPTO.Let me read the base systems I plan to build on and understand what mechanisms failed.Let me also read the ensemble_predict and the base memory_system interface.Let me read taxonomy_similarity to understand why the taxonomy approach failed.Good analysis complete. Now I have a thorough picture. Let me proceed through all steps.

**Step 0:** Write the missing iteration 10 report.**Step 1 & 2: Analysis and Prototyping.**

Key findings from analysis:
- Frontier is metric_router at 50.4% (23.3% USPTO + 88% S2D + 40% LawBench)
- USPTO: 50 labels, 50 examples (1:1), chemical reactions — ceiling at 23.3%
- LawBench: 143 labels, 200 examples (1.4:1), Chinese legal — ceiling at 40%
- S2D: ~24 labels, 200 examples (8.3:1) — already at 88%
- Axes heavily explored: C (selection, every iter), A (prompt, 5 iters). Underexplored: E (learning trigger), F (LLM in learning)

**Hypotheses:**
1. **Exploitation (axis A): verify_predict** — A second sequential verification call in sparse regimes, where the LLM checks its initial prediction against the nearest neighbors, will improve accuracy by catching hasty first-pass errors.
2. **Exploration (axis C): graph_retrieval** — Building a similarity graph over training examples and using spreading activation for retrieval will improve accuracy by finding transitively-relevant examples that direct similarity misses, especially for labels with very few training examples.

Let me prototype both mechanisms.The verification prototype shows limited upside on LawBench (only 31% label recall @5). Let me test the n-gram approach as an alternative and the graph-based spreading activation.N-grams are worse than words for LawBench — dropping that idea. Let me fix and run the graph prototype.Both n-grams and graph spreading activation HURT retrieval quality. Let me read difficulty_aware and think about better directions.Let me check example lengths to understand if sliding window retrieval makes sense.LawBench has high variance (30 to 9784 chars). Let me prototype sliding window retrieval — long examples could benefit from window-based matching.Sliding window also doesn't improve retrieval. The bottleneck isn't retrieval quality — it's how the LLM uses the examples. Let me clean up prototype files and move to implementation.Prototyping summary:
- N-gram retrieval: worse (-9.5% @1 recall on LawBench)
- Graph spreading: uniformly worse across all parameters
- Sliding window: slightly worse, max window too noisy
- **Key insight: Full-doc TF-IDF is near-optimal for retrieval. The ceiling is in the LLM's reasoning, not retrieval quality.**

**Final hypotheses:**

1. **Exploitation (axis A): `candidate_rerank`** — Present top neighbor labels as explicit ranked candidates and ask the model to RANK them rather than classify freely. Ranking is a fundamentally different cognitive task than generation: it forces comparative reasoning across candidates rather than single-shot classification.

2. **Exploration (axis C): `bm25_retrieval`** — Replace TF-IDF cosine with BM25 scoring. BM25 uses term-frequency counts (not just presence), asymmetric query-document scoring, term saturation, and average-document-length normalization — all absent from the current set-based TF-IDF cosine.

**Step 3: Implement.** Starting with both candidates in parallel.Now let me implement candidate_rerank with the new prompt architecture.Now implement bm25_retrieval with the genuinely different BM25 scoring mechanism.Now validate both imports.Both import cleanly. Now self-critique: let me re-read both files and verify they're genuinely novel mechanisms, not parameter variants.Both candidates confirmed NOVEL. Now write the pending_eval.json.Iteration 11 complete.

**Summary:**
- Wrote missing report for iteration 10 (metric_router tied frontier at 50.4%; ensemble_predict regressed)
- Prototyped 4 mechanisms (n-grams, graph spreading activation, sliding window, verification) — all failed to improve retrieval recall, confirming the bottleneck is LLM reasoning, not retrieval quality
- Implemented 2 genuinely novel candidates:
  - **candidate_rerank** (exploitation, axis A): Changes sparse-regime prompt from passive label hints to explicit ranked candidates with comparison-framing, forcing the LLM to reason comparatively
  - **bm25_retrieval** (exploration, axis C): Replaces TF-IDF cosine with BM25 scoring — tracks term frequency (Counter vs set), applies term saturation (k1), and normalizes by document length (b) — algorithmic changes relevant to LawBench's 300x length variance

CANDIDATES: candidate_rerank, bm25_retrieval