Starting iteration 11. Let me read all state files first.Iteration 10 report is missing. Let me read the top systems and training logs to understand the patterns.Now let me look at the val prediction traces to understand the error patterns.Let me read the iteration 10 report is missing and some recent systems for context.Now let me also check the two_pass_classify and the memory_system base class for the interface.Good, I have all the context I need. Let me write the missing iteration 10 report, then design and implement two new systems.

**Step 0: Write iteration 10 report****Step 1: Analysis complete.** Key findings:
- Frontier: hybrid_retrieval and error_boosted_retrieval at 46%
- 10 iterations explored: selection algorithms (C) heavily, prompt template (A), memory content (B), learning triggers (E), LLM-in-learning (F)
- Parameter variants and retrieval metric changes consistently regress
- Multi-call approaches: two_pass (44%), ensemble (40%) — both worse than single-call
- What works: hybrid coverage+similarity selection with bigram Jaccard

**Hypotheses for iteration 11:**

1. **Exploitation (`self_verify_predict`):** Predict-then-verify architecture. The key difference from two_pass_classify: instead of narrowing candidates first, we PREDICT first, then verify with targeted evidence comparing the prediction against confusable alternatives. Axis: A (prompt architecture).

2. **Exploration (`cot_exemplar_memory`):** Capture chain-of-thought reasoning from correct training predictions and include reasoning chains in few-shot examples (`Q→Reasoning→A` instead of `Q→A`). This enriches memory content fundamentally — the model sees WHY each charge was assigned, not just WHAT was assigned. Axis: B (memory content).

**Step 2: Prototyping** — Let me test the core mechanisms.Label-name similarity correctly finds confusable charges (诈骗 → 合同诈骗, 信用卡诈骗; 伪造...印章 → 伪造...印章). Verification prompt is compact (~12% of main prompt). Now let me prototype the CoT exemplar mechanism.Both prototypes validate the mechanisms. Now implementing the two candidates.

**Step 3: Implementation**Now implementing the exploration candidate — CoT exemplar memory.Now let me self-critique both implementations and validate imports.Both import cleanly. Let me do the self-critique by re-reading both implementations.Self-critique found one issue: non-deterministic set ordering in `self_verify_predict` at line 187. Fixing it.Now let me clean up the prototype files and write pending_eval.json.**Step 4: Write pending_eval.json**CANDIDATES: self_verify_predict, cot_exemplar_memory

**Summary:**

- **Iteration 10 report written** (rrf_retrieval regressed to 38% due to noisy label-name signal; query_first_prompt tied at 44%)

- **self_verify_predict** (exploitation, axis A): Two-call architecture. First call is identical to hybrid_retrieval (frontier at 46%). Second call verifies the prediction by comparing the case against examples of the predicted charge AND its 3 most name-similar alternative charges. Different from two_pass (narrow-then-classify) and ensemble (independent votes) — this is predict-then-verify with targeted contrastive evidence.

- **cot_exemplar_memory** (exploration, axis B): Enriches memory content by capturing chain-of-thought reasoning from correct training predictions. Coverage-phase examples stay in standard Q→A format; similarity-phase examples use Q→Reasoning→A format. Gracefully degrades — if CoT format doesn't fit the budget, falls back to standard format. This changes what the model SEES in examples, not how examples are selected.