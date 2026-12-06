I'll start by reading the state files to understand what's been tried and what's working.I need to write the missing iter14 report first, then analyze traces. Let me read the top systems and logs in parallel.Let me check the per-dataset val results and look at traces to understand error patterns.Let me look at error patterns in the logs and also check what other frontier systems achieve per-dataset.Now I'll write the missing iter14 report and then read more traces for analysis.Now let me analyze more carefully. I need to understand what makes the per-label representative selection good or bad. Let me prototype my two candidate mechanisms.

**Iteration 15 Analysis:**

Current frontier: coverage_bm25 at 53.6% (USPTO=26.7%, S2D=88.0%, LawBench=46.0%)

Key observations:
- S2D saturated at 88% across many systems (dense regime, Jaccard+diversity)
- Main opportunity: LawBench (46%) and USPTO (26.7%) — both sparse regime
- LawBench: 143 labels, 200 examples. Coverage truncation was the breakthrough (+6 over previous best)
- USPTO: 50 labels, 50 examples. Extreme sparsity, little variation across systems
- Recent iterations (12-14) tried prompt restructuring and alternative truncation — both regressed
- Axes used last 3 iters: A, A, C, C, D, F — need to try different axes

**Hypothesis 1 (Exploitation):** Query expansion via pseudo-relevance feedback will improve BM25 retrieval quality by enriching the query with domain terms from top-3 matches, producing better per-label representatives.

**Hypothesis 2 (Exploration):** Nearest-neighbor boundary detection during learning, injecting disambiguation notes into prompts for queries near known label boundaries, will reduce confusion errors.

Let me prototype both mechanisms.Query expansion hurts on LawBench — the expansion terms add noise in the sparse regime. Let me prototype RRF fusion and also the boundary detection.RRF doesn't improve over pure BM25 — the signals are too correlated. Let me try a different approach. Let me prototype boundary detection and also a structured reasoning prompt.Boundary detection shows 186/200 examples are boundary cases — too noisy to be useful with 143 labels. Let me pivot and prototype two different mechanisms: character n-gram retrieval and structured reasoning.Retrieval improvements (RRF, n-grams, query expansion) all show no gain — the bottleneck is data sparsity, not retrieval quality. I'll focus on two genuinely novel mechanisms: structured reasoning prompt and self-calibration learning.

Let me prototype the calibration mechanism.Good data — the calibration shows over-predicted label patterns are real, even with a crude NN proxy. The LLM's actual predictions during training would be more meaningful. Let me now implement both candidates.Now I'll implement both systems. Starting with the exploitation candidate.Now I'll implement `stepwise_coverage`. The key change is the sparse-regime prompt — it forces the model to enumerate candidate labels and compare before choosing.Now let me implement the exploration candidate: `calibrated_coverage` — uses training prediction feedback to inject calibration warnings.Now let me validate both imports and do a self-critique.Both import successfully. Now let me do the mandatory self-critique by re-reading and verifying each system introduces a genuinely novel mechanism.Self-critique passed:

**stepwise_coverage**: The ONLY change vs coverage_bm25 is the sparse-regime prompt template — it forces structured multi-step reasoning (enumerate candidates → compare → choose) instead of open-ended reasoning. No prior system changed reasoning structure. All prior prompt changes altered example layout or added info. This is genuinely novel.

**calibrated_coverage**: Changes the learning mechanism by tracking the model's own prediction bias during training (over-predicted labels, correction pairs) and injecting calibration warnings. Different from confusion_aware (which tracked symmetric label-pair confusion and changed retrieval) — this tracks asymmetric prediction bias and only changes the prompt. Uses `prediction` and `was_correct` from batch_results, which no coverage-based system has done before.

Now let me write the pending_eval.json.CANDIDATES: stepwise_coverage, calibrated_coverage

**Summary:**

- **Wrote iter14 report** — both candidates regressed; sliding window truncation hurt LawBench (-10pts), label roster approach catastrophically failed on USPTO
- **Analyzed frontier** — coverage_bm25 leads at 53.6% (USPTO=26.7%, S2D=88%, LawBench=46%). S2D is saturated; opportunity is in sparse regime (LawBench, USPTO)
- **Prototyped and rejected** query expansion (adds noise), RRF fusion (no gain over BM25), and character n-grams (no improvement) — retrieval quality is bottlenecked by data sparsity, not scoring method
- **Implemented two novel mechanisms:**
  1. **stepwise_coverage** (exploitation, axis A): Structured CoT prompt forcing candidate enumeration and comparison before final choice — targets the model's tendency to pick the first plausible label in 100+ example contexts
  2. **calibrated_coverage** (exploration, axis E): Self-calibration from training prediction errors — tracks over-predicted labels and injects targeted warnings, using `prediction`/`was_correct` fields that no coverage-based system has leveraged