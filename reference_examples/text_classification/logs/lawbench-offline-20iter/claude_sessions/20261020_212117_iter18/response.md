Starting iteration 18. Let me read all state files first.Let me check existing reports and read the top-performing systems' code.Let me check for missing reports (iteration 17) and read training logs for analysis.Let me read training logs for the frontier systems and the iteration 17 candidates to understand error patterns.Let me look at val predictions to understand error patterns, and read the memory state for the frontier system.Let me read the forced_reasoning_memory and hybrid_retrieval systems, and check what analytical_framework_prompt did wrong.Let me check how many reasoning entries forced_reasoning_memory actually generated, and understand the actual memory state.Now I have a clear picture. Let me write the missing iteration 17 report, then prototype my candidates.

**Step 0: Write iteration 17 report****Step 2: Prototype**

Let me prototype the label prototype ranking mechanism using real training data.Strong prototype recall: 92.6% at top-10 vs 51.9% for label name similarity. Let me verify this isn't biased toward common labels and test on held-out examples.The union-based prototypes have a size bias problem. Let me try average per-example similarity instead.Let me prototype the cluster-focused approach and test the recency ordering idea.All labels ended up in one cluster due to shared legal boilerplate. Let me try with a higher threshold and different approach.Good prototyping results. Now I have a clear picture. Let me implement the two candidates.

**Analysis summary:**
- Frontier at 48% (cot_exemplar_memory) — all 3 systems at 48% have 0 CoT entries, identical to hybrid_retrieval's ~46% base with random variance
- Prototype label ranking: 34.3% recall@10 (leave-one-out) — meaningful but noisy signal
- Label clustering: doesn't work (legal boilerplate makes all labels similar)
- Contrastive pairs: feasible (~12 pairs fit in budget vs ~22 individual examples)

**Hypotheses:**
1. **Exploitation: kNN label-boosted retrieval** — Use kNN voting to identify likely labels, then boost similarity phase examples from those labels. Different information channel than prior approaches.
2. **Exploration: contrastive pair retrieval** — Replace individual similarity examples with pairs of similar-text/different-label cases. Teaches discrimination rather than pattern matching.

**Step 3: Implement**Now let me implement the knn_label_boost_memory.Now implement the contrastive pair memory.Now validate both imports.Both import cleanly. Let me do the mandatory self-critique: re-read each file and verify they're genuinely novel mechanisms, not parameter variants.Self-critique shows both systems have genuinely novel mechanisms. But I need to fix a performance issue in contrastive_pair_memory — it rebuilds O(n²) contrastive partners on every `learn_from_batch` call (200 times in offline mode). Let me make it lazy.Also fix `set_state` and `get_context_length`:Re-validate imports after edits.**Step 4: Write pending_eval.json**CANDIDATES: knn_label_boost_memory, contrastive_pair_memory

**Summary:**

- **Iteration 17 report** written (stripped_unigram 46%, candidate_comparison 44% — retrieval scoring axis exhausted)
- **knn_label_boost_memory** (exploitation): Uses kNN voting over the 10 nearest examples to produce a similarity-weighted label prior, shown in the prompt as "Suggested charges." Phase 2 selection boosts examples whose labels match the kNN top predictions (2x for top-3, 1.5x for top-5). Novel mechanism: aggregate label-level signal from example similarities drives both prompt content and selection bias.
- **contrastive_pair_memory** (exploration): Pre-computes contrastive partners (most similar example with completely different labels) for every training example. Three-phase selection: coverage (50%), contrastive pairs (30%), individual similarity fill (20%). Pairs are formatted as "[Similar case A] → charge1 / [Similar case B — different charge] → charge2". Novel mechanism: structured contrastive learning without prediction feedback (works in offline mode, unlike confusion_contrastive).