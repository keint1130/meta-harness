Starting iteration 17. Let me read all state files first.Let me check for existing reports and read the top-performing systems' code.Need to write the iteration 16 report. Let me also check training logs for insight.Let me look at some val predictions to understand error patterns, and also read the base memory_system module.## Step 0: Write iteration 16 report## Step 1: Analysis

Analyzing 16 iterations of results. The frontier is at 52% with universal_synth_guide / error_driven_resynthesize / exclusion_aware_guide. All frontier systems share: self-test confusion detection (30 samples), enhanced contrastive synthesis for confused pairs, universal label synthesis, BM25 retrieval, flat guide+examples prompt.

Key patterns:
- Prompt restructuring always hurts (iterations 3, 5, 6, 9, 12, 13, 14, 16)
- Label filtering/restriction always hurts (iterations 4, 16)
- Multi-pass prediction is expensive and marginal (iterations 3, 7, 14)
- Parameter tuning (pool sizes, caps, thresholds) rarely helps
- The winning formula: better guide CONTENT + simple flat prompt + BM25 examples

**Three hypotheses for iteration 17:**

1. **Dense self-test confusion** (Axis E): Testing all 200 training examples (not 30) will produce a 6-7x denser confusion matrix, leading to more contrastive synthesis and 2-4% improvement. Cost: ~170 extra LLM calls (~3% of total).

2. **Label-discriminative BM25** (Axis C): Reweighting BM25 IDF by per-token label discriminativeness (tokens in fewer labels get boosted) will improve retrieval precision by shifting from "textual similarity" to "classification-relevant similarity."

3. **Synthetic contrastive cases** (Axis B): For each confused pair, synthesizing SHORT prototypical cases (not rules/warnings like exclusion_aware_guide, but actual case descriptions) will provide more grounded disambiguation than abstract text.

## Step 2: Prototype

Let me prototype the core mechanisms using real training data.Good. Only 14 confused pairs from 30 samples. Let me prototype the three mechanisms.Discriminative BM25 shows negligible difference. Let me try a different approach - inverse label frequency weighting to increase label diversity.Coverage-aware selection hurts hit rate while adding labels. BM25 top-K is indeed optimal for relevance. Let me prototype the dense self-test mechanism instead, and explore a completely different approach for candidate 3.Good - dense self-testing would find 4-5x more confused labels. Let me prototype a third idea: improved answer extraction via label index output.Let me prototype the top-3 self-test approach, which could extract richer confusion data from the same number of samples.Top-3 self-test produces 2.2x more confusion pairs from the same 30 samples, with zero additional LLM calls. Let me prototype the confusion-injected examples.Good, +1.5% retrieval improvement with dense confusion graph. Let me prototype one more approach: label-name-aware BM25 boosting.Strong result: label-name BM25 boosting improves retrieval from 64% to 69.5%. Now I have my three mechanisms validated through prototyping. Let me implement.

## Step 3: Implement

Three candidates:
1. **label_name_boost_guide** — BM25 with label-name overlap boosting (+5.5% retrieval)
2. **top3_selftest_guide** — Top-3 self-test for 2.2x richer confusion matrix
3. **confusion_aware_retrieval_guide** — Combines top-3 confusion + label-name boost + confusion-injected retrievalNow let me implement each candidate. Starting with label_name_boost_guide.Now I need to add the label-name boosting in the predict method. Let me modify the scoring in predict.Now implement top3_selftest_guide with the top-3 self-test mechanism.Now implement the third candidate — confusion_aware_retrieval_guide, combining top-3 confusion + label-name boost + confusion-injected retrieval.Now validate all three imports.All three import successfully. Let me do the self-critique step — re-read each file and verify genuinely novel mechanisms.Self-critique:
1. **label_name_boost_guide** - Novel retrieval mechanism (label-name character overlap boosting in BM25). The predict() logic is fundamentally different from the base: it computes character overlap between query and each example's label name, then applies a multiplicative boost. This is NOT a parameter variant — it adds a new scoring dimension.

2. **top3_selftest_guide** - Novel learning mechanism (top-3 extraction in self-test). The _self_test() method uses a completely different prompt (SELF_TEST_TOP3_PROMPT asking for top1/top2/top3) and extracts confusion data from ALL three slots with rank-based weighting. This is NOT a parameter variant — it changes what information is extracted per self-test sample.

3. **confusion_aware_retrieval_guide** - Combines top-3 self-test + label-name boost + confusion-injected retrieval. The predict() method has a new two-phase selection: initial BM25 (with label-name boost), then injection from confusion-neighbor labels. Three genuinely different mechanisms combined.

All three pass the self-critique. Now let me write pending_eval.json.

## Step 4: Write pending_eval.jsonCANDIDATES: label_name_boost_guide, top3_selftest_guide, confusion_aware_retrieval_guide

**Iteration 17 summary:**

All three candidates are validated through prototyping on real training data:

1. **label_name_boost_guide** (exploitation, axis C) — Boosts BM25 scores when query text shares characters with an example's label name. Prototyping showed +5.5% retrieval hit rate (64% → 69.5%). Chinese charge names naturally encode discriminative characters.

2. **top3_selftest_guide** (exploitation, axis E) — Self-test asks for top-3 guesses instead of top-1. Produces 2.2x more confusion pairs (103 vs 46) from the same 30 samples at zero additional LLM cost. Rank-weighted confusion scoring prioritizes top-1 errors.

3. **confusion_aware_retrieval_guide** (exploration, axis C+E) — Combines all three novel mechanisms: top-3 self-test + label-name BM25 boost + confusion-injected retrieval (inserts examples from confused-neighbor labels). Each mechanism validated independently; combined they address confusion detection sparsity, retrieval relevance, and boundary coverage.