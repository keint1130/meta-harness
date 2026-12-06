Starting iteration 20. Let me read the state files first.I see reports exist for iterations 1-18 but not 19. Let me check the iteration 19 report and read the top-performing systems' code.Let me also read the other 52%-scoring systems and check recent logs for failure patterns.Let me check the log traces for the frontier system and read recent iteration reports.Let me check the val predictions to understand error patterns.Now I have a clear picture. Let me write the missing iteration 19 report, then move on to analysis and implementation.

**Step 0: Write iteration 19 report.****Step 1: Analysis.**

After 19 iterations and 57 candidates, the frontier is stuck at 52%. Key findings:

1. **All 57 systems used English prompts** for a Chinese legal classification task. This is a major untested variable.
2. **Guide descriptions are derived only from case data** — never from the LLM's parametric knowledge of Chinese criminal law.
3. **Self-test samples are chosen randomly** — a targeted selection of ambiguous cases could yield higher-quality confusion data.

My 3 hypotheses:
- **H1**: Chinese-language prompts eliminate code-switching and improve legal reasoning (axis A)
- **H2**: LLM's parametric legal knowledge produces more precise descriptions than case-snippet extraction (axis B+F)
- **H3**: Targeting self-test at BM25-ambiguous cases yields denser, more actionable confusion data (axis E)

**Step 2: Prototyping.** Let me prototype the core mechanisms.Good — 150/200 examples have 5/5 different-label neighbors, so BM25 ambiguity doesn't differentiate well. I'll pivot candidate 3. Let me prototype the Chinese prompt approach and the parametric knowledge approach.Chinese prompt saves 285 chars (room for ~1 more example). Multi-view self-test intersection would be too sparse with small samples. Let me refine candidate 3 and implement all three.

**Step 3: Implementing 3 candidates.**

My three candidates:
1. **`chinese_prompt_guide`** (axis A, exploitation) — All prompts in Chinese. Never tried across 57 prior systems.
2. **`parametric_legal_guide`** (axis B+F, exploration) — Guide descriptions from LLM's parametric Chinese law knowledge merged with case-derived synthesis.
3. **`synthetic_augment_guide`** (axis F, exploration) — LLM-generated synthetic training examples for rare labels (80 single-example labels), doubling their BM25 index coverage.

Let me implement all three by copying top3_selftest_guide as the base.Now let me implement each candidate. Starting with candidate 1: chinese_prompt_guide.Now implementing candidate 1: `chinese_prompt_guide`. The key change is translating ALL prompts to Chinese.Now implementing candidate 2: `parametric_legal_guide`.Now implementing candidate 3: `synthetic_augment_guide`.Now let me validate all three imports and do self-critique.All three import successfully. Now let me do self-critique to ensure each system introduces a genuinely new mechanism.

**Self-critique:**

1. **`chinese_prompt_guide`**: The `predict()` and `learn_from_batch()` logic is identical to base. The `_self_test()`, `_distill_labels()` structure is identical. The ONLY change is prompt text — but this is a FUNDAMENTAL prompt architecture change (language), not a parameter tweak. All 57 prior systems used English. This is genuinely novel on axis A.

2. **`parametric_legal_guide`**: Adds `_get_parametric_knowledge()` — a new method that queries the LLM about legal definitions before any case data is shown. The `_distill_labels()` uses a new `MERGE_PROMPT` to combine parametric + case knowledge. For rare labels, uses parametric descriptions instead of raw snippets. This is genuinely novel on axis B+F — no prior system used parametric knowledge.

3. **`synthetic_augment_guide`**: Adds `_augment_rare_labels()` — a new method that generates synthetic training cases via LLM and inserts them into the BM25 index. Self-test only samples from real (non-synthetic) examples. This is genuinely novel on axis F — no prior system augmented training data.

All three pass the critique. Let me write `pending_eval.json`.CANDIDATES: chinese_prompt_guide, parametric_legal_guide, synthetic_augment_guide

**Iteration 20 summary:**
- Wrote missing iteration 19 report
- Analyzed 57 prior candidates across 19 iterations — frontier stuck at 52% for 10 iterations
- Identified 3 genuinely unexplored mechanisms: prompt language (all 57 priors used English), parametric knowledge source, and synthetic data augmentation
- Implemented 3 candidates:
  1. **chinese_prompt_guide** (exploitation, axis A) — all prompts in Chinese to eliminate language-switching overhead
  2. **parametric_legal_guide** (exploration, axis B+F) — LLM's own knowledge of Chinese criminal law as guide description source, merged with case data
  3. **synthetic_augment_guide** (exploration, axis F) — LLM-generated synthetic training examples for 103 rare labels to improve BM25 retrieval coverage