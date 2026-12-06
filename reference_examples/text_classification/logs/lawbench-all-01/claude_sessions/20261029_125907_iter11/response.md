I'll start by reading the state files to understand what's been tried and what's working.Missing report for iteration 10. Let me read the top systems and recent traces to understand what's working.Let me find the log structure and read some traces.Let me look at traces from the frontier system and examine error patterns.Now I have a clear picture. Let me write the missing iteration 10 report, then move to analysis and prototyping.

## Step 0: Write missing report for iteration 10## Step 1: Analysis

Key observations across 10 iterations:

- **Frontier**: `error_driven_resynthesize` at 52%, builds on `llm_distilled_guide` (50%)
- **Core winning mechanisms**: BM25 retrieval + LLM-synthesized label guide + self-test-driven contrastive synthesis
- **Critical gap**: 103/134 labels have only raw snippets (not synthesized descriptions) because they have <3 training examples
- **Axes heavily explored**: C (selection algorithm — many BM25 variants, all regressed), D (sizing — regressions)
- **Under-explored**: B (memory structure — no hierarchy/clustering), A (prompt architecture — only CoT and grouping tried)

**3 Hypotheses for Iteration 11:**

1. **Universal synthesis** (axis F, exploitation): Synthesizing descriptions for ALL 134 labels (including 103 single-example ones) using a prompt that leverages the label name's inherent legal meaning will improve coverage and accuracy by 2-4%.

2. **Hierarchical label navigation** (axis B, exploration): Organizing labels into ~15 semantic supergroups via LLM and presenting a structured hierarchy in the prompt will help the model navigate the 134-label space more efficiently.

3. **Interleaved guide-evidence** (axis A, exploration): Merging the guide descriptions and reference examples into a single interleaved section (each label followed by its most relevant example) will create tighter label-pattern associations.

## Step 2: Prototyping

Let me get real training data to prototype against.The quality difference between synthesized descriptions and raw snippets is stark. Now let me prototype each candidate mechanism.Now let me prototype each candidate. I'll write test scripts that exercise the core logic with real data.Good data from prototyping. Universal synthesis is feasible — only ~600 chars more guide, and the synthesis prompts are small. Now let me prototype candidate 2 and 3.Prototyping is done. Now I have clear candidates with tested mechanisms. Let me clean up prototype scripts and implement.## Step 3: Implement

**3 Candidates:**
1. **universal_synth_guide** (exploitation, axis F) — synthesize descriptions for ALL 134 labels including single-example ones
2. **self_optimized_prompt** (exploration, axis A+E) — LLM-generated global classification guidelines from error analysis
3. **selective_reverify** (exploration, axis A+C) — conditional second-pass verification for hard labels only

Let me implement all three in parallel, each building on `error_driven_resynthesize`.Now let me implement each candidate. Starting with candidate 1: universal_synth_guide.Now I'll implement all 3 candidates. Let me modify each file.

### Candidate 1: universal_synth_guide### Candidate 2: self_optimized_prompt### Candidate 3: selective_reverifyNow let me validate all three imports.All 3 candidates import cleanly. Let me do a self-critique check on each, then verify the key mechanism differences.All 3 pass the novelty check. Now let me write the pending_eval.json.

## Step 4: Write pending_eval.jsonCANDIDATES: universal_synth_guide, self_optimized_prompt, selective_reverify

**Summary of iteration 11:**

- Wrote missing report for iteration 10 (error_driven_resynthesize hit 52% frontier via self-test-driven contrastive synthesis)
- Identified the biggest gap: 103/134 labels have only raw snippets, not synthesized descriptions
- Designed 3 candidates with genuinely different mechanisms:
  1. **universal_synth_guide** (exploitation, axis F): Synthesizes descriptions for ALL labels including single-example ones, using a new prompt that leverages charge name semantics
  2. **self_optimized_prompt** (exploration, axis A+E): Adds LLM-generated global classification guidelines from error pattern analysis — ~200 chars of meta-instructions at near-zero context cost
  3. **selective_reverify** (exploration, axis A+C): Conditional second-pass verification that only triggers for known-hard labels, avoiding the predict_then_verify pitfall of changing correct predictions