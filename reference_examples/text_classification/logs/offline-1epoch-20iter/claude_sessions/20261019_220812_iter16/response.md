I'll start by reading all the state files to understand what's been tried and what's working.I need to write the iter15 report, then analyze logs and build new systems. Let me check what's missing and read the key systems.Let me check per-dataset breakdowns and training logs to understand error patterns.The model directory is `gpt-oss-120b`. Let me get per-dataset breakdowns and analyze error traces.Now I have the full picture. Let me write the iter15 report, then analyze and prototype new systems.

**Step 0: Write iter15 report****Step 1: Analysis**

Key findings from 15 iterations:
- **Frontier**: 53.6% avg (coverage_bm25/calibrated_coverage) — unchanged for 3 iterations
- **Per-dataset bests**: USPTO 26.7%, S2D 88.0% (saturated), LawBench 46.0%
- **Dense regime (S2D)**: Solved — Jaccard+diversity gives 88% for all systems
- **Sparse regime is the bottleneck**: LawBench (143 labels, 200 examples) and USPTO (50 examples)
- **Coverage-first approach** (1 per label, 300-char truncation) is the only thing that beat BM25+cap
- **Approaches that failed**: structured reasoning, discriminative features, relevance windows, label rosters, calibration warnings, contrastive pairs

**Axes explored recently**: A (prompt template, iter 15), E (learning trigger, iter 15), C (selection, iter 14), A (prompt, iter 14). Need to explore **F (LLM usage in learning)** and **B (memory content)** which haven't been touched since iter 1.

**Hypotheses:**

1. **Exploitation — `classification_guide`** (axes F+A): Use one LLM call during learning to synthesize a "classification reference guide" from all accumulated examples — a compact structured reference mapping key features to labels. At prediction time, inject this guide before examples. This adds synthesized meta-knowledge that raw truncated examples can't convey.

2. **Exploration — `focused_label_retrieval`** (axis C): Instead of covering ALL labels with truncated examples, use BM25 to nominate ~10-15 candidate labels (from top-30 nearest neighbors), then show FULL-TEXT examples from only those candidates (up to 3 per label). Include a compact list of all other label names as fallback. This trades breadth for depth.

**Step 2: Prototyping** — Let me prototype both mechanisms.Focused label retrieval shows only 40% true-label recall at top-30 — too low. Let me revise and prototype a better exploration candidate.Good — the 3-tier prototype fits within budget with 100% label coverage. Now let me check the MemorySystem interface and implement both candidates.Now implementing both candidates. Starting with `classification_guide` (exploitation) and `tiered_context_retrieval` (exploration).Now let me implement the classification_guide system.Now implement the tiered_context_retrieval system.Now validate both imports.Both systems import cleanly. Now the self-critique step — let me verify both are genuinely novel mechanisms, not parameter variants.

**Self-critique:**

1. **`classification_guide`**: Uses LLM during `learn_from_batch` to generate a classification guide — this is a fundamentally new LEARNING mechanism (axis F). No previous system used LLM calls during learning to synthesize meta-knowledge (reflexion_learner extracted error rules from predictions, but this generates a holistic classification reference from all examples). The predict logic is different because it injects the guide into the prompt template. **Verdict: genuinely novel.**

2. **`tiered_context_retrieval`**: Uses a 3-tier prompt architecture (anchors/support/roster) vs coverage_bm25's uniform 1-tier approach. This changes both the SELECTION ALGORITHM (how examples are allocated across tiers) and the PROMPT ARCHITECTURE (different formatting for different tiers). Previous attempts at multi-tier (dual_budget: 2 tiers, label_roster: full-text + roster) used different tier structures. This one uniquely combines full-text anchors + truncated support + name-only roster. **Verdict: genuinely novel.**

Now write `pending_eval.json`.CANDIDATES: classification_guide, tiered_context_retrieval

**Summary of iteration 16:**

- Wrote missing iter15 report (stepwise_coverage regressed -4.3, calibrated_coverage tied +0.0)
- **`classification_guide`** (exploitation, axes F+A): Uses one LLM call during training to synthesize a holistic classification guide from all labeled examples. At prediction time, the guide is prepended to the coverage_bm25 prompt, providing cross-label patterns and distinguishing features that individual truncated examples can't convey. Base: coverage_bm25.
- **`tiered_context_retrieval`** (exploration, axis A+C): Three-tier prompt architecture replacing uniform coverage — 5 full-text BM25 anchors (near query for recency bias), truncated support examples for broad label coverage, and a label-name roster for 100% label awareness. Provides graduated evidence depth instead of uniform shallow coverage. Base: coverage_bm25.