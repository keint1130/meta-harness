# Iteration 13 Report

## Candidates
1. **corrective_cot_memory** (exploitation): 48% (+0.0) — tied frontier
2. **label_summary_memory** (exploration): 38% (-10.0) — regressed badly

## Analysis
corrective_cot_memory aimed to generate corrective reasoning for wrong predictions via LLM calls during training.
However, in offline mode `was_correct=True` for all training examples (ground truth is provided directly),
so the error-detection condition (`not r.get("was_correct", True)`) never fires.
Memory state shows 0 reasoning entries — identical behavior to cot_exemplar_memory.
Both hit 48% purely from hybrid_retrieval selection + the CoT prompt instruction text.

label_summary_memory generated LLM-based per-label descriptions and added them to the label catalog.
This expanded the catalog from ~2K to ~6K+ chars, reducing the example budget by ~4K chars.
The descriptions consumed context without adding enough discrimination value, dropping accuracy by 10%.

## Key Insight
In offline mode, `learn_from_batch` receives `was_correct=True` and `prediction=ground_truth`.
Any mechanism depending on prediction accuracy feedback (CoT extraction, error tracking, corrections)
is completely inert. Future systems using LLM-in-learning must generate content proactively
from ground truth, not reactively from prediction outcomes.

## Takeaway
The 48% frontier = hybrid_retrieval (46%) + CoT prompt instruction (+2%). Both CoT systems
have 0 reasoning entries. To actually benefit from reasoning chains, systems must generate
them proactively during offline training without relying on was_correct/prediction fields.
