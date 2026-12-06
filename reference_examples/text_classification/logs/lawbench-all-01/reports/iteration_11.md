# Iteration 11 Report

## Systems tested
1. **universal_synth_guide** (exploitation, 52%): Synthesized descriptions for all 134 labels including single-example ones, using charge name semantics. Tied frontier at 52%.
2. **self_optimized_prompt** (exploration, 48%): Added LLM-generated global guidelines from error patterns. -4% vs frontier.
3. **selective_reverify** (exploration, 48%): Conditional second-pass verification for hard labels. -4% vs frontier.

## Analysis
- universal_synth_guide matched error_driven_resynthesize at 52% — universal synthesis didn't help because 123/134 labels already had synthesized descriptions (>20 chars) in the base. The 11 short-desc labels are too rare to move accuracy.
- self_optimized_prompt's global guidelines added noise — generic principles like "distinguish intent from negligence" compete with specific label descriptions for attention, net negative.
- selective_reverify's reverification on ~14 confused pairs didn't help — the reverification prompt is a binary choice that can flip correct predictions as easily as fix wrong ones. Two-call approaches consistently underperform.

## Takeaway
The guide+BM25 architecture is mature. Further gains need to change what goes INTO the guide (better synthesis) or how examples are selected/formatted, not add meta-instructions or extra LLM calls.
