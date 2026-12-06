# Iteration 16 Report

## Candidates
- **classification_guide** (exploitation, F): LLM-synthesized classification guide prepended to coverage prompt
- **tiered_context_retrieval** (exploration, A/D): Three-tier prompt (full anchors + truncated support + name-only roster)

## Results
| Dataset | classification_guide | tiered_context | frontier |
|---------|---------------------|----------------|----------|
| S2D     | 88%                 | 88%            | 88%      |
| USPTO   | 26.7%               | 13.3%          | 26.7%    |
| LawBench| 40%                 | 42%            | 46%      |
| **Avg** | **51.6% (-2.0)**    | **47.8% (-5.8)**| **53.6%**|

## Analysis
- **classification_guide**: The LLM-generated guide cost an extra LLM call during training
  but didn't improve accuracy. LawBench dropped 6% vs frontier, suggesting the guide
  displaced useful example space or distracted from the examples.
- **tiered_context_retrieval**: Three tiers hurt badly on USPTO (-13.3%) and slightly on
  LawBench (-4%). The graduated evidence depth idea spread context too thin across tiers.

## Takeaway
Prompt complexity keeps failing. Both structured reasoning (iter 15) and tiered prompts
add cognitive overhead that hurts more than it helps. LLM-synthesized meta-knowledge
also doesn't improve over raw examples. Stick with the simple coverage prompt.
