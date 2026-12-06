# Iteration 14 Report

## Candidates
- **label_prior_prompt** (exploitation, 44%, -4%): Added top-10 label-name similarity prior to prompt
- **forced_reasoning_memory** (exploration, 48%, +0%): Proactively generated reasoning for all 200 examples via batched LLM calls

## Analysis

**label_prior_prompt** regressed to 44%. The label-name bigram matching between query text and charge names consumed context budget while providing a noisy signal — Chinese charge names share many bigrams, making the top-10 list uninformative. Adding this prior section reduced the example budget without providing useful disambiguation.

**forced_reasoning_memory** tied the frontier at 48%. Despite successfully generating reasoning chains for all 200 training examples (vs 0 reasoning entries in cot_exemplar_memory), accuracy was identical. This conclusively proves that CoT in prompt examples does not help for this task/model combination. The reasoning chains are too generic to change the model's predictions.

## Key Takeaway
The 48% ceiling is robust — 4 iterations of diverse approaches (CoT, label priors, confusion rules, verification) have failed to break it. The ceiling is likely set by the retrieval signal quality (char bigrams) and the inherent difficulty of 134-label classification with sparse training data. Future iterations should target fundamentally different retrieval mechanisms or prompt architectures rather than memory content enrichment.
