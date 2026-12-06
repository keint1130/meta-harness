# Iteration 12 Report

## confusion_aware_prompt — 44% (-4% from frontier)
- Added confusion matrix tracking and explicit disambiguation warnings to prompt
- Warnings consumed context budget, reducing example count
- Negative framing ("do NOT predict X when Y") likely confused the model
- Confusion data is unreliable since it's built from cold-start training predictions

## frequency_stratified_retrieval — 42% (-6% from frontier)
- Inverse-frequency-weighted coverage + frequency-annotated label catalog
- Prioritizing rare labels hurt because many are noisy singletons
- Frequency prior in prompt may have biased the model toward common labels

## Takeaway
Adding meta-information (confusion data, frequency priors) to the prompt
reduces accuracy. The context budget is better spent on raw examples.
Key insight from deeper analysis: cot_exemplar_memory's CoT mechanism
never fires (0 CoT captured) because all cold-start training predictions
are wrong. The 48% vs 46% gap is noise, not CoT. Real frontier is 46%.
