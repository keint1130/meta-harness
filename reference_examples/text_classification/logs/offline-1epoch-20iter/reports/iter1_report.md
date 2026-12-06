# Iteration 1 Report

## Candidates
- **reflexion_learner** (exploitation): LLM-distilled error rules + few-shot. Avg 39.1% (-3.6).
- **label_stratified** (exploration): Label-grouped examples with headers. Avg 40.9% (-1.8).

## Per-dataset breakdown
| Dataset | fewshot_all | reflexion | label_strat | no_memory |
|---------|------------|-----------|-------------|-----------|
| USPTO | 20.0% | 13.3% | 16.7% | 16.7% |
| Symptom2Disease | 80.0% | 80.0% | 80.0% | 62.0% |
| LawBench | 28.0% | 24.0% | 26.0% | 4.0% |

## Analysis
- **reflexion_learner** failed because offline mode passes `was_correct=True` for all training examples, so the error buffer never fills and no lessons are distilled. The system degrades to fewshot with a worse prompt template.
- **label_stratified** hurt on USPTO/LawBench because per-label budget (`MAX_CHARS / n_labels`) fragments context across many labels, showing fewer examples per label than flat random sampling.
- Symptom2Disease is at ceiling (80%) for all memory systems.

## Takeaway
Offline mode provides no error signal during training. Systems that depend on `was_correct` feedback will fail. Focus on better retrieval and prompt structure using only the input/target pairs available.
