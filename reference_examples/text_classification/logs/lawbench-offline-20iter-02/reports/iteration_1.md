# Iteration 1 Report

## Systems tested
- **label_informed_retriever** (38%, -8.0): Full label vocabulary + Jaccard retrieval
- **decomposed_charge** (46%, +0.0): Compound label decomposition + Jaccard retrieval
- **summary_rules_memory** (40%, -6.0): LLM-generated classification rules + examples

## Key findings
- LawBench has 143 unique labels across 200 training examples (107 singletons). Extremely high cardinality.
- 59/143 labels are compound (multiple charges separated by ";"). 134 individual charges.
- decomposed_charge tied the frontier (46%) by decomposing compounds and showing individual charge vocabulary.
- label_informed_retriever hurt accuracy (38%) — the full label list consumed too many tokens, crowding out examples.
- summary_rules_memory (40%) — LLM-generated rules added noise; rule generation used an extra LLM call but rules were too generic to help with 143 labels.

## Why decomposed_charge worked best
It provides structure: individual charge vocabulary + known compound patterns + Jaccard-ranked examples. The decomposition helps the model reason about which individual charges apply.

## Takeaways for iteration 2
- Label list is too large to show fully — need selective or compressed representation.
- Jaccard on character bigrams is crude for Chinese legal text — better retrieval could help.
- With 107 singleton labels, diversity in retrieved examples matters more than pure similarity.
- Error-driven learning (focusing on mistakes) is untested — could help with confusable charges.
