# Iteration 14 Report

## Candidates
- **interleaved_label_evidence** (42%, -10%): Interleaved guide descriptions with per-label BM25 examples for top-15 labels.
- **multi_perspective_voter** (50%, -2%): 3-way majority vote (guide+examples, guide-only, examples-only).
- **exclusion_aware_guide** (52%, +0%): Negative disambiguation rules ("when X, it is NOT A but B") for confused pairs.

## Analysis
- **interleaved_label_evidence regressed badly**: Mixing guide and examples into one interleaved section is worse than separate sections. The model benefits from distinct information types (semantic guide vs. case evidence).
- **multi_perspective_voter close but 3x cost**: Individual perspectives are too correlated; majority vote filters noise but doesn't add signal. Inefficient use of LLM budget.
- **exclusion_aware_guide tied frontier**: Negative framing adds no signal beyond what contrastive synthesis already provides. The model handles confusion via positive guide descriptions.

## Takeaway
The guide + examples architecture is stable. Changes to prompt STRUCTURE (interleaving, sections) and VOTING hurt or are neutral. Future work should focus on improving WHAT goes into the guide or HOW examples are selected, not prompt rearrangement.
