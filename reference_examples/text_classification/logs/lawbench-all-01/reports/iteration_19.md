# Iteration 19 Report

## Candidates
1. **bidirectional_confusion_guide** (48%, -4%) — Synthesized enhanced descriptions for BOTH sides of confusion pairs (forward misclassifications + reverse false-positive targets).
2. **inline_contrastive_guide** (42%, -10%) — Merged contrastive disambiguation directly INTO guide entries with inline markers instead of a separate section.
3. **confusion_augmented_examples** (44%, -8%) — Annotated retrieved examples with per-label disambiguation notes at the example level.

## Results
All three regressed. The frontier remains at 52%.

## Analysis
- **Bidirectional synthesis spread too thin:** Expanding enhanced synthesis from 32 to 47 labels diluted quality. The false-positive targets got weaker descriptions because the contrastive signal was reversed (defending against being chosen vs. distinguishing from alternatives).
- **Inline merging hurt readability:** Cramming disambiguation markers into guide entries made the guide harder for the model to parse. The separate sections approach keeps roles clear.
- **Example-level annotations too verbose:** Adding disambiguation notes to each example increased per-example length, reducing total examples in budget. The information density dropped.

## Takeaway
The guide+examples+confusion separation works because each section has a clear role. Merging them or expanding contrastive coverage beyond the most-confused pairs degrades quality. Future work should explore fundamentally different mechanisms: prompt language, knowledge sources, or example selection strategy rather than guide formatting variations.
