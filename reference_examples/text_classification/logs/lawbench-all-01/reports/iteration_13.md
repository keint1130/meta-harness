# Iteration 13 Report

## Candidates
1. **decision_rule_guide** (34%, -18%) — Replaced contrastive descriptions with IF/THEN rules
2. **multi_label_aware_guide** (44%, -8%) — Added co-occurrence modeling and multi-label prompts
3. **boundary_exemplar_guide** (46%, -6%) — Injected boundary examples from TF-IDF neighbor labels

## Analysis
All three regressed from the 52% frontier. The frontier has been stuck at 52% for 4 iterations (10-13).

**decision_rule_guide** collapsed to 34%. Prescriptive IF/THEN rules consumed more context than compact descriptions while being less flexible. The rigid rule format likely confused the model when cases didn't fit neatly.

**multi_label_aware_guide** at 44% confirms multi-label-specific handling hurts. Only 31.5% of cases are multi-label; the co-occurrence section adds noise for the 68.5% single-label majority.

**boundary_exemplar_guide** at 46% shows that injecting examples from neighbor labels dilutes the BM25 relevance signal. Retrieval modifications have consistently underperformed (capped 38%, MMR 42%, keyword 44%).

## Takeaway
The synthesis+BM25 core (universal_synth_guide) is robust. Prompt structure changes (axis A) are high-risk — the current template works. Retrieval perturbations (axis C) consistently regress. Next iteration should target the prediction mechanism itself or guide content quality through novel approaches, not retrieval or formatting tweaks.
