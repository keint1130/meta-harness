# Iteration 1 Report

## Results
| System | Val Acc | Delta | Axis |
|--------|---------|-------|------|
| exact_label_coverage | 42.0% | +0.0 | exploitation |
| dual_score_coverage | 38.0% | -4.0 | exploration |
| bm25_coverage | 32.0% | -10.0 | exploitation |
| (frontier: fewshot_all) | 42.0% | baseline | — |

## What changed
All three systems replaced random sampling with BM25-based retrieval + coverage-first selection (one best example per label). Key differences: bm25_coverage used a generic prompt; exact_label_coverage added a classification-framed prompt + label normalization (strip 罪 suffix); dual_score_coverage fused BM25+Jaccard via reciprocal rank fusion.

## Analysis
- **Prompt matters more than retrieval**: exact_label_coverage beat bm25_coverage by 10pp purely through prompt design and answer normalization, despite identical retrieval.
- **RRF fusion didn't help**: Jaccard added noise vs pure BM25 (dual_score 38% vs exact_label 42%).
- **Coverage-first is budget-constrained**: 134 unique labels but only ~60-80 examples fit in 30K chars — half the label space is dropped. Labels with only 1 example (80 of 134) are especially likely to be cut.
- **No learning from errors**: All systems accumulate examples but never adapt from mistakes.

## Takeaways
- Focus on prompt architecture and what information the model needs (full label vocabulary?) rather than retrieval metric tweaks.
- Error-aware learning mechanisms remain unexplored.
- The 30K char budget vs 134 labels tension is the key constraint to address.
