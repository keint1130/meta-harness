# Iteration 2 Report

## Results
| System | Val Acc | Delta | Axis |
|--------|---------|-------|------|
| confusion_contrastive | 46.0% | +0.0 | exploration |
| reflexion_learner | 44.0% | -2.0 | exploration |
| label_vocab_bm25 | 40.0% | -6.0 | exploitation |
| (frontier: exact_label_coverage) | 42.0% | baseline | — |

## What changed
- **label_vocab_bm25** listed all 134 labels + BM25 top-K examples (no coverage-first). Regressed vs exact_label_coverage.
- **reflexion_learner** added LLM-generated lessons from errors. Lessons never fired: in offline mode, `was_correct` is always True.
- **confusion_contrastive** tracked confusion matrix + contrastive pairs. Confusion matrix empty for same reason. But its BM25 top-K + full label vocab + classification prompt reached 46%.

## Analysis
- **Offline mode kills error-based learning**: `learn_from_batch` receives `was_correct=True` always, so reflexion lessons and confusion tracking produce nothing. Both systems' learning mechanisms are dead code.
- **confusion_contrastive's 46% comes from prompt + BM25 top-K**: Its gains over exact_label_coverage (42%) are from switching coverage-first → BM25 top-K ranking. The contrastive mechanism contributes nothing.
- **Full label vocabulary helps**: All three systems include the 134-label list, which the baseline lacked.

## Takeaways
- Error-based learning mechanisms are incompatible with offline mode — design for offline from the start.
- BM25 top-K outperforms coverage-first by 4pp. Focus on retrieval quality, not coverage breadth.
- With 80/134 labels having only 1 training example, helping the model understand rare labels is the key challenge.
