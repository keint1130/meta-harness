# Iteration 5 Report

## Candidates
- **confusion_aware** (exploitation): Confusion matrix tracking + disambiguation warnings + boosted confused-label retrieval. Avg 49.1% (+0.0).
- **contrastive_retrieval** (exploration): Organizes examples as contrastive pairs from different labels with high text similarity. Avg 48.0% (-1.1).

## Per-dataset breakdown
| Dataset | confusion_aware | contrastive_retrieval | tfidf (frontier) |
|---------|----------------|-----------------------|-------------------|
| USPTO | 23.3% | 20.0% | 23.3% |
| Symptom2Disease | 86.0% | 86.0% | 86.0% |
| LawBench | 38.0% | 38.0% | 38.0% |

## Analysis
- **confusion_aware** tied the frontier exactly. The confusion disambiguation section had no measurable effect — with batch_size=1 offline training, the confusion pairs accumulated too slowly and the warning text consumed context budget without payoff. LawBench matched tfidf; Symptom2Disease lost 2pp vs best (compact_retrieval's 88%).
- **contrastive_retrieval** regressed on USPTO (-3.3pp) where contrastive pairing wasted context on irrelevant label comparisons among 50 unique chemical products. Matched LawBench but lost average via USPTO.
- All retrieval-based systems continue to converge at ~49.1% average. The bottleneck is not the retrieval metric or example formatting — it's the prompt architecture and how the model uses the examples.

## Takeaway
5 iterations of retrieval-algorithm variants (Jaccard, TF-IDF, MMR, contrastive, confusion-boosted) all land within 1pp of each other. Next iteration must change a fundamentally different mechanism — the learning strategy (axis E) or prompt architecture (axis A) rather than selection algorithm (axis C).
