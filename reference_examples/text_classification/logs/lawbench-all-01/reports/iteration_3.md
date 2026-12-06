# Iteration 3 Report

## Results
| System | Val Acc | Delta | Axis |
|--------|---------|-------|------|
| label_anchor_compact | 46.0% | +0.0 | exploitation |
| two_pass_narrower | 4.0% | -42.0 | exploration |
| centroid_label_ranker | 0% | failed | exploration |
| (frontier: confusion_contrastive) | 46.0% | baseline | — |

## What changed
- **label_anchor_compact** built a per-label snippet dictionary (~50 chars per label, ~7K chars total) plus BM25 examples. Tied with frontier.
- **two_pass_narrower** used two LLM calls: stage 1 narrows 134→8 labels, stage 2 classifies with focused examples. Catastrophic 4%.
- **centroid_label_ranker** used TF-IDF centroids per label for cosine-based label ranking. Failed entirely (0%).

## Analysis
- **Snippets add no marginal value:** label_anchor_compact's dictionary consumed ~7K of the 30K budget, reducing example count, but the semantic anchors didn't compensate. The model's pretrained knowledge + label names are sufficient.
- **Two-pass is fatal:** Stage 1 filtering consistently drops the correct label from the 8-candidate shortlist, especially for rare charges. At 4%, it's worse than no_memory (4%), meaning stage 2 is constrained to wrong candidates.
- **Centroid ranking failed at runtime:** Likely an error in TF-IDF computation or label scoring.

## Takeaways
- Spending context budget on label descriptions/snippets reduces the example budget without proportional benefit. Raw examples > synthetic summaries.
- Multi-pass LLM architectures are dangerous: any filtering stage that excludes the correct label is unrecoverable.
- Single-pass BM25 + full label list remains the robust baseline. Next iteration should focus on selection diversity, learning mechanisms compatible with offline mode, or prompt structure changes.
