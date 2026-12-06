# Iteration 4 Report

## Candidates
- **capped_label_bm25** (38%, -8%): Per-label cap of 2 on BM25 top-K
- **query_label_filter** (28%, -18%): Show only top-40 BM25-relevant labels
- **offline_confusion_proxy** (36%, -10%): BM25 nearest-neighbor proxy confusion matrix

## What happened
All three regressed significantly from the 46% frontier.

**capped_label_bm25:** The cap forced label diversity but excluded high-BM25 examples.
BM25 relevance matters more than label diversity within the examples section.

**query_label_filter:** Removing labels from the vocabulary is catastrophic.
Even if BM25 ranks the correct label in the top 30, removing the other labels
confused the model and reduced accuracy from 46% to 28%.

**offline_confusion_proxy:** The proxy confusion (BM25 nearest-neighbor label mismatches)
doesn't correspond to actual LLM prediction confusions. The constructed disambiguation
notes are noise rather than signal.

## Key takeaway
In offline mode, the confusion matrix is always empty (was_correct=True for all training
examples). All frontier systems at 46% are functionally BM25 + full label list — the
"special" mechanisms (contrastive pairs, lessons) are dead code. Iteration 5 should
focus on mechanisms that genuinely activate in offline mode: different retrieval
algorithms, prompt structures, or training-time analysis that doesn't need error signal.
