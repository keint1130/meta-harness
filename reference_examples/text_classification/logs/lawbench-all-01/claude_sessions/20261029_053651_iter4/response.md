Starting iteration 4 of the evolution loop. Let me read all state files first.Iteration 3 is missing its report. Let me read the existing top systems and training logs to understand what's working.Let me check the training logs for the top systems to understand error patterns.Important insight from reports: offline mode reportedly always has `was_correct=True`, making error-based learning dead. Let me verify this and check training logs.Confirmed: offline mode always sets `was_correct=True` in training. Let me check the actual val results and training traces.Let me look at the val prediction details to see where the model fails.Let me check the evaluator and the base memory system interface.Now I have a complete picture. Let me write the iteration 3 report, then design and implement 3 new candidates.

## Step 0: Write iteration 3 report## Step 1: Analysis

Here's what I've gathered:

**Frontier:** confusion_contrastive at 46% = BM25 top-K + full label list + classification prompt + label normalization. Contrastive mechanism is dead code (offline mode → no confusion data).

**What worked:** BM25 top-K > coverage-first by ~4pp. Full label vocabulary helps. Label normalization helps. Simple classification-framed prompt.

**What failed:** Error-based learning (offline=True always), two-pass narrowing (catastrophic), TF-IDF centroids (crash), label snippets (no marginal value over label names alone).

**Axes explored:**
- Iter 1: A (prompt), C (selection - coverage-first)
- Iter 2: A, B (label vocab), E (learning trigger), F (LLM in learning)
- Iter 3: A (two-pass prompt), B (label snippets), C (centroid ranking)

**3 hypotheses for iteration 4:**

1. **MMR diverse retrieval (Axis C):** Maximal Marginal Relevance selection will outperform BM25 top-K by ensuring context covers more distinct labels rather than retrieving redundant similar cases. BM25 top-K likely retrieves many examples from the same high-frequency labels.

2. **LLM label enrichment (Axis F):** LLM-generated one-line distinguishing descriptions for each label during training will provide more useful guidance than raw example snippets (label_anchor_compact) because they synthesize distinguishing characteristics rather than just copying text.

3. **Structured label groups (Axis B):** Organizing the 134-label list by keyword-based legal categories (theft, fraud, drug, violent, etc.) instead of flat alphabetical will help the model reason hierarchically — first identify the category, then narrow to the specific charge.

## Step 2: Prototype

Let me first look at the actual label names to inform my designs.Good data. BM25 top-K gives 盗窃 10 slots out of 78 — redundant. Now let me prototype the three mechanisms.MMR improves label coverage slightly (75 vs 71) but doesn't solve the fundamental problem. Let me prototype a more impactful mechanism — label-frequency-aware adaptive truncation.Capped BM25 shows good promise — same example count, 5-7 more labels covered, no label dominance. Let me prototype the other two candidates.All three prototypes look promising. Now implementing the three candidates.

## Step 3: Implement### Candidate 1: capped_label_bm25### Candidate 2: query_label_filter### Candidate 3: offline_confusion_proxyNow let me validate all three imports.All three systems import cleanly. Let me now do the self-critique check — verify each system has a genuinely new mechanism, not just parameter changes.

**Self-critique:**

1. **capped_label_bm25**: The `predict()` method adds a `label_selected` counter and skips examples when any label reaches `MAX_PER_LABEL=2`. This is a genuinely new selection algorithm — not present in any prior system. The `learn_from_batch()` is identical to the base (just stores examples), which is correct since the novelty is in selection.

2. **query_label_filter**: The `_get_relevant_labels()` method computes per-label BM25 scores and filters to top 40 labels. This is a genuinely new mechanism — no prior system filters the label list by query relevance. The prompt also says "ranked by relevance" to give the model an ordering signal.

3. **offline_confusion_proxy**: The `_rebuild_proxy_confusion()` method builds a confusion matrix from BM25 nearest-neighbor label mismatches. This is genuinely novel — it makes confusion_contrastive's dead contrastive mechanism actually fire in offline mode by generating proxy confusion data from retrieval statistics instead of actual errors.

All three pass the self-critique. Now let me write pending_eval.json.

## Step 4: Write pending_eval.jsonCANDIDATES: capped_label_bm25, query_label_filter, offline_confusion_proxy

**Summary of iteration 4:**

- Wrote missing iteration 3 report (label_anchor_compact tied, two_pass_narrower catastrophic 4%, centroid_label_ranker failed)
- Analyzed the frontier: confusion_contrastive at 46% is effectively just BM25 top-K + full label list + prompt (contrastive mechanism is dead in offline mode)
- Prototyped all three mechanisms against real training data
- Three candidates targeting different axes:
  1. **capped_label_bm25** (Axis C): Per-label cap of 2 prevents any label from dominating context. Prototyping showed +5-7 unique labels covered with same example count.
  2. **query_label_filter** (Axis B): Shows only top-40 BM25-relevant labels instead of all 134. Prototyping showed 0 misses on training data at top-30.
  3. **offline_confusion_proxy** (Axis E): Builds proxy confusion matrix from BM25 nearest-neighbor mismatches, making contrastive disambiguation actually fire in offline mode. Prototyping produced meaningful confusion pairs (e.g., 故意伤害→寻衅滋事, 受贿→单位行贿).