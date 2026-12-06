Starting iteration 12. Let me read the current state files first.Now let me check existing reports and look at the top-performing systems' code and recent logs.Let me check for missing reports and look at training logs.Missing report for iteration 11. Let me check per-dataset results and training logs for the top systems.Let me check training logs for error patterns, particularly on LawBench and USPTO where there's room to improve.Now let me look at training log details and the memory system base class.Key insight: USPTO has 50 examples with 50 unique labels (1 per label), LawBench has 200 examples with 143 labels (1.4 per label). Both are ultra-sparse. S2D is dense (9.1 per label). The sparse regime is the bottleneck.

## Step 0: Write missing iter 11 report## Step 1: Analysis

Current state:
- **Frontier**: bm25_retrieval at 51.8% avg (USPTO 23.3%, S2D 88%, LawBench 44%)
- **Plateau**: S2D is essentially solved at 88%. All improvement must come from USPTO and/or LawBench
- **Key constraint**: Both USPTO (50 labels / 50 examples) and LawBench (143 labels / 200 examples) are ultra-sparse

Evolution history shows:
- Iterations 1-9: Various retrieval and prompt changes, plateau at 49.1%
- Iteration 10: Density routing broke through to 50.4%  
- Iteration 11: BM25 pushed to 51.8% via LawBench improvement
- Parameter-like approaches (helpfulness weighting, confusion boosting, centroid ranking) consistently tie
- Prompt restructuring (label grouping, contrastive pairs, ranking) consistently regresses
- Axes heavily explored: retrieval algorithm (C), memory sizing (D). Less explored: learning strategy (E), prompt template (A)

**Hypothesis 1 (Exploitation)**: Passage-level BM25 — segment long training examples into overlapping windows and use max window score for retrieval. Should improve LawBench where relevant legal provisions may be buried in long documents.

**Hypothesis 2 (Exploration)**: Discriminative feature prompting — extract statistically discriminative terms per label and present them as classification cues in the prompt. Changes the prompt architecture from "examples only" to "features + examples", giving the LLM explicit signal about what distinguishes each candidate label.

## Step 2: Prototype

Let me prototype both mechanisms with real data.Most LawBench docs are short (median 361 chars) — windowed BM25 won't help much. Let me pivot the exploitation candidate to query expansion (pseudo-relevance feedback), which is a more impactful retrieval improvement.Query expansion shows only marginal improvement (+3.3% label recall). Let me pivot to a more impactful exploitation mechanism — Reciprocal Rank Fusion (RRF) combining multiple retrieval signals.RRF hurts — BM25 dominates on LawBench. BM25's label recall@20 is 33.3% but accuracy is 44%, meaning the model sometimes gets it right from prior knowledge. Let me prototype the discriminative features approach and think about a better exploitation candidate.Good findings: discriminative features have 91% overlap with query tokens and add only ~292 chars. Now let me prototype the second candidate — progressive two-round retrieval.Progressive retrieval doesn't improve recall. Let me check baseline performance to understand the ceiling better.Let me check how predictions are evaluated to understand if label normalization could help.Now I have a clear picture of the evaluation and data. Let me finalize my analysis and implement.

Key findings:
- LawBench uses set-based charge evaluation (multi-label)
- S2D uses exact match with normalization
- USPTO uses set-based reactant evaluation
- BM25 recall@20 is only 33.3% on LawBench (label recall), yet achieves 44% accuracy — the model uses prior knowledge
- Discriminative features show 91% overlap with query tokens at ~300 chars overhead

## Step 3: Implement

**Candidate 1 (Exploitation, Axis B): `discriminative_prompt`** — Add statistically-derived discriminative term features per candidate label to the sparse-regime prompt. Builds on bm25_retrieval with a fundamentally new prompt content type.

**Candidate 2 (Exploration, Axis D): `adaptive_context_bm25`** — Per-query adaptive context budget. When BM25 scores are concentrated (confident match), use smaller focused context. When scores are diffuse (uncertain match), expand context for broader coverage. Changes memory sizing dynamically per query.Now let me implement the discriminative_prompt system.Now I'll implement the discriminative_prompt system. The key changes are: (1) track per-label term statistics during learning, (2) extract discriminative terms per label, (3) add a features section to the sparse-regime prompt.Now implement the adaptive_context_bm25 system. The key change: dynamically adjust MAX_CHARS per query based on BM25 score concentration.Now validate both imports.Both import cleanly. Now self-critique: let me verify each system has a genuinely novel mechanism, not just parameter changes.Both systems have genuinely novel mechanisms confirmed by diff. Let me clean up prototyping files and write the eval config.## Step 4: Write pending_eval.jsonCANDIDATES: discriminative_prompt, adaptive_context_bm25

**Summary:**
- Wrote missing iter 11 report (BM25 improved LawBench from 40%→44%, candidate_rerank regressed on USPTO)
- **discriminative_prompt** (exploitation, axis B): Adds per-label discriminative term features to the sparse-regime prompt. Prototyping showed 91% overlap between query tokens and true label's terms at only ~300 chars overhead. Targets LawBench/USPTO where label boundaries are subtle.
- **adaptive_context_bm25** (exploration, axis D): Per-query dynamic context budget based on BM25 score concentration. Confident queries get 20k chars (focused), uncertain queries get 40k chars (broad coverage). Changes memory sizing from fixed to adaptive per query.