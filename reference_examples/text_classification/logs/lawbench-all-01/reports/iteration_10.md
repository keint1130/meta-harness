# Iteration 10 Report

## Candidates
1. **contrast_aware_synthesis** (exploitation, 44%): Synthesized descriptions with TF-IDF nearest neighbor contrastive context. Regressed -8% — contrastive synthesis prompt was worse than standard synthesis, possibly because neighbor labels added noise.
2. **error_driven_resynthesize** (exploration, 52%): Self-tested 30 training examples before synthesis to identify confused pairs, then used enhanced contrastive synthesis for those labels. **New frontier** at 52%, +2% over llm_distilled_guide (50%).
3. **keyword_guided_retrieval** (exploration, 44%): Extracted discriminative keywords during synthesis and used them to boost BM25. Regressed -8% — keyword boosting didn't improve retrieval quality.

## Key findings
- Self-testing to detect confused label pairs BEFORE synthesis is the key innovation. It directs contrastive synthesis effort to where it matters.
- Error_driven_resynthesize uses 2276 LLM calls (30 self-test + ~134 synthesis + 50 val predictions) — expensive but effective.
- Only 14/134 labels triggered enhanced contrastive synthesis; 31/134 got standard synthesis; 103/134 still use raw snippets.
- The 103 raw-snippet labels are the biggest remaining gap.

## Takeaway
Self-test-driven learning is the best strategy so far. Next iterations should focus on improving coverage (103/134 labels only have snippets) and prompt architecture.
