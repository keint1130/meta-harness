I'll start by reading all the state files to understand what's been tried and what's working.I need to write the iter18 report, then analyze traces. Let me check what's missing and look at logs.Let me get per-dataset results for iter18 systems and examine some training logs.Now let me examine training logs for error patterns on the datasets where there's room to improve (LawBench 46%, USPTO 26.67%).Let me look at actual prediction traces and the top system code.Let me examine the predict_verify_coverage and dual_strategy_coverage code, and also look at val prediction traces for error analysis.Let me look at memory state to understand the data characteristics, and read a recent report for context.Let me examine the base memory system and the inner loop to understand the framework better.Now I have a thorough understanding. Let me write the iter18 report, then prototype and implement two new systems.

## Step 0: Write iter18 report## Step 1: Analysis

**Frontier**: 53.6% = (USPTO 26.67% + S2D 88% + LawBench 46%) / 3. Stuck for 7 iterations.

Key findings:
- **S2D** is solved (88%, dense regime)
- **USPTO** has 50 unique SMILES labels — essentially a generation task, hard to improve via retrieval
- **LawBench** (46%, 143 crime types, 107 with only 1 example) is the main target for improvement

All recent attempts (multi-call, prompt engineering, truncation strategies, LLM learning) failed. The bottleneck is the retrieval mechanism itself.

**Hypotheses for iteration 19:**

1. **Exploitation — Pseudo-relevance feedback**: Query expansion via top-K BM25 results will improve retrieval precision by adding domain-specific terms to the query, especially on LawBench where legal boilerplate dilutes initial queries.

2. **Exploration — Label-anchored retrieval**: Scoring the query directly against label names (crime types in Chinese) rather than example texts will produce better label rankings, since LawBench labels are descriptive crime names whose keywords naturally appear in case descriptions.

## Step 2: PrototypeThe prototype is using training examples as queries, which find themselves. Let me fix to do leave-one-out evaluation.PRF hurts retrieval quality (12% vs 18% top-1, more losses than wins). The initial top-5 often contain wrong labels, making expansion terms misleading. Let me scrap that and prototype alternative approaches.Remarkable finding: label-name BM25 has 37.5% top-1 accuracy vs 18% for standard BM25 on LawBench. Let me explore this further with different fusion strategies and test on other datasets.Strong signal. Label-name BM25 is 37.5% top-1 on LawBench (2x improvement) and 76% on USPTO. Let me test one more fusion variant then implement.Excellent results. Now I have clear candidates. Let me clean up prototype scripts and implement.

**Prototype conclusions:**
- Pure label-name BM25: 37.5% top-1 (2x improvement over standard)
- Min-rank fusion: 27.5% top-1 but 71% top-10 (best coverage)
- Both are genuine retrieval mechanism changes, not parameter variants## Step 3: Implement

I'll copy `coverage_bm25.py` as the base for both candidates, then make targeted modifications.Now let me implement the label_first_coverage system.Now I'll transform `label_first_coverage.py` to use label-name BM25 ordering for coverage selection.Now implement `min_rank_fuse.py` — the exploration candidate using min-rank fusion.Now validate both systems import correctly.Both import successfully. Let me do the self-critique — re-read both files to verify they implement genuinely novel mechanisms.Both pass the novelty check. Now let me write the pending_eval.json.

## Step 4: Write pending_eval.jsonCANDIDATES: label_first_coverage, min_rank_fuse

**Iteration 19 summary:**

Both candidates exploit a key insight discovered via prototyping: matching query terms against **label names** (via BM25) produces dramatically better label rankings than matching against example texts (37.5% vs 18.0% top-1 accuracy on LawBench). This works because high-cardinality label sets (like Chinese crime categories) have descriptive names whose keywords naturally appear in input text.

- **label_first_coverage** (exploitation): Replaces the entire sparse-regime ordering with label-name BM25. Ranks labels directly, picks best example per label. Targets the 2x retrieval improvement.
- **min_rank_fuse** (exploration): Fuses label-name and example-level BM25 rankings via min-rank (each label gets its better rank from either method). Provides robustness when one signal fails, achieving the best top-10 coverage (71%).

Both maintain the proven dense-regime strategy (Jaccard+diversity) unchanged.