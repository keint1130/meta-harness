Starting iteration 15. Let me read all state files first.Now let me check which reports exist and read the top-performing systems' code.Let me check for the iteration 14 report and look at training traces from the top systems.Let me look at the training traces of the top systems and a sample of prediction logs.Let me look at val prediction results to understand error patterns.Now let me read multi_perspective_voter to understand the voting approach, and check training trace patterns.Now I have a clear picture. Let me write the missing iteration 14 report, then analyze and design candidates.

**Step 0: Writing iteration 14 report.**Good. Now let me read the base system's memory_system module to understand the interface, then prototype.Good. Now let me prototype the core mechanisms for my 3 candidates. Here's my analysis:

**Frontier**: 52% (universal_synth_guide, error_driven_resynthesize, exclusion_aware_guide)

**3 Hypotheses:**

1. **stratified_label_retrieval** (axis C): BM25 label voting → guarantee representative examples from top candidate labels → better disambiguation
2. **bm25_difficulty_guide** (axis E): Replace 30-sample LLM self-test with all-200-sample BM25-based difficulty estimation → richer confusion matrix at zero LLM cost  
3. **query_contrastive_examples** (axis A+C): Query-adaptive contrastive example section that only activates when BM25 label voting detects a known confusion pair

Let me prototype each mechanism.Prototypes confirmed. Now implementing all 3 candidates. I'll base each on `universal_synth_guide.py` (52% frontier) with targeted mechanism changes.Now implementing candidate 1: `stratified_label_retrieval`. The key change is in the `predict` method — replace pure BM25 top-K selection with label-stratified selection.Now replace the predict method with the stratified selection logic:Now implement candidate 2: `bm25_difficulty_guide`. Copy base and modify the learning trigger.Now I'll rewrite the entire file for `bm25_difficulty_guide` since the changes are extensive (replacing the self-test mechanism entirely).Now replace the `_self_test` method with BM25-based difficulty estimation:Now implement candidate 3: `query_contrastive_examples`. Copy base and add query-adaptive contrastive section.Now rewrite `query_contrastive_examples.py` with the novel mechanism:Now replace the class and predict method:Now replace the predict method with the query-adaptive contrastive logic:Now let me validate all 3 candidates import correctly.All 3 candidates import successfully. Now let me do the self-critique check — re-read each file to verify genuinely novel mechanisms (not parameter variants).Good. The `_stratified_select` method is a genuinely new selection algorithm. Now let me verify the bm25_difficulty_guide self-critique:Good. The `_bm25_difficulty_test` replaces the LLM-based `_self_test` with a completely different mechanism — BM25 leave-one-out over all 200 examples at zero LLM cost. This is genuinely novel.

Now let me also verify query_contrastive_examples has the right mechanism:Good. All 3 candidates have genuinely novel mechanisms:

1. **stratified_label_retrieval**: New `_stratified_select` method with label-aware bucket selection
2. **bm25_difficulty_guide**: New `_bm25_difficulty_test` replaces LLM self-test entirely
3. **query_contrastive_examples**: New `_find_active_confusion` + `_build_contrastive_section` for query-adaptive disambiguation

Now let me clean up the prototype scripts and write the pending_eval.json.CANDIDATES: stratified_label_retrieval, bm25_difficulty_guide, query_contrastive_examples

**Iteration 15 summary:**

- **stratified_label_retrieval** (axis C): Replaces pure BM25 top-K with label-stratified selection — guarantees high+mid examples from each of the top-5 candidate labels before filling remaining budget. Novel selection algorithm.

- **bm25_difficulty_guide** (axis E): Replaces 30-sample LLM self-test with BM25 leave-one-out confusion detection across all 200 examples at zero LLM cost. Produces a denser confusion matrix for contrastive synthesis.

- **query_contrastive_examples** (axis A+C): Adds a query-adaptive contrastive section that only activates when BM25 label voting detects a known confusion pair among the top candidates. Conditionally injects annotated disambiguation examples between guide and regular examples.