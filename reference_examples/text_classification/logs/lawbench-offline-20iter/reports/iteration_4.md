# Iteration 4 Report

## Candidates
- **error_rule_learner** (exploitation): 40.0% (-6.0 from frontier)
- **tfidf_retrieval** (exploration): 34.0% (-12.0 from frontier)

## Analysis

### error_rule_learner
LLM-generated disambiguation rules consumed 3000 chars of context budget, reducing available space for examples. The rules were too generic to compensate for the lost examples. Additionally, it used TF-IDF bigrams for backfill (same as tfidf_retrieval), which underperforms Jaccard bigrams. The rule extraction also only triggers after 50 examples at 25-step intervals, giving limited learning signal in the offline single-epoch setup.

### tfidf_retrieval
TF-IDF scoring was dramatically worse than Jaccard bigrams (-12% from frontier). IDF weighting likely over-emphasized rare but non-discriminative terms in Chinese legal text, where common legal boilerplate terms are actually important contextual signals. Jaccard's equal weighting of all bigrams better captures text overlap for this domain.

## Takeaway
- TF-IDF is definitively worse than Jaccard bigrams for this task — avoid it in future iterations.
- LLM-in-learning with rule extraction hurts when it displaces examples and produces generic rules.
- The 46% plateau persists; next iteration should try fundamentally different retrieval ordering or prompt architecture rather than more sophisticated scoring.
