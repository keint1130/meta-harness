# Iteration 8 Report

## Candidates
- **sim_tiebreak_coverage** (exploitation): 40% (-6% vs frontier)
- **label_graph_retrieval** (exploration): 40% (-6% vs frontier)

## Analysis

**sim_tiebreak_coverage** replaced the coverage-phase tiebreaker from shortest-length to highest-query-similarity. Regressed 6%. The shortest-length tiebreaker in hybrid_retrieval actually helps by fitting MORE examples into the coverage budget (higher label coverage). Switching to similarity-based tiebreaking picks longer, less efficient examples, reducing effective label coverage.

**label_graph_retrieval** added a label co-occurrence graph expansion phase to a 4-phase pipeline. Regressed 6%. The additional complexity (graph traversal, anchor selection, 4 phases) fragmented the context budget across too many selection criteria, diluting the quality of each phase.

## Takeaway
Both systems added complexity to selection without improving core mechanism quality. The frontier (hybrid_retrieval 46%) continues to hold because its simple 2-phase structure (coverage + similarity) makes efficient use of context budget. Future iterations should explore fundamentally different approaches to what information goes into the prompt, not how to partition the selection budget.
