# Iteration 6 Report

## Candidates
- **role_format_hybrid** (exploitation): 38.0% (-8.0 from frontier)
- **compressed_full_coverage** (exploration): 38.0% (-8.0 from frontier)

## What changed
- `role_format_hybrid`: Used compact 200-char truncated format for coverage-phase examples while keeping full format for similarity-phase. Goal was fitting 80+ coverage examples instead of ~52.
- `compressed_full_coverage`: Included ALL 200 training examples in 120-char compressed form (no selection), with similarity-ascending ordering.

## Analysis
- Both systems truncated example text and both regressed equally (-8%). This is strong evidence that full-text examples are critical for this task. Legal cases contain details throughout that distinguish similar charges — truncation loses the distinguishing facts.
- `role_format_hybrid` achieved more label coverage but at the cost of example quality. The compact format stripped context needed for the model to reason about the charge type.
- `compressed_full_coverage` achieved 100% label coverage but with such severe truncation (120 chars) that examples became uninformative. Including all 200 examples added noise without helping.

## Takeaway
- Full-text examples are non-negotiable for this task. Any compression/truncation approach regresses.
- More examples != better accuracy. Quality (full text, relevance) matters more than quantity (label coverage).
- The 46% ceiling from iterations 2-5 remains. Future work should change the prediction MECHANISM (multi-pass, ensemble) or the SELECTION PRIORITY (relevance vs coverage ordering), not the example format.
