# Iteration 11 Report

## Candidates
- **self_verify_predict** (exploitation): Predict-then-verify two-call architecture. Initial hybrid_retrieval prediction + verification call with contrastive examples from similar labels. Scored 46% (-2% vs frontier).
- **cot_exemplar_memory** (exploration): Enriches similarity-phase examples with chain-of-thought reasoning extracted from correct training predictions. Scored 48% (+0% vs frontier, became new frontier).

## Analysis
- self_verify_predict: The verification step didn't help — 2 LLM calls added cost without benefit. The contrastive verification prompt uses label-name similarity to find alternatives, which may not capture the true confusion pairs.
- cot_exemplar_memory: Despite scoring 48% (new best), inspection reveals 0 reasoning examples were actually collected. The improvement comes entirely from the prompt template addition ("Pay attention to the reasoning shown in examples"). This suggests prompt framing matters.

## Takeaway
Prompt template improvements provide marginal gains. Multi-call architectures consistently fail to improve over single-call. The 48% frontier may reflect noise (1 extra correct out of 50) rather than a genuine mechanism improvement.
