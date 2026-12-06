# Iteration 19 Report

## Candidates
- **knn_cot_hybrid** (exploitation): 42.0% (-6.0) — regressed significantly
- **stepwise_classify** (exploration): 0.0% (-48.0) — failed completely

## What changed
- knn_cot_hybrid: Combined kNN label-boosted retrieval with forced CoT reasoning generation during training. Both mechanisms consumed resources: kNN required label prior prompt space and CoT reasoning chains expanded example sizes.
- stepwise_classify: Changed prompt template to structured multi-step format (identify criminal acts -> match to charges -> output), keeping same hybrid retrieval.

## Results analysis
- knn_cot_hybrid regressed 6pp from frontier. Combining two resource-consuming mechanisms was counterproductive: CoT reasoning chains bloated examples, reducing the number that fit within budget, while kNN boosting didn't compensate for the lost coverage. The CoT+kNN interaction was negative, not complementary.
- stepwise_classify got 0% (complete failure). The structured decomposition prompt likely caused output format issues with `extract_json_field`. Prompt-only changes that alter reasoning structure risk breaking JSON output compatibility.

## Takeaway
Combining two mechanisms that both consume context budget (kNN label priors + CoT chains) is worse than either alone due to budget competition. Prompt-template-only changes that restructure reasoning are fragile and can cause total extraction failures. The 48% frontier has held for 8 iterations — future candidates need fundamentally new approaches rather than combinations of marginal mechanisms.
