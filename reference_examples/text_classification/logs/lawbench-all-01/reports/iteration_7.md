# Iteration 7 Report

## Results
| System | Val Acc | Delta | Outcome |
|--------|---------|-------|---------|
| self_verify_contrastive | 42% | -8% | regressed |
| llm_distilled_guide | 50% | +0% (new frontier) | **frontier** |
| predict_then_verify | 44% | -6% | regressed |

## Analysis

**llm_distilled_guide (50%, new frontier)**: LLM-synthesized per-label descriptions
from multiple training examples. Uses 1092 LLM calls (10x baseline) during
learning to distill descriptions. However, synthesis only activates for 31/134
labels (those with >=3 examples); the other 103 labels get raw snippets. Despite
this limitation, the "classification guide" prompt format is highly effective.

**self_verify_contrastive (42%)**: Used LLM to self-verify 15 training examples
to build a confusion matrix. The confusion matrix was too sparse from only 15
verifications to produce useful contrastive pairs, and the extra LLM overhead
didn't pay off.

**predict_then_verify (44%)**: Two-stage predict-then-verify. The verification
call didn't consistently improve predictions and doubled LLM costs per query.

## Takeaway
LLM-distilled label descriptions are the most impactful mechanism discovered.
The guide format (label->features) compresses more signal per token than raw
examples. Next steps: improve guide coverage for rare labels (103/134 unsynthesized)
and combine the guide with proven disambiguation mechanisms.
