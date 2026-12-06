# Iteration 13 Report

## Candidates
- **label_grounding_bm25** (exploitation): Post-prediction label grounding via char n-gram matching
- **coverage_bm25** (exploration): Coverage-first selection with 1 truncated example per label

## Results
| System | USPTO | S2D | LawBench | Avg | Delta |
|--------|-------|-----|----------|-----|-------|
| label_grounding_bm25 | 0.0% | 88% | 36% | 41.3% | -12.3 |
| coverage_bm25 | 26.7% | 88% | 46% | 53.6% | +0.0 |

## Analysis
**label_grounding_bm25** catastrophically failed on USPTO (0%) because char n-gram Jaccard
on SMILES strings maps every prediction to a wrong label — SMILES share many common character
bigrams regardless of semantic meaning. LawBench dropped from 40% to 36% likely because the
grounding threshold (0.4) was too permissive, mapping correct free-text predictions to wrong
known labels. Post-prediction editing is fundamentally risky on structured/domain labels.

**coverage_bm25** became the new frontier at 53.6% avg. The key innovation was coverage-first
selection in sparse regime: 1 example per label truncated to 300 chars, achieving 82% label
coverage (117/143 on LawBench) vs 41% with full text. This +6% on LawBench (40%->46%) and
+3.4% on USPTO (23.3%->26.7%) broke the long 49.1% plateau.

## Takeaway
Coverage-first truncation is the strongest mechanism discovered so far. Future work should
improve WHAT gets shown (smarter truncation, better example selection per label) rather than
adding post-processing. The truncation uses first-N-chars, leaving room for relevance-based
truncation that surfaces discriminative content.
