# Iteration 1 Report

## Systems tested
- **lesson_memory** (exploitation): LLM-synthesized error rules + raw examples
- **contrastive_error_memory** (exploration): Wrong-to-correct contrastive pairs + reference examples

## Per-dataset results (accuracy %)
| System | USPTO | Symptom2Disease | LawBench | Avg |
|--------|-------|-----------------|----------|-----|
| fewshot_all (baseline) | 20.0 | 80.0 | 28.0 | 42.7 |
| lesson_memory | 20.0 | 78.0 | 24.0 | 40.7 (-2.0) |
| contrastive_error | 13.3 | **82.0** | 20.0 | 38.4 (-4.3) |

## Analysis
- **lesson_memory**: Lessons consumed prompt space but were too vague to be actionable. Tied on USPTO, lost 2% on Symptom2Disease, lost 4% on LawBench. Extra LLM calls during learning added cost without benefit.
- **contrastive_error**: Won on Symptom2Disease (+2%) where inputs are short, but "wrong->correct" format takes ~50% more chars per example. On USPTO/LawBench with long examples, fewer total examples fit, causing regressions (-6.7% and -8%).

## Takeaway
Contrastive format helps when examples are short (Symptom2Disease), but character-per-example efficiency matters when inputs are long. LLM-synthesized lessons didn't provide enough signal. Future systems should focus on smarter example SELECTION (not format changes) and on addressing exact-match failures in LawBench where the model gets the right category but uses informal names.
