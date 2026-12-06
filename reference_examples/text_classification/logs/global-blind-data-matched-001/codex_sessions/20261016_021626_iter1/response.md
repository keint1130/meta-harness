Implemented exactly three candidates and wrote [pending_eval.json](C:/Users/keinf/vscode/MoHarness/meta-harness/reference_examples/text_classification/logs/global-blind-data-matched-001/proposer_view/text_classification/pending_eval.json).

- [similarity_retrieval.py](C:/Users/keinf/vscode/MoHarness/meta-harness/reference_examples/text_classification/logs/global-blind-data-matched-001/proposer_view/text_classification/agents/similarity_retrieval.py): IDF-weighted example retrieval.
- [correction_memory.py](C:/Users/keinf/vscode/MoHarness/meta-harness/reference_examples/text_classification/logs/global-blind-data-matched-001/proposer_view/text_classification/agents/correction_memory.py): retrieves prior mistakes alongside their corrections.
- [coverage_memory.py](C:/Users/keinf/vscode/MoHarness/meta-harness/reference_examples/text_classification/logs/global-blind-data-matched-001/proposer_view/text_classification/agents/coverage_memory.py): balances relevance with example diversity and answer frequency.

All three passed `py_compile`; the manifest parsed as valid JSON. No benchmarks were run.

CANDIDATES: similarity_retrieval, correction_memory, coverage_memory