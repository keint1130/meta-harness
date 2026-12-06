# Iteration 20 proposal
- Scope: one dataset, 200 train / 50 val, seed 42; outer loop alone runs benchmarks.
- History: all 57 candidate records reviewed; answer_bridge_memory remains the 50% frontier.
- Iteration 19: local_simplex_memory 46%, bundle_lattice_memory 44%, order_consensus_memory 46%; missing post-eval report supplied.
- Traces expose training checkpoints and aggregate validation, without individual validation predictions; training mistakes cannot be inferred from offline train_acc=0.
- Recent iterations repeatedly used retrieval normalization, generated advice, and component evidence changes; primary axes here are E, D, and A.
- All three candidates were copied from answer_bridge_memory and edited; config.yaml and existing systems were not changed.

## Hypotheses and self-critique
- prototype_prune_memory (exploitation, E): global source-group deletion preserving every training-neighbor target decision and component coverage will exceed 50% val by reducing redundant source mass.
- Novelty: unlike prefix admission_gate_memory, this retroactively deletes groups only after auditing all source-excluded queries; full archive and IDF remain available, while component prototypes use the surviving sources. This changes consolidation, not a pool-size constant.
- Risk: preserving a nearest-neighbor decision, including a wrong one, does not certify component-centroid ranking or answer correctness; consolidation adds quadratic local work when caches rebuild.
- source_patch_memory (exploitation, D): reversible evidence copy/slice programs plus breadth-before-upgrade allocation will exceed 50% val by retaining more grounded context under the same cap.
- Novelty: source substrings can be copied from an earlier literal quote with intervening literal edits, preserving separate complete-answer provenance; unlike answer phrase dictionaries, this encodes source evidence. It combines source sharing with a new source-delta representation rather than changing quotation lengths.
- Risk: models may misread slice programs. Exact sharing dominated prototype savings; cross-source patches saved only 42 characters over 200 complete inputs. Literal fallback is mandatory when coding does not save space.
- anonymous_review_memory (exploration, A): anonymous target-field applicability review before a named final solver will exceed 50% val by delaying canonical-name anchoring.
- Novelty: unlike named semantic ranking or a compiled decision ledger, the first call reviews opaque component IDs; the final call receives fallible named advice, retains freeform answers, and can reject every review judgment. Quotes may themselves contain target words, so full semantic blinding is not claimed.
- Risk: two calls increase total input/output work; reserved advice space reduces final evidence breadth; valid schema and exact quotations do not establish semantic correctness.

## Prototypes and validation
- Temporary scripts in C:/tmp exercised actual training-log checkpoint examples; each candidate compared three mechanism variants before implementation.
- Pruning: coverage-only / currently-correct-only / all-behavior retained 112 / 128 / 152 sources with 51% / 69% / 100% full-neighbor decision agreement. The chosen variant preserves all 134 components and archives 48 sources.
- Coding: exact-copy / one-block / multi-block all reduced 19,725 fragment characters to 17,021; complete-source variants used 103,533 / 103,515 / 103,491 characters respectively. All decoded exactly; choose conditional multi-block coding with literal fallback.
- Review: partial / complete / complete-plus-exact-quote variants rejected 1 / 3 / 4 of four malformed ballots; choose the fully checked protocol.
- Three training-source mock probes admitted 89/88/89 pruned cards and 109/109/109 coded cards versus the bridge's 87/87/86. Coded prompts had 13/14/15 patches saving 2151/2320/2577 quote characters; no complete-source upgrades fit in these three probes.
- Anonymous review used two mocked calls with memory lengths 18758/18891/18948 then 29957/29962/29958; no phase-specific token or dollar-cost inference is made from these character counts.
- Literal-only JSON control fits 100/100/101 cards, versus 109/109/109 with coding: copying adds 9/9/8 cards beyond the format-only improvement. See iteration_020_validation.json.
- All three required uv imports and 14 focused checks passed, covering cold start, discovery, verified learning, checkpoints, parallel prediction, caps, exact copy decoding, group pruning, malformed reviews, wrapper exclusion, and optional-call failure.
- Prototype metrics and validation JSON are retained beside this report; temporary scripts are removed after checks. No benchmarks, real model inference, validation inputs, or held-out test artifacts were used.
