# Repaired common-ground pilot: development rerun

This branch is a **candidate rerun**, not a report of improved model scores. Historical notebooks, predictions and scores are unchanged.

## What changed

- `agreement_state.py` maintains an explicit **ACTIVE** referent for each label and keeps PENDING, REJECTED and SUPERSEDED alternatives separate. A pending proposal cannot overwrite an accepted meaning. The active state is displayed before the history.
- `run_agreement_tests.py` replaces brittle seven-field free-form LLM extraction with a two-stage pipeline: an **explicit-pattern, pilot-only** candidate detector identifies proposal/reply pairs, and Qwen classifies only acceptance status (C, R, P) through restricted next-token logits. Candidate detection is a template-specific engineering scaffold, **not** a general natural-dialogue grounding extractor.
- A query-blind incremental **neutral recursive prose** baseline joins grounding-aware prose and predicted structured memory. The separate oracle state is diagnostic only. Memory is updated every six turns and constrained to 128/256/512 tokens (as counted by the Qwen tokenizer).
- `score_predictions.py` uses all expected cases in accuracy denominators; missing and invalid predictions count as incorrect. It reports false agreement over all unresolved cases and over valid-only cases separately.
- `tests/` includes regression tests for state transitions, pending revisions, duplicate events, memory limits, proposal detection, and scoring.

## Local verification (no GPU required)

```bash
python -m unittest discover -s tests -v
python run_agreement_tests.py --data pilot_development.jsonl --dry-run --families 80
```

The dry run verifies 320 dialogues, 1,600 detected proposal/reply pairs, and the correct **oracle active referent** for every dialogue. This does not test Qwen's actual classification or answering performance.

## GPU rerun

Install compatible PyTorch, transformers, accelerate and bitsandbytes; use a CUDA GPU. The model checkpoint is pinned to the same Qwen2.5-7B-Instruct revision as the original pilot.

```bash
python run_agreement_tests.py --data pilot_development.jsonl \
  --output rerun_smoke --families 4 --budget 256 --batch-size 4
python score_predictions.py rerun_smoke/predictions_256.jsonl

python run_agreement_tests.py --data pilot_development.jsonl \
  --output rerun_256 --families 80 --budget 256
python score_predictions.py rerun_256/predictions_256.jsonl
```

**Review the smoke run first.** Check oracle reference resolution and status classification agreement with gold events, then predicted state versus grounded prose. Measure actual memory tokens and update cost. Do not overwrite historical outputs or claim a method improvement before rerunning.

## Limitations / next research steps

1. Candidate detection depends on the current v0.1 templated language. Evaluate separately with human-written dialogue and new proposal templates; do not mistake its current coverage for generalizable NLP performance.
2. The new Qwen next-token classifier and answer prompts remain **GPU-unverified**. The implementation could still require debugging.
3. The synthetic pilot is development data. Human annotation, a held-out family split, and fresh matched paraphrases are needed before drawing research conclusions.
4. The published BM25 baseline and original recursive-summary reproduction are still outstanding. The new neutral recursive prose is a comparable local baseline, not automatically a reproduction of published results.
5. Matching maximum memory budgets does not match actual retained lengths; report both accuracy and actual memory size.

### Existing results that prompted this change

The previous free-form event extractor matched only 79/1,600 gold events exactly (4.9% recall) with 1,078 unparsable lines. The earlier row-based oracle state was also regularly misinterpreted by the answerer. These are engineering problems to isolate—not evidence that common-ground memory intrinsically fails.
