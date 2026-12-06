# Common-ground memory rerun — development pilot, 256 tokens

These are the **unaltered files** from the uploaded `common_ground_rerun_results.zip`, committed alongside the experimental pipeline on branch `fix/common-ground-pilot-pipeline`. The previous experiment artifacts in the repository are preserved.

## Run configuration

- Qwen2.5-7B-Instruct, revision `a09a35458c702b33eeacc393d103063234e8bc28`.
- 256-token **maximum** stored-memory budget; actual retained token lengths vary across methods.
- 80 development scenario families = 320 dialogues, each with 3 questions, for the full pilot.
- Four methods: neutral recursive prose, grounding-aware prose, predicted structured agreement state, and diagnostic oracle agreement state.
- Smoke run: 4 families = 16 dialogues.
- The ZIP's CRC check passed and each committed raw artifact was matched byte-for-byte against the archive. See `SHA256SUMS`.

## Full-pilot headline results (320 dialogues)

| Method | Factual recall | Reference resolution | Grounding status | Mean memory tokens |
| --- | ---: | ---: | ---: | ---: |
| Neutral recursive prose | 31/320 (9.7%) | 165/320 (51.6%) | 90/320 (28.1%) | 63.54 |
| Grounding-aware prose | 69/320 (21.6%) | 178/320 (55.6%) | 108/320 (33.8%) | 103.58 |
| Predicted agreement state | 222/320 (69.4%) | 236/320 (73.8%) | 172/320 (53.8%) | 141.51 |
| Oracle agreement state | 231/320 (72.2%) | 240/320 (75.0%) | 201/320 (62.8%) | 142.53 |

Agreement-status classification: **1,512/1,600 = 94.5%** exact synthetic-event statuses. The template-specific detector supplied proposal/reply pairs; this figure **does not measure general natural-language proposal detection**.

Reference-resolution performance is uneven. Predicted agreement state scores 37/80 accepted and 39/80 revised examples, versus 80/80 rejected and 80/80 unresolved. The oracle has the same pattern (40/80 accepted, 40/80 revised, 80/80 rejected and unresolved). Zero observed false agreement is therefore accompanied by substantial **unnecessary abstention**, not perfect common-ground tracking.

## Smoke-run scoring caveat

The uploaded `rerun_smoke/scores.txt` is preserved **verbatim**, but its scorer used the complete 320-dialogue answer key as the denominator although only **16 dialogues** (48 questions per method) were submitted. **Do not quote its percentages.** Correct reference-resolution fractions from the submitted smoke predictions are:

- Neutral recursive prose: 7/16 (43.75%)
- Grounding-aware prose: 9/16 (56.25%)
- Predicted agreement state: 10/16 (62.5%)
- Oracle agreement state: 10/16 (62.5%)

Smoke-run status classification is 77/80. The full-pilot `rerun_256/scores.txt` reports complete coverage (960 submitted questions for each method) and does not have the smoke-subset denominator issue.

## Interpretation and limitations

These are **development-pilot** observations, not held-out or human-validated results. The strong structured-state improvement relative to prose is preliminary: the methods use different *actual* memory lengths and the oracle interpretation remains weak on accepted and revised conventions. The proposed method is not yet a general-purpose conversational grounding extractor. Next: correct the oracle answering prompt / active-state resolver, evaluate a matched-length sensitivity analysis, and validate human-written held-out conversations.

## Files

- `rerun_smoke/`: metadata, predictions, incremental memory logs and original scores for 16 dialogues.
- `rerun_256/`: the corresponding outputs for all 320 development dialogues.
- `SHA256SUMS`: SHA-256 of every raw artifact, relative to this directory.

Do not treat these results as a finalized research finding; do not overwrite them when conducting further reruns.
