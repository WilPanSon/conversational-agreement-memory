# Preserving Conversational Agreements under Memory Compression

Research proposal, synthetic development pilot, Colab notebooks, and experiment results.

- [Research proposal](Preserving_Conversational_Agreements_under_Memory_Compression.pdf)
- [Pilot dataset and scoring instructions](PILOT.md)
- [Full-history notebook](qwen_colab_baseline.ipynb) and [scores](qwen_colab_scores.txt)
- [Extractive memory notebook](qwen_compressed_memory.ipynb) and [paired comparison](qwen_compressed_comparison.txt)
- [Agreement memory notebook](agreement_memory_tests.ipynb), [scores](agreement_tests_scores.txt), and [paired comparison](agreement_tests_comparison.txt)

- [Gold-record diagnostic notebook](gold_readout.ipynb), [matched scores](gold_readout_scores.txt), and [extractor failure audit](agreement_failure_audit.txt)

## December 5 follow-up

- [Colab notebook](agreement_followup.ipynb) and [run metadata](followup_metadata.json)
- [Development results and paired comparisons](followup_development_scores.txt) and [scores by condition](followup_scores_by_condition.txt)
- [48-dialogue gold-record instruction test](followup_gold_scores.txt)
- [Qwen predictions](followup_predictions.jsonl), [deterministic readout](followup_deterministic.jsonl), [gold-record predictions](followup_gold_predictions.jsonl), and [compressed memory traces](followup_traces.jsonl.gz)

At a 256-token memory cap, structured memory with Qwen reached **83.8%** reference resolution versus **58.4%** for grounding-aware prose. A deterministic lookup of the same predicted state reached **92.2%**. Earlier full-history and extractive runs reached **85.6%** and **80.0%**, respectively. When the original agreement stayed active, Qwen answered 44 of 80 cases correctly from structured memory versus 64 of 80 with deterministic lookup.

The follow-up uses proposal-detection rules tailored to the pilot templates, and the structured condition uses a field-specific answering instruction. The paired gain compares the combined systems on development data.

Reproduce the follow-up reports from the archived results:

```sh
python3 score_followup.py gold
python3 score_followup.py development
```

Open the notebooks in Colab and select a GPU runtime. The agreement-memory Python script is the notebook's experiment body. The archived agreement predictions predate the state-transition fix. Their score report was regenerated from the original predictions to show both false-agreement denominators.

The pilot contains 320 template-generated dialogues from 80 development families. The notebook experiments use the same frozen Qwen2.5-7B-Instruct checkpoint. The answer key and oracle states support offline scoring and diagnosis.

Score predictions with the answer key in this directory:

```sh
python3 score_predictions.py agreement_tests_predictions.jsonl
```
