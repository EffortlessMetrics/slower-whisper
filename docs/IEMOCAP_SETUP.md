# IEMOCAP emotion evaluation

[IEMOCAP](https://sail.usc.edu/iemocap/) contains five sessions of scripted and improvised dialogues. The [manifest](../benchmarks/datasets/emotion/iemocap/manifest.json) records roughly 12 hours and 10,039 utterances before exclusions. The number of scored clips depends on the release, agreement labels and sample limit.

## Access and layout

Request access from [USC SAIL](https://sail.usc.edu/iemocap/iemocap_release.htm) and follow the signed agreement. Keep audio, text and speaker data in authorized storage. Cite Busso et al., *IEMOCAP. Interactive emotional dyadic motion capture database* (2008).

Place the release under `$SLOWER_WHISPER_BENCHMARKS/iemocap`, normally `~/.cache/slower-whisper/benchmarks/iemocap`. Keep the provider's original folder names. The reader uses the sentence-level WAV files and the dialogue-level consensus tables.

```text
iemocap/
  Session1/
    sentences/wav/Ses01F_impro01/Ses01F_impro01_F000.wav
    dialog/EmoEvaluation/Ses01F_impro01.txt
  Session2/
  Session3/
  Session4/
  Session5/
```

A dialogue name can contain underscores. Only the final utterance suffix is removed. A clip named `Ses01F_script01_1_F000.wav` therefore uses `Ses01F_script01_1.txt`. The reader indexes each dialogue once and looks up the exact ID in the second tab-separated field. A prefix match would assign the wrong label.

## Labels

The third field supplies the consensus label. The table shows the normalization used for evaluation.

| Code | Label | Code | Label |
| --- | --- | --- | --- |
| `ang` | angry | `exc` | excited |
| `hap` | happy | `fru` | frustrated |
| `sad` | sad | `fea` | fearful |
| `neu` | neutral | `sur` | surprised |
| `dis` | disgusted | `oth` | other |

An explicit `xxx` means no consensus. The reader excludes those rows before applying the limit. A missing reference, duplicate consensus row or empty recording is an input error. The classifier's label set may differ from this vocabulary. Report the model and mapping when publishing any aggregate.

## Validation and scoring

Run the following from the repository root.

```bash
uv sync --locked --extra dev
uv run --locked python scripts/fetch_datasets.py verify --dataset iemocap
uv run --locked slower-whisper benchmark --track emotion --dataset iemocap --limit 5 --dry-run
```

The catalog calls the combined local evaluation selection `test`. There is no implicit train or development partition. Sessions are visited in numerical order, then clips in sorted path order. An early prefix can contain only one speaker or session. Use the full eligible selection for a corpus-level result and disclose exclusions.

```bash
uv run --locked --extra dev --extra emotion slower-whisper benchmark run \
  --track emotion --dataset iemocap --output benchmark-results/iemocap.json
```

The first model run may download weights. Check the [receipt and coverage](BENCHMARKS.md#output-format) for the actual model, device, number of predictions and any unavailable metrics. Accuracy and weighted F1 use the subset with both predictions and references.

For a model-free check of the installed reader, use `slower-whisper benchmark run --track emotion --dataset smoke --dry-run`. The included tones have assigned labels and cannot establish human emotion recognition quality.

## Labels and dimensional ratings

The classifier and the focused evaluator normalize `fear` to `fearful`, `disgust` to `disgusted`, `surprise` to `surprised` and `calm` to `neutral`. Other class names are compared directly. In particular, `excited` and `frustrated` stay distinct by default. This can count an unsupported class as a miss. The [focused evaluator](../benchmarks/EVALUATION.md#emotion-evaluation-eval_emotionpy) offers an explicit grouped analysis and saves the mapping in the result.

For dimensional scores, the fourth tab-separated field must contain three bracketed numbers from 1 to 5 in the order valence, activation and dominance. Activation is reported as arousal. Each selected clip is matched by its full ID. A missing, out-of-range or nonfinite rating invalidates a dimensional run. This does not prevent a categorical run on the same valid class labels.

The focused JSON retains the observed checkpoint fingerprint for each head under `benchmark_result.config.components`. The input digest includes the selected dimensional ratings only when they contribute to the evaluation. Record the session, grouping and number of valid clips with any score. A small local fixture exercises the evaluation path without establishing emotion recognition quality.
