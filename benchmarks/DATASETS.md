# Benchmark datasets

From a checkout with Python 3.12 or 3.13, preview a selection before you run a model. Preview reads metadata, checks staged inputs and prints up to five selected IDs. It never downloads a corpus, sends a transcript to a provider or loads a model.

```bash
uv sync --locked --extra dev
uv run --locked python scripts/fetch_datasets.py validate
uv run --locked slower-whisper benchmark list
uv run --locked slower-whisper benchmark --track asr --dataset smoke --limit 10 --dry-run
uv run --locked slower-whisper benchmark --track asr --dataset librispeech-test-clean --dry-run
```

A valid manifest can describe a corpus you have not installed. Check the staged count. `verify` checks the whole selected set. A preview with `--limit 1` exercises only the first selection. The [CLI guide](../docs/BENCHMARKS.md) explains how to score it and read the resulting receipt.

## Included fixtures

All five sets are synthetic. See each manifest for its license and the SHA-256 digests of its inputs. The ASR and streaming tracks read the same audio in the same order.

| Manifest ID | Track | Selection | What it exercises |
| --- | --- | --- | --- |
| [asr-smoke](datasets/asr/smoke/manifest.json) | ASR and streaming | 3 recordings, 21.144 s | English TTS at 8 and 16 kHz, including a narrowband call |
| [diarization-smoke](datasets/diarization/smoke/manifest.json) | Diarization | 3 recordings | Two synthetic voices with RTTM turns |
| [diarization-smoke-tones](datasets/diarization/smoke_tones/manifest.json) | Diarization | 3 recordings | Turn boundaries and overlap |
| [emotion-smoke](datasets/emotion/smoke/manifest.json) | Emotion | 3 recordings, 9 s | Classifier input and scoring on tones with assigned labels |
| [semantic-smoke](datasets/semantic/smoke/manifest.json) | Semantic | 5 scripted conversations | Segmented transcripts, topic, risk and action labels, and reference summaries |

The CLI name `smoke` resolves within a track. The diarization tone set also accepts `smoke_tones`. Stub diarization checks scoring mechanics. Tone labels are fixture expectations. Neither supports a real-world quality claim.

## OpenSLR downloads

[LibriSpeech](../docs/LIBRISPEECH_SETUP.md) contains English audiobook speech. All four evaluation splits support both ASR and streaming. Credit Panayotov et al. and follow [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The installer checks archive length and SHA-256, validates every recording and transcription pair and retains a local digest index for later checks.

| Manifest ID | Recordings | Speakers | Compressed bytes |
| --- | ---: | ---: | ---: |
| [librispeech-test-clean](datasets/asr/librispeech-test-clean/manifest.json) | 2,620 | 40 | 346,663,984 |
| [librispeech-test-other](datasets/asr/librispeech-test-other/manifest.json) | 2,939 | 33 | 328,757,843 |
| [librispeech-dev-clean](datasets/asr/librispeech-dev-clean/manifest.json) | 2,703 | 40 | 337,926,286 |
| [librispeech-dev-other](datasets/asr/librispeech-dev-other/manifest.json) | 2,864 | 33 | 314,305,928 |

```bash
python scripts/setup_benchmark_datasets.py setup librispeech-test-clean
python scripts/fetch_datasets.py verify --dataset librispeech-test-clean
```

## Separately staged inputs

Obtain permission and the correct release from each provider. Keep recordings and identifying metadata outside the repository. The counts below describe the catalog or a target selection. A local subset can differ. Record the release, selected IDs, channel processing, annotation source and any exclusions alongside the run.

| Setup | Manifest | Catalog scope | Access and attribution |
| --- | --- | --- | --- |
| [AMI](../docs/AMI_SETUP.md) | [ami-headset](datasets/diarization/ami-headset/manifest.json) | 16 default meetings | Check the AMI distribution terms and cite Carletta et al. |
| [CALLHOME](../docs/CALLHOME_SETUP.md) | [callhome-english](datasets/diarization/callhome-english/manifest.json) | 20-call target | LDC97S42 and the applicable LDC agreement |
| [LibriCSS](../docs/LIBRICSS_SETUP.md) | [libricss](datasets/diarization/libricss/manifest.json) | About 10 hours | Follow the distribution terms and cite Chen et al. |
| [IEMOCAP](../docs/IEMOCAP_SETUP.md) | [iemocap](datasets/emotion/iemocap/manifest.json) | 10,039 clips before exclusions | USC SAIL agreement and Busso et al. |
| [Common Voice](../docs/COMMONVOICE_SETUP.md) | [commonvoice_en_smoke](datasets/asr/commonvoice_en_smoke/manifest.json) | 15 example rows | Supply a licensed selection with matching audio. The examples carry no measured quality claim. |

The manual checks establish local audio and reference pairing. They cannot certify the provider's release or a license grant. For example, run `uv run --locked python scripts/fetch_datasets.py verify --dataset callhome-english` after installing your own calls and reference turns.

## Locations and identity

- `SLOWER_WHISPER_BENCHMARK_FIXTURES` points to the versioned `benchmarks` directory with `datasets`, `data` and `manifest_schema.json`. An installed package needs a separately staged copy.
- `SLOWER_WHISPER_BENCHMARKS` points to external corpora. By default the path is `$SLOWER_WHISPER_CACHE_ROOT/benchmarks` or `~/.cache/slower-whisper/benchmarks`.
- `SLOWER_WHISPER_BASELINES` selects the reference directory for local experiments.

The receipt records the manifest digest when applicable and a separate digest of the ordered inputs actually evaluated. The latter changes with audio, identifiers, labels or sample order. See the [manifest contract](../docs/DATASET_MANIFEST.md) and [baseline guide](baselines/README.md).
