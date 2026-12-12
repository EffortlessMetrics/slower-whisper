# CALLHOME English setup

The [CALLHOME English manifest](../benchmarks/datasets/diarization/callhome-english/manifest.json) describes a target selection of 20 telephone calls for speaker diarization. There are no licensed recordings, speaker identities or reference labels in this repository.

## Access

Obtain [CALLHOME American English Speech, LDC97S42](https://catalog.ldc.upenn.edu/LDC97S42) from the Linguistic Data Consortium. Confirm which recordings, annotations and uses your agreement covers. Separate annotation products can have their own terms. Cite the LDC catalog entry and the reference source. Keep all corpus material and private selections outside the checkout.

## Local selection

Under `$SLOWER_WHISPER_BENCHMARKS`, normally `~/.cache/slower-whisper/benchmarks`, prepare the following layout. `call01` is an example local identifier.

```text
diarization/callhome-english/
  audio/call01.wav
  rttm/call01.rttm
  splits/test.txt
```

1. Prepare one mono WAV per conversation. Retain the 8 kHz source rate for telephone audio. If the release separates the two sides, mix them without shifting either timeline. Document the channel mapping and conversion.
2. Convert the authorized speaker annotations to one RTTM file per conversation. Use the local ID as the recording field. Represent simultaneous speech with overlapping turns. The fourth and fifth fields are start and duration in seconds.
3. Put one ID per line in `splits/test.txt`. The selection is ordered. For a local subset, report the actual number of calls and keep the exact list with your results.

```text
SPEAKER call01 1 1.000 2.500 <NA> <NA> A <NA> <NA>
SPEAKER call01 1 3.200 1.400 <NA> <NA> B <NA> <NA>
```

## Verify and evaluate

Run the following commands from the repository root.

```bash
uv sync --locked --extra dev
uv run --locked python scripts/fetch_datasets.py verify --dataset callhome-english
uv run --locked slower-whisper benchmark --track diarization --dataset callhome --dry-run
```

The first check validates the complete local selection. The preview accepts either `callhome` or `callhome-english`. A missing recording, missing annotation, duplicate ID or invalid turn stops evaluation. Explicit split files prevent accidental mixing of development and test calls.

After [configuring the model](SPEAKER_DIARIZATION.md) and confirming permission to process these recordings, use the following command.

```bash
uv run --locked --extra dev --extra diarization slower-whisper benchmark run \
  --track diarization --dataset callhome --output benchmark-results/callhome.json
```

Inspect the backend, evidence type and measurement status in the [result receipt](BENCHMARKS.md#output-format). DER and JER are percentages. A simulated run only checks the integration. For an openly available alternative, use the committed [synthetic fixtures](../benchmarks/DATASETS.md#included-fixtures).
