# AMI Meeting Corpus setup

Use headset audio with reference turns for diarization, or locally annotated meetings for semantic evaluation. Both paths support an explicit ordered split. The [AMI manifest](../benchmarks/datasets/diarization/ami-headset/manifest.json) describes the repository's default 16-meeting test selection.

## Access and attribution

Obtain the recordings and annotations from the [AMI project](https://groups.inf.ed.ac.uk/ami/corpus/) under the [terms for your distribution](https://groups.inf.ed.ac.uk/ami/download/). The catalog records CC BY 4.0. Retain attribution, the release version and a description of any conversion or changes to annotations. Cite Carletta et al., *The AMI Meeting Corpus. A Pre-announcement* (2005).

## Headset audio and reference turns

Use Python 3.12 or 3.13. From the repository root, run the following to prepare the directory layout and missing split files.

```bash
uv sync --locked --extra dev
uv run --locked python scripts/setup_benchmark_datasets.py setup ami
```

This leaves existing selections untouched. Supply the authorized audio and annotations separately. The corpus root is `$SLOWER_WHISPER_BENCHMARKS`, normally `~/.cache/slower-whisper/benchmarks`. The setup command prints the resolved path.

```text
diarization/ami-headset/
  splits/test.txt
  splits/dev.txt
  audio/ES2002a.Mix-Headset.wav
  rttm/ES2002a.rttm
```

Use one meeting ID per line in the split file. Use a separate directory for a smaller subset so the original selection stays reproducible. Each ID needs one mono 16 kHz mix and one RTTM reference. `<id>.wav` is also accepted. Listing the same ID twice, mixing two audio files for an ID or requesting a missing split is an error.

For each reference turn, write the recording ID, channel, start in seconds, **duration** in seconds and speaker label in RTTM format. Keep overlapping speakers on separate rows, including speakers with identical boundaries. Here are two illustrative rows.

```text
SPEAKER ES2002a 1 0.250 1.700 <NA> <NA> A <NA> <NA>
SPEAKER ES2002a 1 1.300 1.200 <NA> <NA> B <NA> <NA>
```

Preserve original boundaries from the annotations. Do not use predictions from the model being evaluated as reference turns.

```bash
./scripts/verify_ami_setup.sh --track diarization
uv run --locked slower-whisper benchmark run --track diarization --dataset ami --dry-run
uv run --locked slower-whisper benchmark run --track streaming --dataset ami --limit 1 --dry-run
```

Verification checks the entire local test selection. The manifest ID `ami-headset` selects the headset layout for diarization or streaming. Use `ami` for legacy annotations. Streaming reads audio alone. Use `--split dev` for the development list or `--split all` to select all staged recordings in sorted order. An older layout without any split files is treated as one local test set.

## Annotated meetings

The semantic runner reads `ami/audio/<id>.wav`, `ami/annotations/<id>.json` and `ami/splits/<split>.txt` under the same corpus root. The mixed-headset filename also works here. Use your own reference transcript and summary. The excerpt below shows the structure of a single meeting file.

```json
{
  "transcript": "We will send the revised budget on Friday.",
  "summary": "The revised budget is due Friday.",
  "speakers": [
    {"speaker_id": "A", "start": 0.25, "end": 1.95},
    {"speaker_id": "B", "start": 1.30, "end": 2.50}
  ]
}
```

JSON turn times use start and **end** in seconds. A legacy grouping such as `{"id": "A", "segments": [{"start": 0.25, "end": 1.95}]}` also works in the speakers list. If both layouts are present, diarization and streaming prefer the staged headset directory. Semantic evaluation always reads annotated meetings. The [annotation guide](AMI_ANNOTATION_SCHEMA.md) explains how to check older files without changing them.

```bash
./scripts/verify_ami_setup.sh --track semantic --split test
uv run --locked slower-whisper benchmark run --track semantic --dataset ami --split test --dry-run
```

The shell command calls `python scripts/setup_benchmark_datasets.py verify ami`. With no track specified it checks diarization for headset or RTTM data and semantic references for annotated meetings without RTTM. Specify `--track diarization` for a meeting with speaker turns in JSON only. An incomplete selection fails before evaluation. See the [directory guide](AMI_DIRECTORY_LAYOUT.md) for troubleshooting.

## Scoring

For model-based diarization, install the diarization extra and follow the [model setup guide](SPEAKER_DIARIZATION.md). The benchmark scores the full recording. A stub result is marked simulated and cannot become a quality baseline. For local semantic tags, provide the gold labels described in the [benchmark guide](BENCHMARKS.md). Summary evaluation can transmit meeting text to a provider. Only use it with permission to share that content.

See the [dataset inventory](../benchmarks/DATASETS.md) for other corpora and the [manifest contract](DATASET_MANIFEST.md) for provenance.
