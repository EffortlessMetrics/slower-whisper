# Common Voice English selection

The repository includes [15 example rows](../benchmarks/datasets/asr/commonvoice_en_smoke/selection.csv) and a [manifest template](../benchmarks/datasets/asr/commonvoice_en_smoke/manifest.json). The example names do not identify downloadable provider recordings. Use this selection to exercise the preview, or supply your own authorized selection and the corresponding audio to measure recognition.

## Access and handling

Consult [Common Voice](https://commonvoice.mozilla.org/) for current access terms. Use a release and language you are authorized to process, respect distribution restrictions and never attempt to identify contributors. Credit Ardila et al., *Common Voice. A Massively-Multilingual Speech Corpus* (LREC 2020). The example metadata refers to English version 17.0. Update the version, source, license, split and counts in your private copy to match the actual data.

## Stage a private copy

Use a fresh location outside the checkout. The following commands use `mktemp` for a disposable example. Choose a private persistent directory instead if you need to keep the selection.

```bash
work=$(mktemp -d)
export SLOWER_WHISPER_BENCHMARK_FIXTURES="$work/fixtures"
export SLOWER_WHISPER_BENCHMARKS="$work/corpora"
mkdir -p "$work/fixtures/datasets/asr" "$work/corpora/commonvoice_en_smoke"
cp benchmarks/manifest_schema.json "$work/fixtures/"
cp -R benchmarks/datasets/asr/commonvoice_en_smoke "$work/fixtures/datasets/asr/"
```

Use one of these CSV formats in the private copy of `selection.csv`. The snippets illustrate the field names.

```csv
clip_id,expected_transcript
local_one,Please send the revised schedule.
```

```csv
path,sentence
clips/recording_one.mp3,Please send the revised schedule.
```

- Set `meta.sample_count` to the number of rows. Keep IDs unique and reference text nonempty. Preserve the order when repeating a benchmark.
- Store `local_one.wav` or `local_one.mp3` in `$SLOWER_WHISPER_BENCHMARKS/commonvoice_en_smoke/` for the first example. For the second, provide `recording_one.wav` or the original `recording_one.mp3`. The reader looks for WAV first.
- The optional source helper can generate a provider selection or stage named paths only when the selected provider still exposes that release, the optional dataset client supports it and you have accepted the terms. The default example IDs never trigger a network search.

## Check the selection

From the checkout, run the following using Python 3.12 or 3.13.

```bash
python benchmarks/scripts/stage_commonvoice.py --verify
uv run --locked slower-whisper benchmark --track asr --dataset commonvoice_en_smoke --dry-run
uv run --locked python scripts/fetch_datasets.py verify --dataset commonvoice_en_smoke
```

The first command uses only the standard library and does not create a cache or download data. The preview can show a valid selection with missing recordings. Verification and scoring require the selected recordings. A missing first row cannot silently move a limit to the next row. The reader checks the CSV length and unique IDs across all rows, then verifies the files selected by `--limit`. Inline manifests resolve audio relative to the manifest and verify `sha256` or `audio_sha256` when declared.

If you want to freeze a complete selection, run `python benchmarks/scripts/stage_commonvoice.py --verify --update-manifest` against your private copy. It records per-clip SHA-256 values under `sample_source.audio_sha256`. A partial or changed set fails before the manifest is replaced. Keep the CSV, hashes and references with the authorized recordings. Local hashes describe your exact selection and cannot establish the origin of the recording.

## Run

Install the ASR scoring dependency via the locked dev environment. To start with just two rows, run the following.

```bash
SLOWER_WHISPER_MODEL=base SLOWER_WHISPER_DEVICE=cpu SLOWER_WHISPER_COMPUTE_TYPE=float32 \
uv run --locked --extra dev slower-whisper benchmark run --track asr \
  --dataset commonvoice_en_smoke --limit 2 --output "$work/commonvoice.json"
```

The [receipt](BENCHMARKS.md#output-format) marks this as smoke evidence. Report only the rows actually evaluated. The result cannot support an estimate for the full Common Voice corpus.
