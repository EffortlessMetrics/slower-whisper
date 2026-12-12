# Dataset manifest contract

Keep one versioned `manifest.json` in `benchmarks/datasets/<track>/<dataset>/`. The [JSON Schema](../benchmarks/manifest_schema.json) uses draft 2020-12. The manifest describes the inputs. A [benchmark result](BENCHMARKS.md#output-format) records the actual selection and measurements. The [dataset inventory](../benchmarks/DATASETS.md) lists all supported IDs, access requirements and setup guides.

## Quick start

From a checkout with Python 3.12 or 3.13, use the development environment for schema checks, preview and scoring.

```bash
uv sync --locked --extra dev
uv run --locked python scripts/fetch_datasets.py list
uv run --locked python scripts/fetch_datasets.py validate
uv run --locked python scripts/fetch_datasets.py fetch --smoke
uv run --locked python scripts/fetch_datasets.py verify --dataset asr-smoke
uv run --locked slower-whisper benchmark run --track streaming --dataset smoke --limit 1 --dry-run
```

`fetch --smoke` checks the bundled fixtures. It leaves separately licensed data alone. `validate` checks catalog metadata and download declarations without requesting a model or corpus. `verify` checks the staged files. The preview uses the same readers and ordered selection as the runner.

## Required fields

| Field | Meaning |
| --- | --- |
| `schema_version` | Integer `1`. A breaking format change requires a new version and migration plan. |
| `id` | Unique lowercase identifier. The CLI also accepts historical aliases such as `ami` for `ami-headset`. |
| `track` | Owning track, matching the containing directory. Streaming reuses ASR or meeting recordings. |
| `split` | `train`, `dev`, `test` or `smoke`. An archive such as `librispeech-test-clean` identifies its specific split in the ID and extraction path. |
| `source` | Source name. Supply the upstream URL, release and citation where available. |
| `license` | ID and name. Include applicable access and redistribution conditions and a link to the terms. |
| `meta` | Creation date and sample count. Document units, selection rules and the scope of totals. |

A committed fixture's count is exact. For an external corpus, distinguish the full catalog size, the target subset and the number of pairs actually scored. An ID or license entry confers no access rights.

## Explicit samples

For audio, see [ASR smoke](../benchmarks/datasets/asr/smoke/manifest.json) or [diarization smoke](../benchmarks/datasets/diarization/smoke/manifest.json). Each entry in `samples` has a unique `id` and an `audio` path relative to the manifest. Bundled recordings include a lowercase SHA-256 digest of the audio bytes, duration in seconds, language and source. Document the default audio format. Use a per-sample `sample_rate` for exceptions.

[Semantic smoke](../benchmarks/datasets/semantic/smoke/manifest.json) uses text inputs. Each row names a `transcript` and `gold` file with `transcript_sha256` and `gold_sha256`. Use matching file stems and a gold `meeting_id` equal to the sample ID. The reader verifies digests, the gold schema, the reference summary and all segment references before scoring. See the [semantic benchmark guide](SEMANTIC_BENCHMARK.md).

| Track | Reference and verification |
| --- | --- |
| ASR | `reference_transcript` and `sha256`. Use a nonempty transcript in the language of the recording. |
| Streaming | The same ASR recordings and references, or explicitly staged meeting audio. Latency and throughput are measured at run time. |
| Diarization | `reference_rttm`, `audio_sha256` and `rttm_sha256`. Use one recording ID per file. Each RTTM speaker row supplies a start and a positive duration in seconds. |
| Emotion | `emotion_label` and `sha256`. The included labels are assigned to synthetic tones. |

The reader verifies selected fixture hashes before inference. Missing files, duplicate selected IDs or mismatched references stop the run. A partial selection cannot silently skip an unavailable recording and substitute another.

## Discovered samples

Use an empty `samples` list when recordings live outside the checkout. The following discovery methods are in use.

- [LibriSpeech](LIBRISPEECH_SETUP.md) uses the default HTTP download method with an official URL, `size_bytes`, `sha256` and `extraction_path`. The installer validates the archive and each chapter. It records a per-file index. A later `verify` rechecks the index, every recording and transcript, pair counts and speaker totals.
- [AMI](AMI_SETUP.md), [CALLHOME](CALLHOME_SETUP.md) and [LibriCSS](LIBRICSS_SETUP.md) describe an ordered local selection under `splits/`. Use the same ID for audio and RTTM. Named split files take precedence over directory enumeration. A directory with no split files can serve as one local test selection.
- [IEMOCAP](IEMOCAP_SETUP.md) uses session folders and tab-separated consensus rows. The reader orders recordings by session and path and omits explicit no-consensus clips.
- [Common Voice](COMMONVOICE_SETUP.md) uses `sample_source.method` set to `selection_file` and a CSV path in `sample_source.file`. A private selection can include `sample_source.audio_sha256`, a map of clip IDs to file hashes.

Download authorization and annotation provenance remain the operator's responsibility. For manually staged material, verification checks the selected local files and references. It cannot certify a provider's complete release. Keep private IDs, licenses and recordings outside version control.

## Portable paths and results

`SLOWER_WHISPER_BENCHMARK_FIXTURES` points to the root containing `manifest_schema.json`, `datasets/` and `data/`. The source tree supplies it by default. Use a separate copy when running an installed wheel. `SLOWER_WHISPER_BENCHMARKS` points to the external corpus directory. It overrides `$SLOWER_WHISPER_CACHE_ROOT/benchmarks`.

A receipt includes the digest of the applicable manifest and a separate digest over the ordered samples and reference content. A local selection with no corresponding manifest can still be identified by its sample digest. Input limits, compute settings and the actual backend matter when comparing results. Historical `expected_baseline` values in a manifest have no gating authority. Use a [retained reference](../benchmarks/baselines/README.md) and the [CI replay instructions](CI_CHECKS.md#inspect-the-evidence).

## Adding a dataset

1. Check licensing and source attribution. Choose a stable ID and create the manifest. Keep full corpora out of the package and repository.
2. Implement the reader in `transcription/benchmarks.py` or a dedicated benchmark module. Add manifest resolution, inventory metadata and accepted CLI names. Reuse the reader for preview and evaluation.
3. For downloads, obtain the original digest and size independently. Verify the archive before extraction. Test interruption, incomplete selections and replacement of a previously verified copy.
4. Add an inventory entry, setup instructions and tests for correct selection and rejection of broken inputs. A model-free preview must work from a clean installation with the catalog staged separately.

```bash
uv run --locked pytest -q tests/test_dataset_manifests.py tests/test_benchmark_inventory.py \
  tests/test_benchmark_staging.py tests/test_benchmark_selection.py
```
