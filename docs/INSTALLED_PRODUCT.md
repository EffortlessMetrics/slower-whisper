# Installed product checks

The candidate targets Linux with Python 3.12 and 3.13. Install FFmpeg and libsndfile using your operating system package manager. Start with the base installation and add just the profiles needed by the application. For a candidate checkout, build and install its wheel to test unreleased changes. An index install selects the version available on that index.

```bash
python -m pip install slower-whisper
python -m pip install 'slower-whisper[api]'
python -m pip install 'slower-whisper[enrich-prosody,integrations]'
```

## What gets tested

[Installed Public Surface](../.github/workflows/artifact-installed-public-surface.yml) builds once and compares the wheel and sdist. Each row runs against each distribution in an independent environment outside the checkout. The acceptance scripts use isolated Python, check installed paths and run `uv pip check`. The base CLI and API application load before adding the test runner or the HTTP test transport.

| Install profile | First operation and scope |
| --- | --- |
| Base | Both console entry points, [a single-recording check](DOGFOOD_QUICKSTART.md) with real tiny CPU transcription and offline report replay, file and bytes transcription of silence with a controlled backend, validation using the shipped schema, keyword semantics, missing-SDK errors and the [migration wrapper](FASTER_WHISPER_MIGRATION.md). Base checks also write CSV, HTML, TextGrid and WebVTT and verify that a failed export preserves the last complete file. The prosody, full and enrich profiles reopen TextGrids through Praat. Speaker evaluation checks split validation, scoring and offline report replay using an injected encoder. The tiny CPU model checks file and PCM parity, direct window splits and whole versus fragmented session input. Both [streaming benchmark modes](BENCHMARKS.md#compare-streaming-modes) score the same labelled speech fixture and report actual inference work. |
| `api` | Application lifespan, readiness, Prometheus exposition, OpenAPI, REST upload, native PCM and file-only streaming engines, direct Python session revisions and model-free behavior, live WebSocket negotiation, reconnect, schema validation and deprecated batch SSE behavior. Requires FFmpeg. Controlled engines exercise the protocol. With `--real`, the live WebSocket test compares uninterrupted and resumed transcription with the tiny CPU model. |
| `enrich-basic` | Read a time-bounded waveform segment and check centered energy and pause measurements without a pitch or resampling library. |
| `enrich-prosody` | Check energy and pause measurements and measure pitch on a 220 Hz tone. Compare serial and concurrent results, then exercise opt-in cache reuse, bypass and invalidation. |
| `emotion` | Preprocess 8 and 16 kHz PCM and floats. Load two small local checkpoints through Transformers and verify scores against known projections. |
| `diarization` | Read a preloaded WAV with pyannote, compare 16,000 PCM samples and apply fixture turns to transcript segments. Real pyannote inference needs model access and a Hugging Face token. |
| `full` and its alias `enrich` | Audio enrichment, including prosody, emotion and diarization together. Install API, semantic providers and integrations separately. |
| `semantic-local` | Load dependencies, construct the local adapter and extract outcomes with a controlled completion. Model downloads and generation are separate. |
| `semantic-openai`, `semantic-anthropic` | The installed SDK builds requests and reads controlled HTTP responses in memory. Check model selection, tag normalization, outcome extraction and client cleanup. The base tests check [request limits and private text](LLM_SEMANTIC_ANNOTATOR.md#limit-cloud-requests) with a fake provider. Actual cloud calls send text to the provider and require credentials. |
| `integrations` | Import LangChain and LlamaIndex with warnings treated as errors. Convert both generated and saved passages into documents and check the cited segment IDs. |

If a reader is missing, install `slower-whisper[integrations]`. If an installed
reader fails to initialize, the original exception identifies the failure.
For a checkout, use `uv sync --locked --extra integrations` to reproduce the
versions used by the package checks.

The [local review walkthrough](ADVANTAGE_LAYER_QUICKSTART.md) runs nine
installed commands on the recording from the single-file check. It compares
the original transcript, stored rows, outcomes, redacted copy and retrieval
bundle with the model hub offline. The separate integration tests use an
in-memory HTTP transport for queue persistence and replay.

After the API checks, the runner adds `enrich-prosody` and sends the response
from `/transcribe` to `/enrich`. It checks word timestamps, confidence,
speaker labels and the original receipt. With `--real` it also runs the
recorded speech fixture through both endpoints using the tiny CPU model.

The base checks start fresh interpreters to test package imports and CLI
help, including `slower-whisper speakers register --help`. These paths
leave NumPy, the speaker registry and the streaming ASR adapter unloaded.
Normal imports such as `from transcription import SpeakerRegistry` load
the implementation on first use. Importing every public name with
`from transcription import *` loads all these features.

The runner copies the [redaction example](REDACTION.md) to the isolated
test directory. It checks that each base installation can run the script,
remove source text from word and speaker data, reject paths referring to the
input and handle overlapping detections in the library.

The base tests also cover transactional store imports, combined queries, CSV
and JSON Lines with over 10,000 rows and interrupted exports. After completing
the base checks, the runner adds PyArrow to exercise the optional Parquet
writer on empty and multi-batch inputs and verify the last record of a
100,003-row export. PyArrow is a separate install for users who need Parquet.
This check also runs without `--real`. A manual `--python 3.14` run selects
PyArrow 22, which provides a wheel for that interpreter. The regular 3.12
and 3.13 jobs continue to use PyArrow 21.

The `public-claim-audit` job checks CLI syntax, public Python signatures and removed commands in the current guides against the verified base wheel. These are installation, device selection and behavior checks. Model accuracy, GPU execution, cloud availability and cross-platform performance need separate evidence. The `docs`, `profiling`, `security` and `dev` profiles support repository tooling.

## Reading recognition results

File and streaming decoders validate model output before exposing text. A
failed iterator, invalid segment or nonfinite measurement fails the decode.
An empty segment collection is a valid result. When requesting word timestamps,
only words with text, nonnegative ordered timing and a measured probability in
`[0, 1]` are retained. Missing timing or confidence leaves a word out of the
optional alignment. The segment text remains available.

## Integrations

Use a saved transcript with turns or chunks. These imports are available in the distribution with the `integrations` extra.

```python
from transcription.integrations.langchain_loader import SlowerWhisperLoader
from transcription.integrations.llamaindex_reader import SlowerWhisperReader

source = "whisper_json/meeting.json"
documents = SlowerWhisperLoader(source).load()
nodes = SlowerWhisperReader(source).load_data()
```

Both readers accept a single file or a directory of JSON files in filename
order. They prefer saved chunks. For an empty chunk text they join the
cited segments in the order given by `segment_ids`. They check every saved
reference, including on chunks with text. Standalone excerpts may omit
`segment_ids` or use `[]`. When present, `segment_ids`, `turn_ids` and
`speaker_ids` must be JSON arrays. Malformed lists, duplicate segment IDs
and unknown segment references raise `ValueError` before a list of documents
is returned. An edited passage can still have an old copy in a saved chunk.
Regenerate the chunks after changing the underlying transcript.

Without saved chunks the readers use the supplied `chunking_config` or the
[default grouping rules](SCHEMA.md#chunks-rag-export-v13).

## Reproduce the checks

Run these commands in a clean checkout using Python 3.12 or 3.13 and uv. The builder reads the committed revision into a temporary directory, so commit any changes under test first. Allocate space for CPU and CUDA dependencies even on CPU-only hosts. Set `TMPDIR` to a directory on the same filesystem as `UV_CACHE_DIR` and use `UV_LINK_MODE=hardlink` to share cached files. The CPU smoke needs cached or downloadable tiny weights.

```bash
set -eu
uv lock --check
work=$(mktemp -d)
commit=$(git rev-parse HEAD)
python scripts/build_distributions.py --dist "$work/dist" --commit "$commit" \
  --ref "$(git symbolic-ref -q HEAD || git rev-parse HEAD)" --run-id 1 --attempt 1 \
  --channel qualification --output "$work/build.out"
digest=$(sed -n 's/^manifest-sha256=//p' "$work/build.out")
for version in 3.12 3.13; do
  python scripts/check_installed_surface.py --dist "$work/dist" --commit "$commit" \
    --sha256 "$digest" --python "$version" --real --results "$work/$version"
done
```

To run a subset, pass `--group compat`, `--group service` or `--group models`. The `published` group repeats the base and API profiles and their parity tests for distributions downloaded from an index. Omit `--real` to skip the downloaded tiny CPU model.

See the [test modules by profile](../scripts/installed_profiles.py) for the
initial suites and the optional CPU checks. The runner tests first use of
the base package before installing `jiwer`
for the timing and scoring tests. Those tests run even without `--real`.
In each group result, `real_cpu_profiles` names the profiles that exercised
the tiny speech model on CPU. With `--real`, expect `base` in the compat
group, `api` in service and neither in models. The `published` group exercises
both. The `real_cpu` flag is true when the list has at least one entry.
For older service reports, check the individual JUnit results. The old flag
only tracked the base profile.

The builder takes a snapshot of `transcription/` and `slower_whisper/` from the prepared Git archive after writing the build identity. It excludes the repository-only historian and PR dossier schema and ignores Python bytecode. Both distributions must contain the same package paths and bytes as that snapshot. This catches a file omitted from both when the wheel is built from the source archive.

The workflow retains the two distributions, `input-receipt.json`, lock-derived constraints, per-group results and JUnit reports. The build job passes the manifest digest independently. Later checks use that digest and the recorded package hashes without rebuilding the distributions. A changed artifact, commit, identity, extra list, resource or manifest must fail acceptance. See the [release playbook](releases/RELEASE.md) for how that same pair reaches the public indexes and deployment images.
