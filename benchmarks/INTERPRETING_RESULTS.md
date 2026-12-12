# Measuring audio enrichment performance

The enrichment benchmark runs the same transcript-level extraction used by the library. It measures work on synthetic audio. It does not evaluate the accuracy of an emotion model, the quality of speech recognition or the latency of a streaming service.

## Run a small CPU check

Use the checkout and a locked environment. The prosody-only path needs no model downloads.

```bash
uv run --locked --extra enrich-prosody python benchmarks/benchmark_audio_enrich.py \
  --quick --config prosody --device cpu --max-workers 2 \
  --output-dir benchmarks/results/prosody
```

Each configuration uses the same seeded PCM and transcript for a given duration. Audio is mono 16 kHz PCM16. Segment boundaries are five seconds apart and the last segment includes the remaining frames. For example, `--duration 6.25` selects 100,000 frames in two segments.

To request all four modes, install prosody and emotion support. The first use of an emotion checkpoint may download model files.

```bash
uv run --locked --extra enrich-prosody --extra emotion python benchmarks/benchmark_audio_enrich.py \
  --duration 6.25 --device cpu --output-dir benchmarks/results/all-modes
```

| Option | Meaning |
| --- | --- |
| `--duration SECONDS` | Run one length for every selected mode. At least one sample is required. |
| `--quick` or `--preset quick` | 10 and 30 seconds |
| `--preset standard` | 10, 60, 300 and 1,800 seconds. This is the default. |
| `--all` or `--preset full` | Standard lengths plus 3,600 seconds |
| `--config prosody` | Local pitch, energy, rate, pauses and speaker-relative baseline |
| `--config emotion` | Dimensional emotion only |
| `--config full` | Prosody and dimensional emotion |
| `--config categorical` | Full mode plus categorical emotion |
| `--device cpu` or `--device cuda` | Device for emotion inference. By default the suite runs CPU and adds CUDA for emotion when available. Prosody always runs on CPU. |
| `--max-workers N` | Between 1 and 32 workers for ordered independent segment work. The default is 1. Model calls stay on the owning thread. |
| `--seed N` | Nonnegative seed for the synthetic generator. The default is 0. |

`--device cuda` with only prosody is invalid. An unavailable requested CUDA device for emotion records a failed run. The process never changes the CUDA visibility environment. Install the `profiling` extra to include process memory sampling.

## Read a report

The command writes JSON, CSV and Markdown under the output directory. The JSON contains one `benchmark_result` per run alongside the original timing and count columns. The CSV includes the same object as a JSON cell and the Markdown includes expandable result blocks. Each run has its own ID. The reader checks the retained result against the displayed counts and timings.

To rebuild reports from saved JSON, pass its path to `uv run --locked python benchmarks/results_reporter.py PATH`. Use `--csv-only` or `--markdown-only` for a single format. Legacy files remain readable as unverified history. The reader never assigns them new receipts.

| Field | Interpretation |
| --- | --- |
| `execution_time_seconds` | One monotonic wall-clock interval covering extraction, lazy model loading, baseline calculation when enabled, and rendering. Input generation and hashing, device and checkpoint selection, and report writing are outside the timer. CUDA is synchronized at both ends. |
| `rtf` | Wall seconds divided by audio seconds. Below 1 means the run finished faster than playback. |
| `throughput` | Audio seconds per wall second. This is the reciprocal of RTF. |
| `segments_per_second` | Completed segments per wall second. Segment length affects this value. Use audio duration for the playback comparison. |
| `time_per_segment_ms` | Wall time divided by segment count, in milliseconds. This average includes shared work. |
| `peak_memory_mb` and `avg_memory_mb` | Sampled increases in process RSS, in MiB. Samples are taken about every 20 ms and at completion. The peak can miss short allocations. GPU memory is outside this measurement. Without `psutil` the fields are null. |
| `prosody_time_ms` and `emotion_time_ms` | Retained compatibility fields. They are null because a whole-transcript timer cannot separate the two components. |

Use `config.settings` for the exact audio digest, seed, duration, requested device and worker settings. `config.components` records measured devices and model identities by head. The receipt includes an ordered input digest covering the waveform and boundaries with text. A local checkpoint is identified by its fingerprint without exposing a directory path.

Check the command status and each receipt's `measurement` before using a number. A failed request, incomplete baseline, skipped feature or missing required output invalidates the run. Prosody measurements require Parselmouth. An unvoiced segment can legitimately have a null pitch when the pitch extractor ran. The report retains coverage and failure reasons. It withholds rates for an invalid run, and the command returns a nonzero status.

## Compare runs

1. Match input digests, segment boundaries, feature sets, model snapshots, hardware and versions. Change only the setting under study.
2. Separate first calls in fresh processes from repeated calls in a long-lived process. Initialization may dominate a short clip. The suite can reuse an already loaded recognizer, and its measurement cache is disabled.
3. Use several repetitions of the same case, report the spread and retain all JSON files. A warm result alone cannot predict startup time.
4. Treat [the original measurements](BASELINE_RESULTS.md) as historical context. Use a new recorded run on the target machine before deciding on a worker count or a throughput budget.

See [benchmark result identity](../docs/BENCHMARKS.md) for the shared schema and [focused quality evaluations](EVALUATION.md) for quality metrics.
