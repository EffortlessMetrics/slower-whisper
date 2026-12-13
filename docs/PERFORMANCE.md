# Measure performance on your workload

Use a recording and model that represent your deployment. Record the distribution hash or commit, hardware, operating system, Python and backend versions, thread settings, input duration and digest, model revision, requested and selected device, compute type, language, beam size and enabled options. Separate cold startup, download time, warm processing and output writing.

## Batch transcription

The CLI summary reports wall time, audio duration and real-time factor (RTF). RTF is wall seconds divided by audio seconds. Lower is faster. Processing 60 seconds of audio in 15 seconds gives an RTF of 0.25 and throughput of 4 times real time. This is an arithmetic example.

For a short run from a contributor checkout, install the locked environment and use the synthetic speech fixture.

```bash
uv sync --locked --extra dev
uv run python benchmarks/throughput.py \
  --audio benchmarks/data/asr/audio/status_update_clean.wav \
  --model base --device cpu --skip-enrich
```

The probe prints **throughput** as a multiple of real time. Each invocation starts a fresh process. The short example verifies that the probe works. For a capacity estimate, use a representative corpus, repeat the run and retain the raw measurements. Omit `--skip-enrich` to include prosody or add `--enable-emotion` to measure the additional model work. Confirm which stages completed before comparing totals.

When measuring the directory CLI, use a fresh project copy or deliberately reprocess backed-up outputs. A run that reuses existing transcripts is a resume measurement. Count successful, skipped and failed files separately. Check the [benchmark guide](BENCHMARKS.md) before using a baseline or claiming an accuracy improvement.

## Segment enrichment

Start with the default `--max-workers 1`. To try two readers on a project copy, run `slower-whisper enrich --no-skip-existing --no-enable-emotion --max-workers 2`. This replaces audio features on the copy. In Python use `EnrichmentConfig(max_workers=2)`. The limit applies within one recording. Up to that many audio buffers can be in flight, so consider segment length as well as CPU count. Reads and prosody measurements can overlap. The caller processes model inference in transcript order on both CPU and CUDA. More workers do not allocate more emotion models.

During a recording, the extractor reuses open WAV readers. A read holds its own
handle from seek through decode. With one worker, 100 segments require one
metadata open and one reader open on the success path. Parallel reads keep at
most one active handle per worker. A failed read discards its handle. The batch
closes its readers on completion or error. Do not modify or replace the source
recording while analysis is running.

The pipeline measures each segment once, derives the speaker baseline from those measurements, then assigns relative levels and renders the results. `meta.audio_enrichment` records `max_workers` and `effective_workers`. The latter is the scheduling limit after capping it at the segment count, or zero if opening the recording failed.

### First use of prosody

The energy and pause measurements use centered NumPy windows. A fresh process can extract them without loading librosa and compiling Numba functions. The `enrich-prosody` extra includes pitch measurement. It does not install the emotion resampler.

A local comparison used the same Linux environment and audio in each process. The earlier implementation is the one in `f38f8cd`. These are medians of wall times for `extract_prosody`, excluding module import and WAV decoding.

| Five seconds of input | Earlier implementation | Shared NumPy frames |
| --- | ---: | ---: |
| First call, empty Numba cache, 5 processes | 18.04 s | 17.6 ms |
| First call, populated Numba cache, 3 processes | 1.99 s | 17.6 ms |
| Repeated calls, 19 per process in the first group | 18.5 ms | 16.1 ms |

To repeat the input, generate a 31-second WAV with `benchmarks.test_audio_generator.generate_test_audio_file`, seed 0 and the default 16 kHz sample rate. Read mono float32 samples, use the first 80,000 and pass `"Here is my sample for today."` for the text. Run each version on one CPU with one thread per numerical library. Alternate version order and use an empty `NUMBA_CACHE_DIR` for each first-group pair. The shared environment used Python 3.12.14, NumPy 2.3.5, Parselmouth 0.4.7, librosa 0.11.0 and Numba 0.63.1.

For a separate allocation check, start `tracemalloc` after the warm calls and process the full 31 seconds. Peak traced allocations fell from 9.97 MB to 3.97 MB. This excludes much native memory. The short and long result pairs produced the same sorted JSON digest in every process. CPU contention and cache state affect absolute timings. For a full transcript run, see [the enrichment benchmark](../benchmarks/INTERPRETING_RESULTS.md).

### Warm CPU measurements for baseline reuse and worker selection

Median warm wall time in seconds for `enrich_transcript_audio` with prosody and baseline enabled, emotion off. The previous path dispatched each 10 ms pitch query through the Praat command interpreter and repeated analysis for the baseline. The optimized path in [#690](https://github.com/EffortlessMetrics/slower-whisper/pull/690) used the native equivalent. This comparison predates the NumPy window change. All twelve comparisons matched the previous path byte for byte after serializing the ordered segment states and baseline with sorted JSON keys.

| Segments × seconds per segment | Previous serial | 1 worker | 2 workers | 4 workers |
|---|---:|---:|---:|---:|
| 16 × 1.25 | 0.422 | 0.040 | 0.039 | 0.042 |
| 40 × 3 | 1.734 | 0.164 | 0.159 | 0.181 |
| 120 × 2 | 2.760 | 0.407 | 0.389 | 0.418 |
| 8 × 18 | 2.704 | 0.165 | 0.162 | 0.146 |

Most of the gain came from cheaper individual measurements and eliminating duplicate work. Four workers helped on the longest slices here and slowed down two shorter workloads. Measure your segment mix before increasing concurrency. These measurements exclude model inference, ASR, downloads, startup and result serialization.

The comparison used the parent implementation and the optimized implementation with the same locked dependencies on Linux x86-64 with a four-CPU quota, Python 3.12.14, NumPy 2.3.5, soundfile 0.13.1 and praat-parselmouth 0.4.7. OpenBLAS used one thread. OpenMP, MKL and Numba used two each. Each row used contiguous mono 16 kHz PCM16 slices from `benchmarks/data/asr/audio/status_update_clean.wav`, repeated as necessary, and the same segment text (`Friday budget`). We used NumPy `default_rng(19)` to choose start frames in row order. We excluded one warmup per setting, then took the median of five runs on fresh transcript objects. The regression test uses a separate stepped tone signal.

```bash
uv run pytest -q tests/test_enrichment_parallel.py tests/test_emotion_checkpoints.py
```

## Grouping extracted outcomes

`outcomes extract` compares the distinct lowercased words in each summary.
The first matching summary within each type determines the group. A later
summary with higher confidence can replace the display text without changing
that decision. Citations stay in encounter order.

Each summary is split once. The index checks the least common words first
and stops gathering candidates when the remaining words alone could no
longer meet the requested Jaccard score. Summaries sharing most words can
still need many comparisons. Index space grows with the distinct words in
group representatives and the number of citations.

`tests/test_outcome_groups.py` compares results with an exhaustive reference.
For 1,000 different three-word summaries with one unique word each, the
default threshold of 0.8 rules out all 499,500 pairs before full set comparison.
This is an operation count for that fixture. Use `--no-dedupe` only if you
want to keep similar outcomes separate.

## Live latency

Define the observation points. Measure the delay from the capture of a sample to the first corresponding partial, and separately to finalization. Account for chunk duration, silence thresholds, network transit, application queueing and callback time. Use one monotonic clock for elapsed time. Server epoch timestamps cannot directly measure round trips on an unsynchronized client clock.

Test steady input, variable packet boundaries, a stalled reader and a reconnect. Retain sample count, percentile definitions, audio duration, model settings, offered load, successful finals, dropped connections, coalesced partials and replay gaps. The service's queue and connection limits bound resources. They do not specify the number of streams that can sustain a latency target.

## Tuning and memory

- Start with a CPU model that fits your latency and memory budget. Compare smaller models, quantization and beam sizes on the same transcript evaluation set.
- Keep one service worker per process-local registry. Measure memory after the model has loaded and during peak input. Increase `SLOWER_WHISPER_SERVICE_MAX_CONCURRENCY` only while tracking queue delay, peak memory and tail latency.
- Process finalized text once. Replace partials by segment ID. Drain the [client iterator](STREAMING_API.md#python-client) continuously or use callback-only mode. Offload expensive callback work to a bounded queue.
- Evaluate [CUDA](GPU_SETUP.md) separately on the target hardware. A successful image build or CPU run cannot establish GPU performance.

Use [installed checks](INSTALLED_PRODUCT.md) to confirm dependency availability and the [transport contract](WEBSOCKET_TRANSPORT_CONTRACT.md) for overload behavior.
