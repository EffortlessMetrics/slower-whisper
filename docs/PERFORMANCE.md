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

## Live latency

Define the observation points. Measure the delay from the capture of a sample to the first corresponding partial, and separately to finalization. Account for chunk duration, silence thresholds, network transit, application queueing and callback time. Use one monotonic clock for elapsed time. Server epoch timestamps cannot directly measure round trips on an unsynchronized client clock.

Test steady input, variable packet boundaries, a stalled reader and a reconnect. Retain sample count, percentile definitions, audio duration, model settings, offered load, successful finals, dropped connections, coalesced partials and replay gaps. The service's queue and connection limits bound resources. They do not specify the number of streams that can sustain a latency target.

## Tuning and memory

- Start with a CPU model that fits your latency and memory budget. Compare smaller models, quantization and beam sizes on the same transcript evaluation set.
- Keep one service worker per process-local registry. Measure memory after the model has loaded and during peak input. Increase `SLOWER_WHISPER_SERVICE_MAX_CONCURRENCY` only while tracking queue delay, peak memory and tail latency.
- Process finalized text once. Replace partials by segment ID. Drain the [client iterator](STREAMING_API.md#python-client) continuously or use callback-only mode. Offload expensive callback work to a bounded queue.
- Evaluate [CUDA](GPU_SETUP.md) separately on the target hardware. A successful image build or CPU run cannot establish GPU performance.

Use [installed checks](INSTALLED_PRODUCT.md) to confirm dependency availability and the [transport contract](WEBSOCKET_TRANSPORT_CONTRACT.md) for overload behavior.
