# Historical enrichment measurements

The original CPU exercise on 2025-11-15 used Python 3.12.3, PyTorch 2.9.1+cu128 and WSL2 on a machine with 16 physical cores, 32 logical threads and 196.6 GB RAM. No GPU was available. Its recorded figures are preserved below as **unverified history**.

The old harness timed individual calls and omitted incomplete final segments. It used the whole call time for both feature timers and compared segments per second directly with playback speed. These rows lack reproducible input and model receipts. They are unsuitable for regression gates, hardware sizing or claims about the current transcript pipeline.

| Configuration | Nominal seconds | Reported ms per segment | Reported segments/s | Reported memory increase (MB) |
| --- | ---: | ---: | ---: | ---: |
| Prosody | 10 | 497.5 | 2.01 | 138.8 |
| Prosody | 30 | 28.1 | 35.55 | 0.2 |
| Emotion | 10 | 650.6 | 1.54 | 695.2 |
| Emotion | 30 | 337.8 | 2.96 | 0.1 |
| Full | 10 | 414.7 | 2.41 | 7.7 |
| Full | 30 | 904.9 | 1.11 | 0.5 |
| Categorical | 10 | 1080.3 | 0.93 | 1203.6 |
| Categorical | 30 | 2622.9 | 0.38 | 0.0 |

## Establish a current reference

Follow the [enrichment measurement guide](INTERPRETING_RESULTS.md). Retain the JSON from each run together with the machine and software configuration. Use wall seconds divided by audio seconds for real-time factor, and keep first-call and repeated measurements separate. Only compare complete runs on equivalent inputs.
