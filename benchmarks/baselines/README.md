# Maintaining benchmark baselines

The CLI reads `<track>/<dataset>.json` in this directory by default. Use `SLOWER_WHISPER_BASELINES` for a writable experiment directory or for installed distributions. For a complete example see the [benchmark guide](../../docs/BENCHMARKS.md#baselines).

## Choose a reference

The ASR smoke gate uses the full three-clip synthetic fixture with the `base` model, CPU and `float32`. Its 10 percent WER and 5 percent CER thresholds are relative to the retained values. See [how to reproduce the gate](../../docs/BENCHMARKS.md#baselines).

1. Verify the input licence, sample selection, split and scoring method. Use a representative retained dataset for any quality claim.
2. Run the candidate with `benchmark run --output PATH` and inspect the measurement coverage, failures and runtime. A synthetic recording can support a check on that fixture only. Simulated turns cannot support a quality baseline.
3. Run again on the intended execution environment. Choose thresholds from observed repeatability and the metric's direction. Keep the distribution, device, data and procedure documented with the review.
4. Promote the reviewed result. The following example reads an existing result and stores the original run in a version 2 baseline.

```python
import json
from pathlib import Path

from transcription.benchmark_cli import (
    BenchmarkResult,
    create_baseline_from_result,
    save_baseline,
)

result = BenchmarkResult.from_dict(json.loads(Path("results/asr.json").read_text()))
baseline = create_baseline_from_result(result, thresholds={"wer": 0.10})
print(save_baseline(baseline))
```

`benchmark save-baseline` instead runs a fresh evaluation before it writes the reference. The location is shared across splits for each track and dataset. Use a separate directory while reviewing a replacement.

## Verify a change

A version 2 file embeds `source_result`, `source_sha256` and the original receipt. Loading checks the content digest, metric set, values, units, normalized configuration, input identity and receipt. Do not edit measurements to bring a comparison back within tolerance. If a dataset or methodology changes, review and retain a new reference.

`benchmark compare` reports raw differences and explains any incompatibility. `--gate` requires comparable measurements for every baseline metric. The default relative tolerance is 10 percent. Use `--threshold wer=0.05` to try a five-percent limit. A zero baseline has no finite relative degradation allowance.

Version 1 files below this directory predate retained result receipts. Treat their numbers as historical, unverified values. They can be inspected and used for context. Gate mode requires a new, validated version 2 baseline.
