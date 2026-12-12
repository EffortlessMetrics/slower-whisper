# Quality Evaluation Harnesses

This document describes the **quality evaluation** harnesses for measuring slower-whisper's accuracy on benchmark datasets. For **performance benchmarking** (throughput, memory usage), see [README.md](README.md).

## Overview

**Purpose:** Systematic evaluation of:
- **Diarization quality** (DER on AMI/LibriCSS)
- **Emotion recognition** (accuracy on IEMOCAP)
- **LLM-based tasks** (summarization, action items, QA)

**Philosophy:** Use Claude as both:
1. **Task performer** (generate summaries from transcripts)
2. **Judge** (score outputs against references)
3. **Diagnostician** (categorize failure modes)

This enables rapid iteration on prompts, rendering strategies, and pipeline configurations.

## Quick Start

### 1. Set up benchmark datasets

Benchmark datasets require manual download due to licensing:

```bash
# AMI Meeting Corpus (for diarization + summarization)
# See docs/AMI_SETUP.md for detailed instructions
export SLOWER_WHISPER_BENCHMARKS="${HOME}/.cache/slower-whisper/benchmarks"
mkdir -p "${SLOWER_WHISPER_BENCHMARKS}/ami"

# IEMOCAP (for emotion recognition)
# See docs/IEMOCAP_SETUP.md
mkdir -p "${SLOWER_WHISPER_BENCHMARKS}/iemocap"
```

**Check availability:**

```bash
uv run python -c "
from transcription.benchmarks import list_available_benchmarks
import json
print(json.dumps(list_available_benchmarks(), indent=2))
"
```

### 2. Run summary evaluation

**Prerequisites:**
- AMI dataset staged (see `docs/AMI_SETUP.md`)
- `ANTHROPIC_API_KEY` set
- `uv sync --extra full` (for diarization)

**Basic usage:**

```bash
# Evaluate 10 test meetings
uv run python benchmarks/eval_summaries.py --dataset ami --split test --n 10

# Use existing transcripts (skip re-transcription)
uv run python benchmarks/eval_summaries.py --dataset ami --use-cache --n 10

# Analyze failure patterns
uv run python benchmarks/eval_summaries.py --dataset ami --n 10 --analyze-failures
```

**Compare configurations:**

```bash
# With audio cues (default)
uv run python benchmarks/eval_summaries.py --dataset ami --n 5 \
  --output results/ami_with_cues.json

# Without audio cues
uv run python benchmarks/eval_summaries.py --dataset ami --n 5 \
  --no-audio-cues --output results/ami_no_cues.json

# Compare results
jq '.aggregate_scores' results/ami_with_cues.json
jq '.aggregate_scores' results/ami_no_cues.json
```

### 3. Iterating with Claude

The evaluation harness is designed for **Claude-driven iteration**:

**Pattern:**

1. **Run evaluation** → Get results JSON with scores + failure analysis
2. **Share results with Claude** → Ask for diagnostic insights
3. **Claude suggests improvements** → Prompt changes, rendering tweaks, config adjustments
4. **Apply changes** → Update code/config
5. **Re-run evaluation** → Measure improvement
6. **Repeat**

**Example workflow:**

```bash
# Initial run
uv run python benchmarks/eval_summaries.py --dataset ami --n 10 \
  --analyze-failures --output results/baseline.json

# Review results
cat results/baseline.json

# Share with Claude (via claude.ai or API):
# "Here are my AMI summary evaluation results. What patterns do you see?
#  Failure analysis shows 60% missing_info, 30% hallucination.
#  Recommendations: [...]
#  What prompt/config changes would address this?"

# Claude responds with specific suggestions
# Apply changes to eval_summaries.py or llm_utils.py

# Re-run
uv run python benchmarks/eval_summaries.py --dataset ami --n 10 \
  --analyze-failures --output results/iteration_2.json

# Compare
jq -s '.[0].aggregate_scores, .[1].aggregate_scores' \
  results/baseline.json results/iteration_2.json
```

## Available Harnesses

### ASR WER (`eval_asr.py`)

Run this from the repository root to measure the three bundled speech clips on CPU. The first run may download the ASR model.

```bash
uv sync --locked --extra dev
uv run --locked python benchmarks/eval_asr.py \
  --model tiny --device cpu --compute-type int8 \
  --output-json benchmarks/results/asr.json \
  --output-md benchmarks/results/asr.md
```

Use `--manifest PATH` for a JSONL file with `audio_path` and `reference_text`. An optional `profile` selects `call_center`, `meeting` or `podcast` per recording. `--profile` applies one profile to the entire run. Explicit model, device and compute type options override these settings. The evaluator reuses a loaded model across consecutive compatible requests. Downloads and a cold load can affect the first timing.

The score is the arithmetic mean of per-recording word error rates as fractions. A value of `0.05` means 5%. Each row retains the reference, hypothesis, file path, decoded duration, elapsed transcription time and observed runtime. Keep reports with private speech outside version control. Failed rows appear in the canonical result's errors and cause a nonzero exit.

For ASR on staged data, see [LibriSpeech setup](../docs/LIBRISPEECH_SETUP.md). The combined evaluator accepts one of the four evaluation splits.

```bash
uv run --locked python benchmarks/eval_asr_diarization.py \
  --dataset librispeech --split dev-clean --n 10 --model tiny --device cpu \
  --output benchmarks/results/librispeech.json
```

The ASR and diarization scripts keep detailed rows and embed a [standard result](../docs/BENCHMARKS.md#output-format) under `benchmark_result` in JSON. Markdown includes the same result and run ID. A custom manifest is unverified even when it uses the names of bundled examples. Older `ASR_REPORT` and `DIARIZATION_REPORT*` files predate this format and cannot establish current scores.

### Summary Evaluation (`eval_summaries.py`)

**Status:** ✅ Implemented (v1.1)

**What it measures:**
- Faithfulness (no hallucinations)
- Coverage (captures key points)
- Clarity (well-structured)

**Workflow:**
1. Load AMI meetings with reference summaries
2. Transcribe with diarization (or use cache)
3. Render transcript with `render_conversation_for_llm()`
4. Generate candidate summary (Claude)
5. Score vs reference (Claude-as-judge)
6. Categorize failures (Claude diagnostician)

**Output:** `benchmarks/results/ami_summaries_<date>.json`

**Key metrics:**
- Average faithfulness/coverage/clarity (0-10 scale)
- Per-meeting breakdown
- Failure categories (missing_info, hallucination, wrong_speaker)
- Improvement recommendations

**Usage:**

```bash
# Full evaluation with analysis
uv run python benchmarks/eval_summaries.py --dataset ami --split test \
  --n 10 --analyze-failures

# Quick smoke test (2 meetings, no analysis)
uv run python benchmarks/eval_summaries.py --dataset ami --n 2

# Use different Claude model
uv run python benchmarks/eval_summaries.py --dataset ami --n 5 \
  --model claude-opus-4-20250514
```

### Diarization evaluation (`eval_diarization.py`)

Run a deterministic check of the bundled audio and RTTM annotations with the stub.

```bash
uv run --locked python benchmarks/eval_diarization.py \
  --pyannote-mode stub --device cpu --overwrite \
  --output-json benchmarks/results/diarization-stub.json \
  --output-md benchmarks/results/diarization-stub.md
```

The report marks stub scores as `simulated`. The evaluator scores speaker-count accuracy and diarization error rate (DER) as fractions. DER includes overlapping speakers and uses the full decoded recording, including silence. Empty selections and failed evaluations return nonzero. `--overwrite` permits replacement of both selected output files.

With access to the configured pyannote model and `HF_TOKEN` available in the environment, run the real backend separately.

```bash
uv sync --locked --extra dev --extra diarization
uv run --locked python benchmarks/eval_diarization.py \
  --pyannote-mode auto --device cpu --gate --overwrite \
  --output-json benchmarks/results/diarization-real.json \
  --output-md benchmarks/results/diarization-real.md
```

`--gate` requires a complete real measurement and checks the nightly thresholds. `python scripts/verify_all.py --eval-diarization` is best effort and can skip this evaluation. Real model execution on synthetic clips still counts as smoke evidence.

For an [AMI selection](../docs/AMI_SETUP.md) with text and speaker labels, run both ASR and speaker alignment.

```bash
uv run --locked python benchmarks/eval_asr_diarization.py \
  --dataset ami --split test --n 2 --model tiny --device cpu \
  --output benchmarks/results/ami.json
```

Select `dev`, `train` or `all` explicitly to change the input set. Each metric records its own coverage. A missing transcript leaves WER unavailable, even if DER was measured. This script assigns speakers to transcript segments. Its DER can differ from direct evaluation of speaker turns.

### Emotion evaluation (`eval_emotion.py`)

Prepare the [IEMOCAP selection](../docs/IEMOCAP_SETUP.md) and use a session appropriate for your experiment. Running both heads decodes each recording once. The first run can download two checkpoints.

```bash
uv run --locked --extra dev python benchmarks/eval_emotion.py \
  --mode both --session Session5 --device cpu --limit 10 \
  --output benchmarks/results/iemocap.json
```

Classification reports accuracy, macro and support-weighted F1 as fractions, plus per-class counts and a confusion matrix. The standard CLI uses percentages. Both use the same classifier label mapping. To merge excited with happy and frustrated with angry, opt into `--group-related` on this script and report that choice.

Dimensional evaluation uses the consensus ratings for valence, arousal and dominance on each exact clip ID. It maps the 1–5 scale to 0–1 and reports mean absolute error, root mean squared error and Pearson correlation. Constant or single-sample series have no defined correlation. Their JSON value is `null` with reason `insufficient_variation`.

The detailed rows and `benchmark_result` refer to the same ordered selection. A joint run needs both references for a clip. An inference failure or invalid reference invalidates that run and returns a nonzero status. Use `--mode categorical` when only class labels are available.

## Result Format

All evaluation harnesses save results as structured JSON for easy analysis:

```json
{
  "metadata": {
    "timestamp": "2025-11-19T10:30:00Z",
    "dataset": "ami",
    "split": "test",
    "n_meetings": 10,
    "model": "claude-3-5-sonnet-20241022",
    "audio_cues_used": true
  },
  "aggregate_scores": {
    "avg_faithfulness": 7.8,
    "avg_coverage": 7.2,
    "avg_clarity": 8.5
  },
  "results": [
    {
      "meeting_id": "ES2002a",
      "reference_summary": "...",
      "candidate_summary": "...",
      "score": {
        "faithfulness": 8,
        "coverage": 7,
        "clarity": 9,
        "comments": "Good coverage but missed one action item"
      },
      "transcript_path": "whisper_json/ES2002a.json"
    }
  ],
  "failure_analysis": {
    "bad_cases": ["ES2003b", "ES2005c"],
    "categories": {
      "missing_info": 3,
      "hallucination": 1,
      "wrong_speaker": 0,
      "style_only": 2
    },
    "recommendations": [
      "Include more context from earlier turns",
      "Emphasize action items in prompt",
      "Use compact mode for longer meetings"
    ]
  }
}
```

## Using Results with Claude

### Pattern 1: Direct results sharing

Copy key sections from results JSON and paste to Claude:

```bash
# Extract aggregate scores
jq '.aggregate_scores' results/ami_summaries_20251119.json

# Extract failure analysis
jq '.failure_analysis' results/ami_summaries_20251119.json

# Show bad cases
jq '.results[] | select(.score.faithfulness < 6 or .score.coverage < 6)' \
  results/ami_summaries_20251119.json
```

### Pattern 2: Automated analysis script

Create a helper to format results for Claude:

```python
# scripts/format_results_for_claude.py
import json
import sys

results = json.load(open(sys.argv[1]))

print("=== AMI Summary Evaluation Results ===\n")
print(f"Dataset: {results['metadata']['dataset']}")
print(f"Meetings: {results['metadata']['n_meetings']}")
print(f"Model: {results['metadata']['model']}")
print(f"Audio cues: {results['metadata']['audio_cues_used']}")
print()

scores = results['aggregate_scores']
print(f"Average Scores:")
print(f"  Faithfulness: {scores['avg_faithfulness']:.1f}/10")
print(f"  Coverage: {scores['avg_coverage']:.1f}/10")
print(f"  Clarity: {scores['avg_clarity']:.1f}/10")
print()

if 'failure_analysis' in results:
    fa = results['failure_analysis']
    print(f"Failure Analysis:")
    print(f"  Bad cases: {len(fa['bad_cases'])}")
    print(f"  Categories: {fa['categories']}")
    print(f"  Recommendations:")
    for rec in fa['recommendations']:
        print(f"    - {rec}")
```

Usage:

```bash
uv run python scripts/format_results_for_claude.py \
  results/ami_summaries_20251119.json | pbcopy

# Now paste into Claude chat
```

### Pattern 3: Comparison reports

```bash
# Compare two configurations
jq -s '{
  baseline: .[0].aggregate_scores,
  improved: .[1].aggregate_scores,
  delta: {
    faithfulness: (.[1].aggregate_scores.avg_faithfulness - .[0].aggregate_scores.avg_faithfulness),
    coverage: (.[1].aggregate_scores.avg_coverage - .[0].aggregate_scores.avg_coverage),
    clarity: (.[1].aggregate_scores.avg_clarity - .[0].aggregate_scores.avg_clarity)
  }
}' results/baseline.json results/improved.json
```

## Best Practices

### Start Small

Don't run full corpus on first iteration:

```bash
# Initial smoke test: 2 meetings
uv run python benchmarks/eval_summaries.py --dataset ami --n 2

# Quick validation: 5 meetings
uv run python benchmarks/eval_summaries.py --dataset ami --n 5

# Full test set: 16 meetings (once pipeline is stable)
uv run python benchmarks/eval_summaries.py --dataset ami --split test
```

### Use Cache Aggressively

Transcription is slow; re-scoring is fast:

```bash
# First run: transcribe + score
uv run python benchmarks/eval_summaries.py --dataset ami --n 5

# After prompt changes: skip transcription
uv run python benchmarks/eval_summaries.py --dataset ami --n 5 --use-cache
```

### Track Experiments

Use descriptive output names:

```bash
uv run python benchmarks/eval_summaries.py --dataset ami --n 10 \
  --output results/ami_baseline_with_audio_cues.json

uv run python benchmarks/eval_summaries.py --dataset ami --n 10 \
  --no-audio-cues --use-cache \
  --output results/ami_no_audio_cues.json

uv run python benchmarks/eval_summaries.py --dataset ami --n 10 \
  --use-cache \
  --output results/ami_compact_mode.json
# (after changing render mode to compact in code)
```

### Version Control Results

Commit important results to track progress:

```bash
git add benchmarks/results/ami_summaries_v1.1_baseline.json
git commit -m "eval: AMI summary baseline (avg coverage 7.2/10)"
```

## Troubleshooting

**"AMI Meeting Corpus not found"**

Solution:
```bash
# Check benchmarks location
uv run python -c "
from transcription.benchmarks import get_benchmarks_root
print(get_benchmarks_root())
"

# Ensure AMI is staged there
ls ~/.cache/slower-whisper/benchmarks/ami/
```

See `docs/AMI_SETUP.md` for detailed setup.

**"ANTHROPIC_API_KEY not set"**

Solution:
```bash
export ANTHROPIC_API_KEY=sk-ant-...
# Or add to ~/.bashrc or ~/.zshrc
```

**"No results collected"**

Possible causes:
- AMI meetings don't have reference summaries
  - Use `require_summary=True` in `iter_ami_meetings()` or stage annotations
- Transcription failures
  - Check logs for errors
  - Try single meeting: `slower-whisper transcribe --file <audio> --enable-diarization`

**Claude rate limits**

If evaluating many meetings:
- Use `--n` to limit count
- Add delays between API calls (use `--llm-delay`)
- Use tier 2+ API key for higher rate limits

## Related Documentation

- `docs/AMI_SETUP.md` - AMI corpus setup guide
- `docs/IEMOCAP_SETUP.md` - IEMOCAP setup
- `docs/LIBRICSS_SETUP.md` - LibriCSS setup
- `docs/LLM_PROMPT_PATTERNS.md` - Prompt engineering guide
- [DOGFOOD_SETUP.md](../docs/DOGFOOD_SETUP.md) - Dogfooding workflow (synthetic samples)
- `transcription/benchmarks.py` - Dataset iterator API
- `transcription/llm_utils.py` - LLM rendering utilities
- `README.md` - Performance benchmarking (throughput, memory)
