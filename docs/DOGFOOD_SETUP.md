# Check a cached conversation with speaker labels

The [single-recording guide](DOGFOOD_QUICKSTART.md) covers local files and
generated tones. This example uses a manually downloaded recording and gated
diarization weights from a source checkout. Use recordings you are authorized
to process. Install FFmpeg, libsndfile and uv.

## Prepare the sample

1. Download the [mini speech diarization dataset](https://www.kaggle.com/datasets/wiradkp/mini-speech-diarization)
   under its terms. Extract the archive so the checkout contains
   `data/mini_diarization/dataset/test/test.wav`.
2. Set the sample cache to the **parent** of `mini_diarization`. Verify the
   file with the CLI. The download command prints manual instructions when
   the file is missing. It does not fetch a recording on its own.

```bash
export SLOWER_WHISPER_SAMPLES="$PWD/data"
uv run slower-whisper samples download mini_diarization
uv run slower-whisper samples copy mini_diarization --root review
```

The project now contains `review/raw_audio/mini_diarization_test.wav`. If
you skip the copy step, the first sample run copies it from the same cache.
It reuses an existing project copy. Run `samples copy` explicitly to confirm
a replacement.

## Establish an ASR result

```bash
uv run slower-whisper-dogfood --sample mini-diarization --device cpu --root review \
  --no-diarization --save-results review/asr.json
uv run slower-whisper validate review/whisper_json/mini_diarization_test.json
```

This produces the transcript, text and subtitles. The next command reruns
recognition and replaces those outputs. Keep a separate copy first if you
need the original transcript for comparison.

## Add speaker labels

Follow the [diarization guide](SPEAKER_DIARIZATION.md) for the gated models.
Make `HF_TOKEN` available to the process. The sample uses the known two-speaker
count for this recording. It does not estimate how many people are present.

```bash
uv run --extra diarization slower-whisper-dogfood --sample mini-diarization \
  --root review --device cpu --save-results review/labels.json
uv run slower-whisper-dogfood --sample mini-diarization --root review --skip-transcribe
```

Check `diarization_stats.diarization_status` before interpreting the labels.
A failed or skipped model cannot provide evidence about speaker accuracy.
The labels identify anonymous voices within this recording only.
