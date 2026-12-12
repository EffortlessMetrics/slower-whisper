# Migrating from faster-whisper

`slower_whisper.WhisperModel` is a migration wrapper for the common Python subset below. It uses the shared ASR engine, which records backend selection and validates the result. Use keyword arguments after the model name or audio input. Positional order, defaults, result types and error handling differ between the libraries.

```python
from slower_whisper import WhisperModel

model = WhisperModel("tiny", device="cpu", compute_type="int8")
segments, info = model.transcribe("meeting.wav", word_timestamps=True)
for segment in segments:
    print(segment.start, segment.end, segment.text)
    for word in segment.words or []:
        print(word.start, word.end, word.word, word.probability)
print(info.language, info.language_probability, info.duration)
print(model.device, model.compute_type)
```

The first call may download model weights. For file and directory processing with schema-v2 output, use the [core API](API_QUICK_REFERENCE.md) or [CLI](CLI_REFERENCE.md).

## Construction

| Argument | Behavior |
| --- | --- |
| `model_size_or_path` | One of `tiny`, `base` (default), `small`, `medium`, `large-v1`, `large-v2`, `large-v3`, `large-v3-turbo`. A directory, arbitrary Hub ID or unknown name raises `ConfigurationError`. |
| `device` | `auto` (default), `cpu` or `cuda`. Selection uses CTranslate2 availability. A CUDA request can fall back to CPU. |
| `compute_type` | `default` and `auto` select CPU int8 or CUDA float16. Explicit choices are `float16`, `float32`, `int16`, `int8`, `int8_float16` and `int8_float32`. On CPU, the two float16 choices become int8. A load failure can trigger a recorded CPU int8 retry. |
| `device_index` | A nonnegative integer or a nonempty list of nonnegative indices forwarded to the backend. Multi-GPU execution needs compatible hardware. |
| `cpu_threads`, `num_workers` | Forwarded to the backend. Threads default to 0 (automatic) and workers default to 1 (minimum). |
| `download_root`, `local_files_only` | A custom cache directory or the project cache. A true local-only flag reaches every load attempt, including a fallback. |

The model loads once on first use. Before that, `model.device` and `model.compute_type` report the request. Afterwards they report the selection. Inspect `model.last_transcript.meta["asr_model_load_attempts"]` after a successful call. Accessing `model.model` or `model.supported_languages` also loads the backend.

## Transcription

Pass a path, a readable binary stream at its current position or a one-dimensional mono NumPy array. Streams are read in blocks and remain open. Arrays use 16 kHz unless you pass the source rate as `sample_rate`. Supported samples are signed 16-bit PCM or finite floats in [−1, 1]. Floats are quantized to signed 16-bit PCM. Temporary files for streams and arrays are removed on success or failure. Passing `sample_rate` with a file or stream is an error.

The following keywords reach the backend for each call. Concurrent calls share the loaded model and keep their decoding options separate. Backend rules for the selected model, prompt and decoding algorithm still apply.

| Controls | Accepted options and differences |
| --- | --- |
| Language and output | `language`, `task` (`transcribe` or `translate`), `multilingual`, `language_detection_threshold` in [0, 1], positive `language_detection_segments`, `log_progress` |
| Decoding | `beam_size`, `best_of`, `patience`, `length_penalty`, `repetition_penalty`, `no_repeat_ngram_size`, `temperature` (number or sequence), `max_new_tokens` |
| Filtering | `compression_ratio_threshold`, `log_prob_threshold`, `no_speech_threshold`, `hallucination_silence_threshold` |
| Context | `condition_on_previous_text`, `prompt_reset_on_temperature`, `initial_prompt` (text or token iterable), `prefix` or `hotwords` (mutually exclusive), `suppress_blank`, `suppress_tokens` (`None` selects the backend's default `[-1]`, use `[]` for no list) |
| Time | `without_timestamps`, `max_initial_timestamp`, `word_timestamps`, `prepend_punctuations`, `append_punctuations`, `chunk_length`, `clip_timestamps` |
| VAD | `vad_filter` defaults to **true** with a 500 ms minimum silence. Override fields with a `vad_parameters` dictionary. Disable VAD for custom clip timestamps. VAD parameters with VAD disabled are rejected. |

The wrapper also accepts `diarize=True` and `enrich=True` for best-effort file postprocessing. Install the relevant [audio extras](INSTALLED_PRODUCT.md). These features may log a warning and leave audio or speaker fields empty if their dependencies or models are unavailable. Use the core API for explicit postprocessing configuration. Unrecognized keywords, including revision and custom model-file controls, raise `TypeError`.

## Reading results

- `transcribe` returns an eager `list[Segment]` and `TranscriptionInfo`. Iterate the list directly or call `iter(segments)` for an iterator. Inference and errors occur before the method returns. Silence gives an empty list.
- Each segment has the legacy unpacking order `id, seek, start, end, text, tokens, avg_logprob, compression_ratio, no_speech_prob, words, temperature`. Use named attributes when possible. Missing legacy fields default to an empty token list, compression ratio 1 and zero for the other numeric fields. Those defaults are placeholders. `speaker` and `audio_state` are separate attributes.
- Word timing is opt-in. `segment.words` can be `None`. A word has `start`, `end`, `word` and `probability`.
- `info.duration` uses measured audio duration when available and otherwise the transcript span. `duration_after_vad` uses the backend's filtered duration, including zero, or the total duration. `transcription_options` and `vad_options` are dictionaries, with `vad_options=None` when disabled.
- `info.language_probability` and `all_language_probs` are optional. A language supplied by the caller has no measured detection confidence. Check for `None` before formatting.
- `model.last_transcript` holds the most recent successful result. Retain each call's return values if using multiple threads. Engine failures propagate as typed ASR exceptions with their cause. No linguistic output is substituted for a failed provider.

## Language detection

```python
language, confidence, scores = model.detect_language("meeting.wav", vad_filter=True)
print(language, "unknown" if confidence is None else f"{confidence:.1%}")
model.clear_language_cache()
```

The detector accepts the same audio forms, `sample_rate`, `vad_filter` (default false), `vad_parameters`, `language_detection_segments` and `language_detection_threshold`. It returns a language code, optional probability and optional list of code/score pairs. A backend without a detector uses a transcription and reports only available measurements. The per-model cache holds up to 128 path results keyed by file identity and detection controls. Streams and arrays bypass it.

The [installed contract tests](../tests/test_compat_contract.py) bind the outgoing arguments to the installed faster-whisper signatures. The [CPU smoke tests](../tests/test_smoke_compat.py) load a real tiny model and check language, word timing and probability. Neither suite establishes identical output across hardware or models.
