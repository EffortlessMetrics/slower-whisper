"""Exercise the supported wrapper subset against the real engine and a recording backend.

This file is copied outside the repository for both wheel and sdist acceptance.
Only the provider itself is substituted. No model, provider key or network is used.
"""

from __future__ import annotations

import inspect
import io
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace

import numpy as np
import pytest

from slower_whisper import WhisperModel
from transcription import asr_engine
from transcription.exceptions import ASRInferenceError, ASROutputError, ConfigurationError


def wav(frames=16000):
    data = io.BytesIO()
    with wave.open(data, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(16000)
        f.writeframes(bytes(2 * frames))
    return data.getvalue()


class Recorder:
    def __init__(self):
        self.paths = []
        self.calls = []
        self.load = []
        self.failure = False
        self.empty = False
        self.concurrent = None

    def build(self, name, **kwargs):
        self.load.append((name, kwargs))
        return self

    def transcribe(self, path, **options):
        self.paths.append(Path(path))
        self.calls.append(options)
        if self.concurrent is not None:
            self.concurrent.wait(timeout=5)
        if self.failure:
            raise RuntimeError("controlled provider failure")
        with wave.open(path, "rb") as source:
            self.params = (
                source.getnframes(),
                source.getframerate(),
                source.getnchannels(),
                source.getsampwidth(),
            )
            self.samples = source.readframes(2)
        words = (
            [SimpleNamespace(word=" proof", start=0.1, end=0.6, probability=0.8)]
            if options.get("word_timestamps")
            else None
        )
        raw = SimpleNamespace(
            start=0.1,
            end=0.7,
            text="proof",
            tokens=[22, 33],
            words=words,
            seek=3,
            avg_logprob=-0.6,
            compression_ratio=1.1,
            no_speech_prob=0.02,
            temperature=0.2,
        )
        info = SimpleNamespace(
            language=options.get("language") or "es",
            language_probability=0.74,
            all_language_probs=[("es", 0.74), ("pt", 0.26)],
            duration=1.0,
            duration_after_vad=0 if self.empty else 0.8,
        )
        return iter([] if self.empty else [raw]), info


@pytest.fixture
def backend(monkeypatch):
    recorder = Recorder()
    monkeypatch.setattr(asr_engine, "_FASTER_WHISPER_AVAILABLE", True)
    monkeypatch.setattr(asr_engine, "WhisperModel", recorder.build)
    return recorder


@pytest.fixture
def recording(tmp_path):
    path = tmp_path / "recording.wav"
    path.write_bytes(wav())
    return path


def test_constructor_and_all_transcribe_controls_are_delivered(backend, recording, tmp_path):
    params = {
        "device": "cpu",
        "compute_type": "float32",
        "device_index": [0, 1],
        "cpu_threads": 3,
        "num_workers": 2,
        "download_root": str(tmp_path),
        "local_files_only": True,
    }
    assert set(inspect.signature(WhisperModel).parameters) == {"model_size_or_path", *params}
    model = WhisperModel("tiny", **params)
    assert not backend.load
    controls = {
        "language": "de",
        "task": "translate",
        "beam_size": 4,
        "best_of": 3,
        "patience": 1.5,
        "length_penalty": 0.8,
        "repetition_penalty": 1.1,
        "no_repeat_ngram_size": 2,
        "temperature": (0.1, 0.3),
        "compression_ratio_threshold": None,
        "log_prob_threshold": -0.9,
        "no_speech_threshold": 0.4,
        "condition_on_previous_text": False,
        "prompt_reset_on_temperature": 0.25,
        "initial_prompt": "a call",
        "prefix": "notes",
        "suppress_blank": False,
        "suppress_tokens": [42],
        "without_timestamps": True,
        "max_initial_timestamp": 0.4,
        "word_timestamps": True,
        "prepend_punctuations": "(",
        "append_punctuations": ")",
        "multilingual": True,
        "vad_filter": False,
        "max_new_tokens": 9,
        "chunk_length": 18,
        "clip_timestamps": [0.0, 1.0],
        "hallucination_silence_threshold": 1.0,
        "hotwords": None,
        "language_detection_threshold": 0.7,
        "language_detection_segments": 3,
        "log_progress": True,
    }
    assert set(inspect.signature(model.transcribe).parameters) == {
        "audio",
        "enrich",
        "diarize",
        "sample_rate",
        "vad_parameters",
        *controls,
    }
    segments, info = model.transcribe(str(recording), **controls)
    assert backend.load == [("tiny", params)]
    assert backend.calls == [{**controls, "vad_parameters": None}]
    assert info.transcription_options == backend.calls[0]
    assert (
        info.language == "de"
        and info.language_probability is None
        and info.all_language_probs is None
    )
    assert info.duration == 1 and info.duration_after_vad == 0.8
    assert isinstance(segments, list) and list(iter(segments)) == segments
    (seg,) = segments
    assert len(seg) == 11 and seg[4] == seg.text == "proof"
    assert (seg.seek, seg.start, seg.end, seg.tokens) == (3, 0.1, 0.7, [22, 33])
    assert (seg.avg_logprob, seg.compression_ratio, seg.no_speech_prob, seg.temperature) == (
        -0.6,
        1.1,
        0.02,
        0.2,
    )
    assert (seg.words[0].word, seg.words[0].probability) == (" proof", 0.8)
    assert model.device == "cpu" and model.compute_type == "float32"
    assert model.last_transcript.meta["asr_model_load_attempts"][-1]["outcome"] == "selected"


def test_vad_language_and_decoding_state_are_per_call_on_success_or_failure(backend, recording):
    model = WhisperModel("tiny", device="cpu", compute_type="int8")
    engine = model._ensure_engine()
    original = vars(engine.cfg).copy()
    custom = {"min_silence_duration_ms": 256, "threshold": 0.6}
    _, info = model.transcribe(
        recording, language="fr", beam_size=8, word_timestamps=True, vad_parameters=custom
    )
    assert info.vad_options == backend.calls[-1]["vad_parameters"] == custom
    assert vars(engine.cfg) == original
    backend.failure = True
    with pytest.raises(ASRInferenceError) as exc:
        model.transcribe(
            io.BytesIO(wav()), language="zh", beam_size=1, word_timestamps=True, vad_filter=False
        )
    assert isinstance(exc.value.__cause__, RuntimeError)
    assert vars(engine.cfg) == original
    assert not backend.paths[-1].exists()
    backend.failure = False
    segments, info = model.transcribe(recording)
    assert backend.calls[-1]["language"] is None
    assert backend.calls[-1]["beam_size"] == 5
    assert backend.calls[-1]["vad_filter"] is True
    assert info.vad_options == {"min_silence_duration_ms": 500}
    assert segments[0].words is None
    assert info.language == "es" and info.language_probability == 0.74
    assert info.all_language_probs == [("es", 0.74), ("pt", 0.26)]
    assert len(backend.load) == 1
    assert vars(engine.cfg) == original


def test_concurrent_calls_share_model_and_isolate_request_evidence(backend, recording):
    model = WhisperModel("tiny", device="cpu")
    backend.concurrent = Barrier(2)

    def call(code):
        _, info = model.transcribe(recording, language=code)
        return info.language, info.transcription_options["language"]

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(call, ["es", "fr"])) == [("es", "es"), ("fr", "fr")]
    assert len(backend.load) == 1


def test_silent_result_keeps_measured_input_duration(backend, recording):
    backend.empty = True
    segments, info = WhisperModel("tiny", device="cpu").transcribe(recording)
    assert segments == [] and info.duration == 1 and info.duration_after_vad == 0


@pytest.mark.parametrize(
    "source,rate,params",
    [
        (io.BytesIO(wav()), None, (16000, 16000, 1, 2)),
        (np.array([-1.0, 1.0], dtype=np.float32), 8000, (2, 8000, 1, 2)),
        (np.array([-32768, 32767], dtype=np.int16), None, (2, 16000, 1, 2)),
    ],
)
def test_array_and_stream_inputs_have_native_pcm_and_are_cleaned(backend, source, rate, params):
    model = WhisperModel("tiny", device="cpu")
    model.transcribe(source, sample_rate=rate)
    assert backend.params == params
    if isinstance(source, np.ndarray):
        assert backend.samples == bytes.fromhex("0080ff7f")
    assert not backend.paths[0].exists()


def test_detector_cache_covers_options_file_identity_and_caller_mutation(backend, recording):
    observed = []

    def detect(*, audio, **kwargs):
        observed.append((len(audio), kwargs))
        return "de", 0.79, [("de", 0.79), ("en", 0.21)]

    backend.detect_language = detect
    model = WhisperModel("tiny", device="cpu")
    first = model.detect_language(recording)
    first[2].clear()
    assert model.detect_language(recording) == ("de", 0.79, [("de", 0.79), ("en", 0.21)])
    assert len(observed) == 1
    args = {
        "vad_filter": True,
        "vad_parameters": {"threshold": 0.6},
        "language_detection_segments": 2,
        "language_detection_threshold": 0.72,
    }
    model.detect_language(recording, **args)
    assert observed[-1] == (16000, args)
    recording.write_bytes(wav(frames=8000))
    model.detect_language(recording, **args)
    assert observed[-1] == (8000, args)
    assert len(observed) == 3
    model.clear_language_cache()
    backend.detect_language = lambda **kwargs: ("fr", float("nan"), [])
    with pytest.raises(ASROutputError):
        model.detect_language(recording)


@pytest.mark.parametrize(
    "args",
    [
        {"cpu_threads": -1},
        {"num_workers": 0},
        {"device_index": []},
        {"device_index": True},
        {"device": "tpu"},
        {"download_root": ""},
        {"local_files_only": 1},
    ],
)
def test_bad_constructor_controls_fail_before_loading(backend, args):
    with pytest.raises(ValueError):
        WhisperModel("tiny", **args)
    assert not backend.load


def test_unsupported_models_and_keywords_are_explicit(backend, tmp_path):
    with pytest.raises(ConfigurationError, match="Invalid model name"):
        WhisperModel(str(tmp_path))
    with pytest.raises(TypeError):
        WhisperModel("tiny", revision="unavailable")
    with pytest.raises(TypeError):
        WhisperModel("tiny").transcribe("missing.wav", unrecognized=True)
    assert not backend.load


@pytest.mark.parametrize(
    "kwargs",
    [
        {"beam_size": 0},
        {"task": "caption"},
        {"vad_filter": False, "vad_parameters": {"threshold": 0.2}},
        {"clip_timestamps": "1,3"},
        {"sample_rate": 12345},
        {"word_timestamps": "yes"},
        {"hotwords": "tea", "prefix": "coffee"},
        {"enrich": "false"},
        {"diarize": 1},
        {"language_detection_threshold": -0.4},
        {"language_detection_threshold": None},
        {"language_detection_segments": 1.5},
    ],
)
def test_bad_transcription_options_are_explicit(backend, recording, kwargs):
    with pytest.raises(ValueError):
        WhisperModel("tiny").transcribe(recording, **kwargs)
    assert not backend.load


def test_hotwords_and_iterable_prompt_are_delivered_without_a_prefix(backend, recording):
    model = WhisperModel("tiny", device="cpu")
    model.transcribe(recording, hotwords="tea", initial_prompt=iter([7, 8]), temperature=[0.0, 0.5])
    assert backend.calls[0]["hotwords"] == "tea"
    assert backend.calls[0]["initial_prompt"] == [7, 8]
    assert backend.calls[0]["temperature"] == (0.0, 0.5)


def test_unavailable_cuda_selects_and_reports_cpu(backend, recording, monkeypatch):
    from transcription import device

    monkeypatch.setattr(device, "_detect_ctranslate2_cuda", lambda: (False, 0, "absent"))
    model = WhisperModel("tiny", device="cuda", compute_type="FLOAT16")
    model.transcribe(recording)
    _, selected = backend.load[0]
    assert selected["device"] == model.device == model.last_transcript.meta["asr_device"] == "cpu"
    assert (
        selected["compute_type"]
        == model.compute_type
        == model.last_transcript.meta["asr_compute_type"]
        == "int8"
    )


def test_missing_and_malformed_detector_measurements(backend, recording):
    model = WhisperModel("tiny", device="cpu")
    backend.detect_language = lambda **kwargs: ("es", None)
    assert model.detect_language(recording) == ("es", None, None)
    model.clear_language_cache()
    for malformed in [("es", True), ("", 0.1), ("es", 0.1, "bad"), ("es", 0.1, [("es", -1.0)])]:
        backend.detect_language = lambda answer=malformed, **kwargs: answer
        with pytest.raises(ASROutputError):
            model.detect_language(recording)


def test_recorded_backend_options_bind_to_installed_faster_whisper(backend, recording):
    import faster_whisper

    model = WhisperModel("tiny", device="cpu")
    model.transcribe(recording)
    name, options = backend.load[0]
    inspect.signature(faster_whisper.WhisperModel).bind(name, **options)
    inspect.signature(faster_whisper.WhisperModel.transcribe).bind(
        object(), recording, **backend.calls[0]
    )
