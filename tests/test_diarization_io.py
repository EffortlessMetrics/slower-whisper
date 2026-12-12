"""Check the audio handed to pyannote independently of gated model weights."""

from __future__ import annotations

import sys
import wave
from types import SimpleNamespace

import numpy as np
import pytest

from transcription import diarization


def write_wave(path, samples):
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(16_000)
        output.writeframes(np.asarray(samples, dtype="<i2").tobytes())


def test_preloaded_audio_reaches_the_real_reader_without_a_codec(tmp_path, monkeypatch):
    reader = pytest.importorskip("pyannote.audio.core.io").Audio()
    from pyannote.core import Annotation
    from pyannote.core import Segment as Interval

    path = tmp_path / "actual samples.wav"
    samples = np.tile([-32768, -42, 0, 32767], 4000)
    write_wave(path, samples)
    monkeypatch.setitem(sys.modules, "torchcodec.decoders", None)

    def model(source, *, min_speakers, max_speakers):
        assert (min_speakers, max_speakers) == (1, 2)
        assert source["uri"] == path.stem
        data, rate = reader(source)
        assert rate == 16_000
        assert data.is_contiguous()
        np.testing.assert_array_equal(data.numpy(), samples[None, :] / 32768)
        annotation = Annotation(uri=source["uri"])
        annotation[Interval(0.5, 1.0)] = "right"
        annotation[Interval(0.0, 0.5)] = "left"
        return SimpleNamespace(speaker_diarization=annotation)

    engine = diarization.Diarizer(device="cpu", min_speakers=1, max_speakers=2)
    engine._pipeline = model
    turns = engine.run(path)
    assert [(turn.start, turn.end, turn.speaker_id) for turn in turns] == [
        (0.0, 0.5, "left"),
        (0.5, 1.0, "right"),
    ]


def test_usable_codec_keeps_the_path_and_avoids_preloading(tmp_path, monkeypatch):
    path = tmp_path / "input.wav"
    write_wave(path, [1, 2, 3])
    monkeypatch.setitem(sys.modules, "torchcodec.decoders", SimpleNamespace(AudioDecoder=object))

    def model(source, **kwargs):
        assert source == str(path)
        return SimpleNamespace(itertracks=lambda **options: [])

    engine = diarization.Diarizer()
    engine._pipeline = model
    assert engine.run(path) == []


@pytest.mark.parametrize("empty", [False, True])
def test_unreadable_input_cannot_fall_back_to_a_missing_decoder(tmp_path, monkeypatch, empty):
    pytest.importorskip("soundfile")
    path = tmp_path / "broken.wav"
    if empty:
        write_wave(path, [])
    else:
        path.write_bytes(b"partial recording")
    monkeypatch.setitem(sys.modules, "torchcodec.decoders", None)

    def unexpected(*args, **kwargs):
        pytest.fail("The decoder is unavailable and there is no waveform to process")

    engine = diarization.Diarizer()
    engine._pipeline = unexpected
    with pytest.raises(RuntimeError, match="broken.wav.*TorchCodec") as error:
        engine.run(path)
    assert error.value.__cause__ is not None
    if empty:
        assert "no samples" in str(error.value.__cause__)


def test_directory_is_rejected_before_loading_the_model(tmp_path, monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    with pytest.raises(FileNotFoundError, match="Audio file not found"):
        diarization.Diarizer().run(tmp_path)
