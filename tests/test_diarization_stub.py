"""The simulated diarizer may assign passages, but it cannot create them."""

import json
import sys
import wave

import pytest

from transcription import Segment, Transcript, TranscriptionConfig, load_transcript, save_transcript
from transcription.diarization import Diarizer
from transcription.diarization_orchestrator import _maybe_run_diarization


@pytest.fixture
def recording(tmp_path, monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setenv("SLOWER_WHISPER_PYANNOTE_MODE", "stub")
    path = tmp_path / "sample.wav"
    with wave.open(str(path), "wb") as out:
        out.setparams((1, 2, 16_000, 0, "NONE", "not compressed"))
        out.writeframes(bytes(4 * 16_000 * 2))
    return path


def assign(path, segments):
    config = TranscriptionConfig(enable_diarization=True, diarization_device="cpu")
    return _maybe_run_diarization(Transcript(path.name, "en", segments), path, config)


def test_stub_does_not_add_speakers_or_turns_to_silence(recording):
    result = assign(recording, [])
    assert result.speakers == [] and result.turns == []
    assert result.meta["diarization"]["num_speakers"] == 0


@pytest.mark.parametrize("frames", [3200, 96000])
def test_intervals_use_the_actual_wav_even_without_soundfile(recording, monkeypatch, frames):
    monkeypatch.setitem(sys.modules, "soundfile", None)
    with wave.open(str(recording), "wb") as out:
        out.setparams((1, 2, 16_000, 0, "NONE", "not compressed"))
        out.writeframes(bytes(frames * 2))
    left, right = Diarizer().run(recording)
    assert left.start == 0 and left.end == right.start == frames / 32_000
    assert right.end == frames / 16_000


def test_simulation_uses_the_first_audio_stream_for_flac(recording, monkeypatch):
    import av
    import numpy as np

    path = recording.with_suffix(".flac")
    with av.open(str(path), "w") as container:
        stream = container.add_stream("flac", rate=8000)
        stream.layout = "mono"
        frame = av.AudioFrame.from_ndarray(np.zeros((1, 17013), dtype=np.int16), layout="mono")
        frame.sample_rate = 8000
        for packet in stream.encode(frame):
            container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)

    monkeypatch.setitem(sys.modules, "soundfile", None)
    first, second = Diarizer().run(path)
    assert first.start == 0
    assert first.end == second.start == 17013 / 16000
    assert second.end == 17013 / 8000


def test_broken_audio_does_not_get_default_turns(recording):
    recording.write_bytes(b"invalid recording")
    result = assign(recording, [Segment(4, 0, 1, "example")])
    assert result.meta["diarization"]["status"] == "error"
    assert result.speakers is result.turns is None


def test_empty_wave_has_no_simulated_duration(recording):
    with wave.open(str(recording), "wb") as out:
        out.setparams((1, 2, 16_000, 0, "NONE", "not compressed"))
    with pytest.raises(RuntimeError, match="nonempty audio"):
        Diarizer().run(recording)


def test_stub_uses_only_aligned_segments_and_preserves_unassigned_segments(recording):
    result = assign(
        recording,
        [
            Segment(12, 0.1, 0.5, "alpha"),
            Segment(5, 0.5, 1.2, "beta"),
            Segment(7, 2.5, 3.5, "gamma"),
            Segment(9, 3.9, 3.9, "no duration"),
        ],
    )
    path = recording.with_suffix(".json")
    save_transcript(result, path)
    assert json.loads(path.read_bytes())["meta"]["diarization"]["backend"] == "stub"
    saved = load_transcript(path, strict=True)
    assert saved.meta["diarization"]["status"] == "ok"
    assert saved.meta["diarization"]["num_speakers"] == 2
    assert [speaker["num_segments"] for speaker in saved.speakers] == [2, 1]
    assert [s.speaker["id"] if s.speaker else None for s in saved.segments] == [
        "spk_0",
        "spk_0",
        "spk_1",
        None,
    ]
    assert [(t["segment_ids"], t["text"], t["start"], t["end"]) for t in saved.turns] == [
        ([12, 5], "alpha beta", 0.1, 1.2),
        ([7], "gamma", 2.5, 3.5),
    ]


def test_stub_failure_reports_the_selected_backend(recording, monkeypatch):
    def fail(*args):
        raise RuntimeError("test failure")

    monkeypatch.setattr("transcription.diarization.Diarizer.run", fail)
    result = assign(recording, [Segment(0, 0, 1, "example")])
    assert result.meta["diarization"]["backend"] == "stub"
    assert result.meta["diarization"]["status"] == "error"
    assert result.segments[0].speaker is None


def test_voice_in_only_one_half_does_not_imply_two_speakers(recording):
    result = assign(recording, [Segment(45, 2.5, 3.1, "Hello")])
    assert len(result.speakers) == len(result.turns) == 1
    assert result.meta["diarization"]["num_speakers"] == 1
    assert result.turns[0]["segment_ids"] == [45]
    assert result.turns[0]["speaker_id"] == result.segments[0].speaker["id"]


@pytest.mark.parametrize("pause", [0.0, 1.0])
def test_retrieval_keeps_speech_beyond_the_last_assignment(recording, pause):
    from transcription.chunking import ChunkingConfig, build_chunks

    result = assign(recording, [Segment(1, 0, 1, "first"), Segment(2, 4, 5, "last")])
    (chunk,) = build_chunks(result, ChunkingConfig(pause_split_threshold_s=pause))
    assert chunk.segment_ids == [1, 2]
    assert chunk.text == "first last"
    assert result.turns[0]["segment_ids"] == [1]
    assert result.segments[1].speaker is None
