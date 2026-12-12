"""Test the installed sample commands without fetching any external data."""

from __future__ import annotations

import os
import shlex
import struct
import wave
from pathlib import Path

import pytest

from transcription import samples
from transcription.cli import build_parser, main
from transcription.exceptions import SampleExistsError


@pytest.mark.parametrize("count", [2, 3, 4])
def test_all_advertised_counts_write_the_promised_pcm(tmp_path, capsys, count):
    directory = tmp_path / "new folder"
    args = ["samples", "generate", "--speakers", str(count), "--output", str(directory)]
    assert main(args) == 0
    output = capsys.readouterr().out
    path = directory / f"synthetic_{count}speaker.wav"
    assert str(path) in output and "no spoken words" in output
    assert "raw_audio" in output and "Ready to transcribe" not in output
    before = path.read_bytes()
    with wave.open(str(path), "rb") as audio:
        assert audio.getparams()[:3] == (1, 2, 16_000)
        assert audio.getnframes() == count * 2 * 48_000 + (count * 2 - 1) * 3200
        for i, frequency in enumerate([120, 220, 320, 420][:count] * 2):
            if i:
                assert audio.readframes(3200) == bytes(6400)
            values = struct.unpack("<48000h", audio.readframes(48_000))
            crossings = sum(a <= 0 < b for a, b in zip(values[:-1], values[1:], strict=True))
            assert crossings == 3 * frequency
        assert not audio.readframes(1)
    assert main([*args, "--force"]) == 0
    assert path.read_bytes() == before
    assert list(directory.iterdir()) == [path]


def test_two_tone_legacy_entry_point_and_default_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert main(["samples", "generate"]) == 0
    generated = tmp_path / "raw_audio" / "synthetic_2speaker.wav"
    old = tmp_path / "legacy.wav"
    old.write_bytes(b"old")
    samples.generate_synthetic_2speaker(old)
    assert old.read_bytes() == generated.read_bytes()


@pytest.mark.parametrize("count", [1, 5, True, 3.0])
def test_invalid_counts_cannot_create_a_partial_file(tmp_path, count):
    with pytest.raises(ValueError, match="tones"):
        samples.generate_synthetic_tones(tmp_path / "new" / "test.wav", count)
    assert not list(tmp_path.iterdir())


def test_interrupted_generation_keeps_the_previous_wav(tmp_path, monkeypatch, capsys):
    destination = tmp_path / "synthetic_2speaker.wav"
    destination.write_bytes(b"keep")

    def fail(self, data):
        raise OSError("disk full")

    monkeypatch.setattr(wave.Wave_write, "writeframesraw", fail)
    assert main(["samples", "generate", "--force", "--output", str(tmp_path)]) == 1
    assert "disk full" in capsys.readouterr().err
    assert destination.read_bytes() == b"keep"
    assert list(tmp_path.iterdir()) == [destination]


def test_no_overwrite_if_target_appears_while_generating(tmp_path, monkeypatch):
    destination = tmp_path / "fixture.wav"
    original = os.link

    def race(source, target):
        destination.write_bytes(b"saved by another process")
        original(source, target)

    monkeypatch.setattr(samples.os, "link", race)
    with pytest.raises(SampleExistsError) as failure:
        samples.generate_synthetic_tones(destination, 2)
    assert failure.value.existing_files == [destination]
    assert destination.read_bytes() == b"saved by another process"
    assert list(tmp_path.iterdir()) == [destination]


def test_instructions_match_the_cache_and_project_even_with_spaces(tmp_path, monkeypatch, capsys):
    cache = tmp_path / "Ada's audio"
    root = tmp_path / "two words"
    monkeypatch.setenv("SLOWER_WHISPER_SAMPLES", str(cache))
    command = ["samples", "download", "mini_diarization"]
    assert main(command) == 1
    error = capsys.readouterr().err
    kaggle = next(line for line in error.splitlines() if line.strip().startswith("kaggle "))
    args = shlex.split(kaggle)
    target = Path(args[args.index("-p") + 1])
    assert target == cache / "mini_diarization"
    recording = target / "dataset" / "test" / "test.wav"
    recording.parent.mkdir(parents=True)
    recording.write_bytes(b"recording")

    assert main(command) == 0
    copy = shlex.split(capsys.readouterr().out.splitlines()[-1])
    assert copy == ["slower-whisper", "samples", "copy", "mini_diarization"]
    assert main([*copy[1:], "--root", str(root)]) == 0
    suggestion = shlex.split(capsys.readouterr().out.splitlines()[-1])
    assert suggestion == ["slower-whisper", "transcribe", "--root", str(root)]
    assert build_parser().parse_args(suggestion[1:]).root == root
    copied = root / "raw_audio" / "mini_diarization_test.wav"
    assert copied.read_bytes() == recording.read_bytes()


def test_directory_is_not_a_cached_recording(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("SLOWER_WHISPER_SAMPLES", str(tmp_path))
    (tmp_path / "mini_diarization/dataset/test/test.wav").mkdir(parents=True)
    assert main(["samples", "download", "mini_diarization"]) == 1
    assert "requires manual download" in capsys.readouterr().err
    assert main(["samples", "copy", "mini_diarization", "--root", str(tmp_path)]) == 1
    assert "Test files missing" in capsys.readouterr().err
    assert not (tmp_path / "raw_audio").exists()


def test_failed_copy_preserves_existing_file(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("SLOWER_WHISPER_SAMPLES", str(tmp_path))
    source = tmp_path / "mini_diarization/dataset/test/test.wav"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"recording")
    destination = tmp_path / "raw_audio/mini_diarization_test.wav"
    destination.parent.mkdir()
    destination.write_bytes(b"old")

    def fail(src, path):
        Path(path).write_bytes(b"incomplete")
        raise OSError("copy failed")

    monkeypatch.setattr(samples.shutil, "copy", fail)
    assert main(["samples", "copy", "mini_diarization", "--root", str(tmp_path), "-f"]) == 1
    assert "copy failed" in capsys.readouterr().err
    assert destination.read_bytes() == b"old"
    assert list(destination.parent.iterdir()) == [destination]


def test_unknown_action_from_a_programmatic_caller_is_reported(capsys):
    from argparse import Namespace

    from transcription.cli_commands.samples import handle_samples_command

    assert handle_samples_command(Namespace(samples_action="unknown")) == 1
    assert "Unknown samples action" in capsys.readouterr().err


def test_dogfood_reports_no_speech_for_synthetic_reuse(tmp_path, monkeypatch, capsys):
    from transcription import dogfood, writers
    from transcription.models import Transcript

    monkeypatch.setenv("SLOWER_WHISPER_CACHE_ROOT", str(tmp_path / "cache"))
    target = tmp_path / "whisper_json" / "synthetic_2speaker.json"
    target.parent.mkdir()
    writers.write_json(Transcript("synthetic_2speaker.wav", "en", []), target)
    before = target.read_bytes()
    args = ["--sample", "synthetic", "--root", str(tmp_path), "--skip-transcribe", "--skip-llm"]
    assert dogfood.main(args) == 0
    output = capsys.readouterr().out
    assert "no speech" in output and "Segments: 0" in output
    assert target.read_bytes() == before
