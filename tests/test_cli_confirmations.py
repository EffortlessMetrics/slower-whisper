"""Exercise every destructive confirmation against isolated, disposable local data."""

from __future__ import annotations

import io
import sys
from unittest.mock import Mock

import numpy as np
import pytest

from transcription import EmbeddingSpace, SpeakerRegistry
from transcription._speaker_vectors import SpeakerVector
from transcription.cli import main


@pytest.fixture(params=["cache", "samples", "generate", "speaker"])
def operation(request, tmp_path, monkeypatch):
    root = tmp_path / "cache"
    monkeypatch.setenv("SLOWER_WHISPER_CACHE_ROOT", str(root))
    monkeypatch.setenv("SLOWER_WHISPER_SAMPLES", str(root / "samples"))
    if request.param == "cache":
        target = root / "whisper" / "saved"
        target.parent.mkdir(parents=True)
        target.write_bytes(b"keep")
        return [
            "cache",
            "--clear",
            "whisper",
        ], lambda: target.is_file() and target.read_bytes() == b"keep"

    if request.param == "generate":
        target = tmp_path / "synthetic_2speaker.wav"
        target.write_bytes(b"keep")
        return [
            "samples",
            "generate",
            "--output",
            str(tmp_path),
        ], lambda: target.read_bytes() == b"keep"

    if request.param == "samples":
        source = root / "samples/mini_diarization/dataset/test/test.wav"
        source.parent.mkdir(parents=True)
        source.write_bytes(b"new")
        target = tmp_path / "raw_audio" / "mini_diarization_test.wav"
        target.parent.mkdir()
        target.write_bytes(b"keep")
        return [
            "samples",
            "copy",
            "mini_diarization",
            "--root",
            str(tmp_path),
        ], lambda: target.read_bytes() == b"keep"

    db = tmp_path / "profiles.db"
    with SpeakerRegistry(db) as registry:
        space = EmbeddingSpace("test", "test", "weights", 3, "test")
        key = registry.register_speaker("Reader", SpeakerVector(np.array([1.0, 0, 0]), space))

    def present():
        with SpeakerRegistry(db) as reader:
            return reader.get_speaker(key) is not None

    return ["speakers", "delete", key, "--registry", str(db)], present


def terminal(monkeypatch, response):
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    reply = (
        Mock(side_effect=response) if isinstance(response, type) else Mock(return_value=response)
    )
    monkeypatch.setattr("builtins.input", reply)
    return reply


@pytest.mark.parametrize("failure", [KeyboardInterrupt, EOFError])
def test_interruption_leaves_previous_data(operation, monkeypatch, capsys, failure):
    argv, unchanged = operation
    reply = terminal(monkeypatch, failure)
    try:
        code = main(argv)
    except (KeyboardInterrupt, EOFError):
        pytest.fail("Confirmation let an input interruption escape")
    assert code == 130 and unchanged()
    reply.assert_called_once()
    captured = capsys.readouterr()
    assert "Cancelled." in captured.err
    assert "Traceback" not in captured.err and "Unexpected error" not in captured.err


@pytest.mark.parametrize("answer", ["", "n", "yes please", "Y", "yes", "  YeS  "])
def test_only_an_explicit_yes_proceeds(operation, monkeypatch, capsys, answer):
    argv, unchanged = operation
    reply = terminal(monkeypatch, answer)
    assert main(argv) == 0
    reply.assert_called_once()
    assert reply.call_args.args[0].endswith("[y/N] ")
    accepted = answer.strip().lower() in {"y", "yes"}
    assert unchanged() is not accepted
    assert ("Aborted." in capsys.readouterr().out) is not accepted


@pytest.mark.parametrize("stdin", ["pipe", "closed", "missing"])
def test_unattended_operation_requires_force_without_reading_stdin(
    operation, monkeypatch, capsys, stdin
):
    argv, unchanged = operation
    stream = io.StringIO("yes\n")
    if stdin == "closed":
        stream.close()
    monkeypatch.setattr(sys, "stdin", None if stdin == "missing" else stream)
    reply = Mock(side_effect=AssertionError("must not read redirected input"))
    monkeypatch.setattr("builtins.input", reply)
    assert main(argv) == 1 and unchanged()
    assert "--force" in capsys.readouterr().err
    assert main([*argv, "--force"]) == 0 and not unchanged()
    reply.assert_not_called()


def test_unattended_refusal_and_force_both_skip_cache_scan(tmp_path, monkeypatch):
    monkeypatch.setenv("SLOWER_WHISPER_CACHE_ROOT", str(tmp_path))
    monkeypatch.setattr(sys, "stdin", None)
    scan = Mock(side_effect=AssertionError("only a terminal prompt needs the cache size"))
    monkeypatch.setattr("transcription.cli_commands.cache.get_cache_size", scan)
    argv = ["cache", "--clear", "whisper"]
    assert main(argv) == 1
    assert main([*argv, "--force"]) == 0
    scan.assert_not_called()


def test_interrupt_during_cache_scan_leaves_data(tmp_path, monkeypatch):
    monkeypatch.setenv("SLOWER_WHISPER_CACHE_ROOT", str(tmp_path))
    target = tmp_path / "whisper" / "saved"
    target.parent.mkdir()
    target.write_bytes(b"keep")
    answer = terminal(monkeypatch, "yes")
    scan = Mock(side_effect=KeyboardInterrupt)
    monkeypatch.setattr("transcription.cli_commands.cache.get_cache_size", scan)
    assert main(["cache", "--clear", "whisper"]) == 130
    assert target.read_bytes() == b"keep"
    answer.assert_not_called()
