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


@pytest.mark.parametrize(
    ("entered", "suggestion"),
    [
        ("trancribe", "transcribe"),
        ("SAMPles", "samples"),
        ("spekerS", "speakers"),
        ("benchark", "benchmark"),
        ("enrihc", "enrich"),
    ],
)
def test_close_command_names_get_stderr_hints_without_execution(entered, suggestion, capsys):
    with pytest.raises(SystemExit) as exc:
        main([entered])
    assert exc.value.code == 2
    out = capsys.readouterr()
    assert not out.out
    assert "invalid choice" in out.err
    assert f"Did you mean 'slower-whisper {suggestion}'?" in out.err


@pytest.mark.parametrize(
    "args",
    [
        [],
        ["abcd"],
        ["a" * 100],
        ["--trancribe"],
        ["transcribe", "--device", "trancribe"],
        ["enrich", "--no-such-flag"],
        ["speakers", "trancribe"],
    ],
)
def test_other_parse_errors_keep_their_original_diagnostic(args, capsys):
    with pytest.raises(SystemExit) as exc:
        main(args)
    assert exc.value.code == 2
    error = capsys.readouterr().err
    assert "error:" in error and "Did you mean" not in error


@pytest.fixture
def cache_home(tmp_path, monkeypatch):
    root = tmp_path / "cache"
    monkeypatch.setenv("SLOWER_WHISPER_CACHE_ROOT", str(root))
    monkeypatch.setenv("HF_HOME", str(root / "hf"))
    monkeypatch.setenv("TORCH_HOME", str(root / "torch"))
    monkeypatch.setenv("SLOWER_WHISPER_SAMPLES", str(root / "samples"))
    return root


@pytest.mark.parametrize("selected", ["whisper", "enrichment", "all"])
def test_empty_interactive_cache_clear_is_read_only(cache_home, selected, monkeypatch, capsys):
    reply = terminal(monkeypatch, "yes")
    args = ["cache", "--clear", selected]
    assert main(args) == 0
    assert not cache_home.exists()
    (cache_home / "whisper").mkdir(parents=True)
    (cache_home / "enrichment").mkdir()
    unrelated = cache_home / "enrichment/other"
    unrelated.write_text("stay")
    before = sorted(cache_home.rglob("*"))
    assert main(args) == 0
    assert sorted(cache_home.rglob("*")) == before
    assert unrelated.read_text() == "stay"
    reply.assert_not_called()
    assert capsys.readouterr().out.count("already empty") == 2


@pytest.mark.parametrize("kind", ["whisper", "enrichment"])
def test_zero_byte_entry_still_needs_confirmation(cache_home, kind, monkeypatch):
    entry = cache_home / kind / "measurements.sqlite3"
    entry.parent.mkdir(parents=True)
    entry.touch()
    reply = terminal(monkeypatch, "n")
    assert main(["cache", "--clear", kind]) == 0
    assert entry.is_file()
    reply.assert_called_once()
    assert "0.0 B" in reply.call_args.args[0]


def test_enrichment_reports_only_the_bytes_it_can_clear(cache_home, monkeypatch, capsys):
    root = cache_home / "enrichment"
    root.mkdir(parents=True)
    for suffix in ("", "-shm", "-wal", "-journal"):
        (root / f"measurements.sqlite3{suffix}").write_bytes(b"123")
    unrelated = root / "example.data"
    unrelated.write_bytes(b"other files")
    assert main(["cache", "--show"]) == 0
    out = capsys.readouterr().out
    assert f"{root} (12.0 B)" in out
    assert "Total:        12.0 B" in out
    reply = terminal(monkeypatch, "yes")
    assert main(["cache", "--clear", "enrichment"]) == 0
    assert "12.0 B" in reply.call_args.args[0]
    assert list(root.iterdir()) == [unrelated]
    assert unrelated.read_bytes() == b"other files"


def test_cache_size_tolerates_disappearing_database_side_file(cache_home, monkeypatch):
    from transcription.cli_commands.cache import _cache_size

    root = cache_home / "enrichment"
    root.mkdir(parents=True)
    (root / "measurements.sqlite3").write_bytes(b"live")
    side = root / "measurements.sqlite3-wal"
    side.write_bytes(b"transient")
    is_file = type(side).is_file

    def closing(path):
        present = is_file(path)
        if path == side:
            path.unlink()
        return present

    monkeypatch.setattr(type(side), "is_file", closing)
    assert _cache_size("enrichment", root) == 4
    assert not side.exists()
