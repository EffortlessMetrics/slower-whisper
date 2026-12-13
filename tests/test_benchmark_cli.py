"""CLI dry runs, routing and dataset configuration."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest


class TestDryRunValidation:
    """Tests for --dry-run flag and _perform_dry_run_validation function."""

    def test_dry_run_commonvoice_en_smoke_returns_zero_for_valid_manifest(self) -> None:
        """Dry-run returns exit code 0 for valid manifest (even if audio not staged)."""
        from transcription.benchmark_cli import handle_benchmark_run

        exit_code = handle_benchmark_run(
            track="asr",
            dataset="commonvoice_en_smoke",
            split="test",
            limit=None,
            output=None,
            verbose=False,
            mode=None,
            dry_run=True,
        )

        assert exit_code == 0

    def test_dry_run_invalid_track_returns_one(self) -> None:
        """Dry-run returns exit code 1 for invalid track."""
        from transcription.benchmark_cli import handle_benchmark_run

        exit_code = handle_benchmark_run(
            track="invalid_track",
            dataset="commonvoice_en_smoke",
            split="test",
            limit=None,
            output=None,
            verbose=False,
            mode=None,
            dry_run=True,
        )

        assert exit_code == 1

    def test_dry_run_invalid_dataset_for_track_returns_one(self) -> None:
        """Dry-run returns exit code 1 for dataset not supported by track."""
        from transcription.benchmark_cli import handle_benchmark_run

        exit_code = handle_benchmark_run(
            track="asr",
            dataset="ami",  # ami is not an ASR dataset
            split="test",
            limit=None,
            output=None,
            verbose=False,
            mode=None,
            dry_run=True,
        )

        assert exit_code == 1

    def test_dry_run_output_contains_expected_fields(self, capsys: pytest.CaptureFixture) -> None:
        """Dry-run output contains manifest path, schema version, samples, and staging info."""
        from transcription.benchmark_cli import handle_benchmark_run

        handle_benchmark_run(
            track="asr",
            dataset="commonvoice_en_smoke",
            split="test",
            limit=None,
            output=None,
            verbose=False,
            mode=None,
            dry_run=True,
        )

        captured = capsys.readouterr()
        output = captured.out

        # Check required output fields
        assert "Dry-run validation for asr/commonvoice_en_smoke:" in output
        assert "Manifest found:" in output
        assert "Schema version:" in output
        assert "Samples defined:" in output
        assert "Audio files staged:" in output
        assert "To stage audio:" in output

    def test_dry_run_uses_unicode_symbols(self, capsys: pytest.CaptureFixture) -> None:
        """Dry-run output uses Unicode check mark and warning symbols."""
        from transcription.benchmark_cli import handle_benchmark_run

        handle_benchmark_run(
            track="asr",
            dataset="commonvoice_en_smoke",
            split="test",
            limit=None,
            output=None,
            verbose=False,
            mode=None,
            dry_run=True,
        )

        captured = capsys.readouterr()
        output = captured.out

        # Should contain Unicode check mark for valid manifest fields
        assert "\u2713" in output  # CHECK mark

        # Should contain warning symbol for unstaged audio (commonvoice_en_smoke has 0 staged)
        assert "\u26a0" in output  # WARNING symbol

    def test_dry_run_does_not_run_benchmarks(self) -> None:
        """Dry-run mode exits early without running actual benchmarks."""
        from transcription.benchmark_cli import handle_benchmark_run

        # If benchmarks were run, this would try to load ASR model and fail
        # or take a long time. Dry-run should complete nearly instantly.
        with patch("transcription.benchmark_cli.get_benchmark_runner") as mock_runner:
            handle_benchmark_run(
                track="asr",
                dataset="commonvoice_en_smoke",
                split="test",
                limit=None,
                output=None,
                verbose=False,
                mode=None,
                dry_run=True,
            )

            # get_benchmark_runner should NOT be called in dry-run mode
            mock_runner.assert_not_called()

    def test_dry_run_respects_selection_csv_for_sample_count(
        self, capsys: pytest.CaptureFixture
    ) -> None:
        """Dry-run reads sample count from selection.csv for commonvoice_en_smoke."""
        from transcription.benchmark_cli import handle_benchmark_run

        handle_benchmark_run(
            track="asr",
            dataset="commonvoice_en_smoke",
            split="test",
            limit=None,
            output=None,
            verbose=False,
            mode=None,
            dry_run=True,
        )

        captured = capsys.readouterr()
        output = captured.out

        # selection.csv has 15 entries (from the test data)
        assert "Samples defined: 15" in output
        assert "from selection.csv" in output

    def test_dry_run_diarization_smoke_returns_zero(self) -> None:
        """Dry-run supports diarization speech smoke manifest validation."""
        from transcription.benchmark_cli import handle_benchmark_run

        exit_code = handle_benchmark_run(
            track="diarization",
            dataset="smoke",
            split="test",
            limit=None,
            output=None,
            verbose=False,
            mode=None,
            dry_run=True,
        )

        assert exit_code == 0

    def test_dry_run_diarization_smoke_tones_returns_zero(self) -> None:
        """Dry-run supports legacy diarization tone smoke manifest validation."""
        from transcription.benchmark_cli import handle_benchmark_run

        exit_code = handle_benchmark_run(
            track="diarization",
            dataset="smoke_tones",
            split="test",
            limit=None,
            output=None,
            verbose=False,
            mode=None,
            dry_run=True,
        )

        assert exit_code == 0


def test_diarization_smoke_runner_defaults_to_stub_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    """Smoke diarization runner defaults to stub mode when env is not explicitly set."""
    from transcription.benchmark_cli import DiarizationBenchmarkRunner

    monkeypatch.delenv("SLOWER_WHISPER_PYANNOTE_MODE", raising=False)
    runner = DiarizationBenchmarkRunner(track="diarization", dataset="smoke")
    assert runner._pyannote_mode_override == "stub"

    tones_runner = DiarizationBenchmarkRunner(track="diarization", dataset="smoke_tones")
    assert tones_runner._pyannote_mode_override == "stub"


def test_diarization_smoke_runner_respects_explicit_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    """Explicit SLOWER_WHISPER_PYANNOTE_MODE disables smoke-mode override."""
    from transcription.benchmark_cli import DiarizationBenchmarkRunner

    monkeypatch.setenv("SLOWER_WHISPER_PYANNOTE_MODE", "auto")
    runner = DiarizationBenchmarkRunner(track="diarization", dataset="smoke")
    assert runner._pyannote_mode_override is None


def test_smoke_backend_does_not_change_process_mode(monkeypatch, tmp_path):
    import os
    import wave

    from transcription.benchmark.recordings import diarization_runtime
    from transcription.benchmark_cli import DiarizationBenchmarkRunner
    from transcription.benchmarks import EvalSample
    from transcription.diarization import Diarizer

    key = "SLOWER_WHISPER_PYANNOTE_MODE"
    monkeypatch.delenv(key, raising=False)
    runner = DiarizationBenchmarkRunner(track="diarization", dataset="smoke")
    path = tmp_path / "smoke.wav"
    with wave.open(str(path), "wb") as writer:
        writer.setparams((1, 2, 16_000, 0, "NONE", "not compressed"))
        writer.writeframes(bytes(32_000))

    monkeypatch.setenv(key, "missing")
    run = runner.diarizer.run

    def check_mode(source):
        assert os.environ[key] == "missing"
        with pytest.raises(ImportError, match="forced"):
            Diarizer().run(source)
        return run(source)

    monkeypatch.setattr(runner.diarizer, "run", check_mode)
    pytest.importorskip("pyannote.metrics.diarization")
    sample = EvalSample(
        "smoke",
        "isolation",
        path,
        reference_speakers=[
            {"speaker_id": "A", "start": 0.0, "end": 0.5},
            {"speaker_id": "B", "start": 0.5, "end": 1.0},
        ],
    )
    scores = runner.evaluate_sample(sample)
    assert scores["der"] == 0 and scores["speaker_count_hyp"] == 2
    assert runner.runtime == {"backend": "stub"}
    assert diarization_runtime(runner.diarizer) == {"backend": "stub"}
    assert os.environ[key] == "missing"


def test_benchmark_run_passes_llm_delay_to_runner() -> None:
    """LLM delay is forwarded to the benchmark runner factory."""
    from transcription.benchmark_cli import BenchmarkMetric, BenchmarkResult, handle_benchmark_run

    dummy_result = BenchmarkResult(
        track="semantic",
        dataset="ami",
        split="test",
        samples_evaluated=1,
        samples_failed=0,
        metrics=[BenchmarkMetric(name="faithfulness", value=1.0, unit="/10")],
    )

    mock_runner = MagicMock()
    mock_runner.run.return_value = dummy_result

    with patch(
        "transcription.benchmark_cli.get_benchmark_runner", return_value=mock_runner
    ) as mock_get:
        exit_code = handle_benchmark_run(
            track="semantic",
            dataset="ami",
            split="test",
            limit=1,
            output=None,
            verbose=False,
            mode="summary",
            dry_run=False,
            gate=False,
            threshold_overrides=None,
            llm_delay_s=1.5,
        )

    assert exit_code == 0
    mock_get.assert_called_once_with(
        "semantic", "ami", "test", mode="summary", llm_delay_s=1.5, partial_results=True
    )
