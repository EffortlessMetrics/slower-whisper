"""Standalone benchmark reports preserve the canonical result and their detailed rows."""

from __future__ import annotations

import json
import os
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks import eval_asr, eval_diarization
from transcription.benchmark.baselines import create_baseline_from_result
from transcription.benchmark.results import BenchmarkResult
from transcription.receipt import build_receipt


def _read(output):
    report = json.loads(output.read_text(encoding="utf-8"))
    measured = BenchmarkResult.from_dict(report["benchmark_result"])
    assert measured.to_dict() == report["benchmark_result"]
    return report, measured


def _markdown(path: Path, result: BenchmarkResult):
    text = path.read_text(encoding="utf-8")
    assert json.loads(text.split("```json\n")[-1].split("\n```")[0]) == result.to_dict()


@pytest.fixture
def manifest(tmp_path):
    audio = tmp_path / "fixture.wav"
    with wave.open(str(audio), "wb") as stream:
        stream.setparams((1, 2, 16000, 0, "NONE", ""))
        stream.writeframes(b"\0\0" * 16000)
    path = tmp_path / "selection.jsonl"
    path.write_text(
        json.dumps({"id": "one", "audio_path": audio.name, "reference_text": "hello"}) + "\n",
        encoding="utf-8",
    )
    return path


def transcript(model="tiny"):
    receipt = build_receipt(
        model=model,
        device="cpu",
        compute_type="int8",
        backend="faster-whisper",
        model_revision="version1",
        model_load_attempts=[
            {
                "device": "cuda",
                "compute_type": "float16",
                "outcome": "failed",
                "reason_code": "unavailable",
            },
            {"device": "cpu", "compute_type": "int8", "outcome": "loaded"},
        ],
    )
    return SimpleNamespace(
        segments=[SimpleNamespace(text="Hello!", end=0.25)], meta={"receipt": receipt.to_dict()}
    )


def test_asr_json_and_markdown_share_the_observed_runtime_and_selection(
    manifest, tmp_path, monkeypatch
):
    monkeypatch.setattr(eval_asr.ASREvaluationSession, "transcribe", lambda *a, **kw: transcript())
    output = tmp_path / "results.json"
    md = tmp_path / "results.md"

    def run():
        assert eval_asr.run_eval(manifest, output_json=output, output_md=md) == 0
        report, result = _read(output)
        assert report["average_wer"] == 0
        assert report["samples"][0]["duration_sec"] == pytest.approx(1.0)
        assert result.metrics[0].value == 0
        assert result.receipt.measurement == "measured"
        assert result.receipt.evidence == "unverified"
        assert result.receipt.model_revision == "version1"
        assert result.receipt.device == "cpu" and result.receipt.compute_type == "int8"
        assert result.receipt.model == "tiny"
        assert "cuda" in json.dumps(result.config)
        assert str(tmp_path) not in json.dumps(result.config)
        _markdown(md, result)
        return result.receipt

    before = run()
    other = run()
    assert before.run_id != other.run_id
    assert before.stable_projection() == other.stable_projection()
    audio = tmp_path / "fixture.wav"
    audio.write_bytes(audio.read_bytes()[:-2] + b"\1\0")
    changed = run()
    assert changed.dataset_digest != before.dataset_digest
    assert changed.manifest_digest == before.manifest_digest
    manifest.write_text(manifest.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    assert run().manifest_digest != before.manifest_digest


def test_bundled_asr_marks_synthetic_and_does_not_invent_missing_runtime(tmp_path, monkeypatch):
    output = tmp_path / "report.json"
    monkeypatch.setattr(
        eval_asr.ASREvaluationSession,
        "transcribe",
        lambda *a, **kw: SimpleNamespace(segments=[], meta=None),
    )
    assert eval_asr.run_eval(eval_asr.DEFAULT_MANIFEST, limit=1, output_json=output) == 0
    report, result = _read(output)
    assert result.receipt.evidence == "synthetic_smoke"
    assert result.receipt.backend is result.receipt.device is result.receipt.model is None
    assert result.metrics[0].value == report["average_wer"] == 1.0


@pytest.mark.parametrize("problem", ["missing", "blank", "error", "empty"])
def test_no_false_asr_score_on_invalid_or_unmeasured_selection(
    manifest, tmp_path, monkeypatch, problem
):
    output = tmp_path / "result.json"
    if problem == "missing":
        (tmp_path / "fixture.wav").unlink()
    elif problem == "blank":
        manifest.write_text(
            manifest.read_text(encoding="utf-8").replace("hello", "...."), encoding="utf-8"
        )
    elif problem == "empty":
        manifest.write_text("", encoding="utf-8")

    def fail(*args, **kwargs):
        raise RuntimeError("sample body must stay out of errors")

    monkeypatch.setattr(eval_asr.ASREvaluationSession, "transcribe", fail)
    assert eval_asr.run_eval(manifest, output_json=output) == 1
    report, result = _read(output)
    assert result.receipt.measurement == ("unavailable" if problem == "empty" else "invalidated")
    assert "sample body" not in output.read_text(encoding="utf-8")
    assert report["average_wer"] is result.metrics[0].value is None
    with pytest.raises(ValueError):
        create_baseline_from_result(result)


def test_diarization_stub_is_explicit_and_readable_in_both_reports(tmp_path, monkeypatch):
    output = tmp_path / "result.json"
    md = tmp_path / "result.md"
    key = "SLOWER_WHISPER_PYANNOTE_MODE"
    monkeypatch.setenv(key, "missing")
    observed = []

    def score(*args, **kwargs):
        observed.append(os.environ[key])
        return eval_diarization.DerMetrics(0.0)

    monkeypatch.setattr(eval_diarization, "compute_der", score)
    assert (
        eval_diarization.main(
            [
                "--pyannote-mode",
                "stub",
                "--limit",
                "1",
                "--output-json",
                str(output),
                "--output-md",
                str(md),
            ]
        )
        == 0
    )
    report, result = _read(output)
    _markdown(md, result)
    assert result.receipt.manifest_digest == report["manifest_hash"]
    assert result.receipt.evidence == "synthetic_smoke"
    assert result.receipt.measurement == "simulated"
    assert result.receipt.backend == "stub"
    assert observed == ["missing"]
    assert report["config"]["pyannote_mode"] == "stub"
    assert "diarizer mode: `stub`" in md.read_text(encoding="utf-8")
    assert result.metrics[0].value == report["aggregate"]["avg_der"] == 0
    with pytest.raises(ValueError, match="Simulated"):
        create_baseline_from_result(result)


def test_empty_diarization_selection_cannot_leave_a_successful_report(
    manifest, tmp_path, monkeypatch
):
    manifest.write_text("", encoding="utf-8")
    output = tmp_path / "result.json"
    md = tmp_path / "result.md"
    monkeypatch.delenv("SLOWER_WHISPER_PYANNOTE_MODE", raising=False)
    assert (
        eval_diarization.main(
            [
                "--manifest",
                str(manifest),
                "--pyannote-mode",
                "stub",
                "--output-json",
                str(output),
                "--output-md",
                str(md),
            ]
        )
        == 1
    )
    report, result = _read(output)
    assert result.receipt.measurement == "unavailable"
    assert report["aggregate"]["avg_der"] is None
    assert all(m.value is None for m in result.metrics)
    _markdown(md, result)


def test_asr_session_reuses_requested_profile_through_fallback_and_closes_on_change(
    tmp_path, monkeypatch
):
    from contextlib import closing

    from transcription import TranscriptionConfig
    from transcription.benchmark import asr_session

    events = []

    class Engine:
        def __init__(self, cfg):
            events.append(("open", cfg.model_name, cfg.device))
            cfg.device = "cpu"

        def close(self):
            events.append("close")

    monkeypatch.setattr(asr_session, "TranscriptionEngine", Engine)

    def fake(*args, **kwargs):
        assert kwargs["root"].is_dir()
        assert isinstance(kwargs["_engine"], Engine)
        return transcript()

    monkeypatch.setattr(asr_session, "transcribe_file", fake)
    with closing(asr_session.ASREvaluationSession()) as session:
        for name in ["tiny", "tiny", "base"]:
            session.transcribe(tmp_path / "audio", TranscriptionConfig(model=name, device="cuda"))
    assert events == [("open", "tiny", "cuda"), "close", ("open", "base", "cuda"), "close"]


def test_combined_evaluator_respects_split_and_rejects_simulation_as_a_real_score(
    manifest, tmp_path, monkeypatch
):
    pytest.importorskip("pyannote.metrics.diarization")
    from benchmarks import eval_asr_diarization as both
    from transcription import TranscriptionConfig
    from transcription.benchmarks import EvalSample

    def meetings(split="test", limit=None):
        assert split == "dev"
        return [
            EvalSample(
                "ami",
                "recording",
                tmp_path / "fixture.wav",
                reference_transcript="Hello",
                reference_speakers=[{"speaker_id": "A", "start": 0, "end": 1}],
            )
        ]

    def fake(*args):
        value = transcript()
        value.meta["diarization"] = {"status": "ok", "backend": "pyannote.audio"}
        value.segments[0].speaker = {"id": "B"}
        value.segments[0].start = 0
        return value

    monkeypatch.setattr(both, "iter_ami_meetings", meetings)
    monkeypatch.setattr(eval_asr.ASREvaluationSession, "transcribe", fake)
    monkeypatch.setenv("SLOWER_WHISPER_PYANNOTE_MODE", "stub")
    config = TranscriptionConfig(model="tiny", device="cpu", enable_diarization=True)
    report = both.evaluate_dataset("ami", 1, config, split="dev")
    result = BenchmarkResult.from_dict(report["benchmark_result"])
    assert result.split == "dev" and result.receipt.backend == "faster-whisper"
    assert result.config["components"]["diarization"]["backend"] == "stub"
    assert result.receipt.measurement == "simulated"
    assert report["aggregate"]["avg_WER"] == 0
    assert report["aggregate"]["avg_DER"] == pytest.approx(0.75)
    with pytest.raises(ValueError, match="Simulated"):
        create_baseline_from_result(result)


@pytest.mark.parametrize("case", ["empty", "failed", "measured"])
def test_combined_librispeech_cli_handles_empty_failed_and_successful_sets(
    case, manifest, tmp_path, monkeypatch
):
    from benchmarks import eval_asr_diarization as both
    from transcription.benchmarks import EvalSample

    def speech(split, limit):
        assert split == "test-other"
        if case == "empty":
            return []
        return [
            EvalSample(
                "librispeech", "speech", tmp_path / "fixture.wav", reference_transcript="hello"
            )
        ]

    def fake(*args):
        if case == "failed":
            raise RuntimeError("private request text")
        return transcript()

    monkeypatch.setattr(both, "iter_librispeech", speech)
    monkeypatch.setattr(eval_asr.ASREvaluationSession, "transcribe", fake)
    path = tmp_path / "scores.json"
    actual = both.main(
        [
            "--dataset",
            "librispeech",
            "--device",
            "cpu",
            "--model",
            "tiny",
            "--output",
            str(path),
            "--split",
            "test-other",
        ]
    )
    assert actual == int(case != "measured")
    report, result = _read(path)
    assert (
        result.receipt.measurement
        == {"empty": "unavailable", "failed": "invalidated", "measured": "measured"}[case]
    )
    assert result.receipt.manifest_digest and result.split == "test-other"
    assert [x.name for x in result.metrics] == ["wer"]
    assert report["aggregate"]["avg_WER"] == (0 if case == "measured" else None)
    assert "private request text" not in path.read_text(encoding="utf-8")


def test_diarization_smoke_reader_rejects_old_disagreeing_and_wrong_backend_reports(
    tmp_path, monkeypatch
):
    from transcription.benchmark.diagnostics import read_diarization_report

    monkeypatch.delenv("SLOWER_WHISPER_PYANNOTE_MODE", raising=False)
    monkeypatch.setattr(
        eval_diarization, "compute_der", lambda *a, **kw: eval_diarization.DerMetrics(0.0)
    )
    output = tmp_path / "result.json"
    args = [
        "--pyannote-mode",
        "stub",
        "--output-json",
        str(output),
        "--output-md",
        str(tmp_path / "report.md"),
    ]
    assert eval_diarization.main(args) == 0
    verified = read_diarization_report(output, backend="stub")
    assert verified.samples_evaluated == 3
    with pytest.raises(ValueError):
        read_diarization_report(output, backend="pyannote.audio")
    raw = json.loads(output.read_text(encoding="utf-8"))
    raw["aggregate"]["avg_der"] = 0.2
    output.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError):
        read_diarization_report(output, backend="stub")
    raw.pop("benchmark_result")
    output.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(KeyError):
        read_diarization_report(output, backend="stub")


def test_optional_real_run_does_not_report_stub_scores_or_overwrite_examples(
    tmp_path, monkeypatch, capsys
):
    from scripts import verify_all

    basedir = tmp_path / "benchmarks/data/diarization"
    basedir.mkdir(parents=True)
    (basedir / "manifest.jsonl").write_text("{}\n", encoding="utf-8")
    example = tmp_path / "benchmarks/DIARIZATION_REPORT_REAL.json"
    example.write_bytes(b"historical")
    monkeypatch.setattr(verify_all, "ROOT", tmp_path)
    monkeypatch.setattr(verify_all, "_has_pyannote_audio", lambda: True)
    monkeypatch.setenv("HF_TOKEN", "test")
    calls = []

    def fake_run(args, **kwargs):
        calls.append(args)
        output = Path(args[args.index("--output-json") + 1])
        assert output.parent == tmp_path / "benchmarks/results"
        output.parent.mkdir(exist_ok=True)
        output.write_text('{"aggregate":{"avg_der":0}}', encoding="utf-8")
        return 0

    monkeypatch.setattr(verify_all, "run", fake_run)
    monkeypatch.setenv("SLOWER_WHISPER_PYANNOTE_MODE", "stub")
    verify_all.eval_diarization_real()
    assert not calls
    monkeypatch.setenv("SLOWER_WHISPER_PYANNOTE_MODE", "auto")
    verify_all.eval_diarization_real()
    assert len(calls) == 1
    assert example.read_bytes() == b"historical"
    assert "Real diarization eval: avg_der" not in capsys.readouterr().out


@pytest.mark.parametrize(
    ("dataset", "split"), [("ami", "dev-clean"), ("librispeech", "dev"), ("librispeech", "../test")]
)
def test_combined_rejects_wrong_split_before_model_or_disk_access(dataset, split, monkeypatch):
    from benchmarks import eval_asr_diarization as both

    monkeypatch.setattr(both, "resolve_device", lambda *_: pytest.fail("loaded runtime"))
    with pytest.raises(SystemExit) as err:
        both.main(["--dataset", dataset, "--split", split])
    assert err.value.code == 2


def test_unique_settings_preserve_fallbacks_without_copying_per_sample_details():
    from transcription.benchmark.diagnostics import distinct_settings

    first = {"backend": "b", "tries": [{"device": "cuda"}, {"device": "cpu"}]}
    other = {"backend": "b", "tries": [{"device": "cpu"}]}
    assert distinct_settings([first, dict(reversed(first.items())), other, first]) == [first, other]


def test_copied_fixture_manifest_does_not_prove_origin_of_recordings(tmp_path):
    from transcription.benchmark.diagnostics import DiagnosticInputs

    manifest = tmp_path / "manifest.jsonl"
    manifest.write_bytes(eval_asr.DEFAULT_MANIFEST.read_bytes())
    other = tmp_path / "speech.wav"
    other.write_bytes(b"different")
    selected = DiagnosticInputs.manifest(manifest, eval_asr.DEFAULT_MANIFEST, [("clip", (other,))])
    assert selected.dataset == "local_manifest"


@pytest.mark.parametrize("score", [None, -0.1, float("inf"), float("nan")])
def test_diarization_does_not_retain_model_counts_as_valid_after_scoring_failure(
    score, tmp_path, monkeypatch
):
    monkeypatch.setattr(
        eval_diarization, "compute_der", lambda *a, **kw: eval_diarization.DerMetrics(score)
    )
    output = tmp_path / "diarization.json"
    assert (
        eval_diarization.main(
            [
                "--pyannote-mode",
                "stub",
                "--limit",
                "1",
                "--output-json",
                str(output),
                "--output-md",
                str(tmp_path / "report.md"),
            ]
        )
        == 1
    )
    payload, result = _read(output)
    assert result.samples_failed == 1 and not result.samples_evaluated
    assert result.receipt.measurement == "invalidated"
    assert payload["aggregate"]["speaker_count_accuracy"] is None
    assert payload["results"][0]["der"]["value"] is None


@pytest.mark.parametrize("damage", ["missing", "metric", "count", "error", "unit"])
def test_diarization_reader_checks_rows_and_coverage(damage, tmp_path, monkeypatch):
    from transcription.benchmark.diagnostics import read_diarization_report

    monkeypatch.setattr(
        eval_diarization, "compute_der", lambda *a, **kw: eval_diarization.DerMetrics(0.25)
    )
    output = tmp_path / "diarization.json"
    assert (
        eval_diarization.main(
            [
                "--pyannote-mode",
                "stub",
                "--output-json",
                str(output),
                "--output-md",
                str(tmp_path / "report.md"),
            ]
        )
        == 0
    )
    doc = json.loads(output.read_text())
    row = doc["results"][0]
    if damage == "missing":
        doc["results"].pop()
    elif damage == "metric":
        row["der"]["value"] = 0
    elif damage == "count":
        row["speaker_count"] = 42
    elif damage == "unit":
        doc["benchmark_result"]["metrics"][0]["unit"] = "%"
    else:
        row["error"] = "missing"
    output.write_text(json.dumps(doc))
    with pytest.raises(ValueError):
        read_diarization_report(output, backend="stub")
