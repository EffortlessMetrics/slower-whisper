"""End-to-end evidence, privacy, split and CLI checks using deterministic model doubles."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import numpy as np
import pytest

from transcription import EmbeddingSpace, SpeakerEmbedder, SpeakerRegistry
from transcription._speaker_samples import SampleError
from transcription._speaker_vectors import SpeakerVector
from transcription.benchmark.results import BenchmarkResult, content_digest
from transcription.benchmark.voice import SpeakerIdentityBenchmarkRunner
from transcription.benchmark.voice_manifest import VoiceEvaluationError, load_corpus
from transcription.benchmark.voice_report import verify_evaluation
from transcription.cli import build_parser
from transcription.cli_commands.speakers import handle_speakers_command
from transcription.receipt import compute_config_hash

SPACE = EmbeddingSpace("resemblyzer", "model", "fixed-revision", 3, "mono-16k")
ALPHA = "reader-private-alpha"
BETA = "reader-private-beta"


def manifest(root: Path, source="synthetic"):
    clips = []
    for split in ("enrollment", "development", "test"):
        names = [ALPHA, BETA]
        if split == "enrollment":
            names.append(ALPHA)
        else:
            names.append(f"visitor-{split}")
        for name in names:
            number = len(clips) + 1
            filename = f"private-clip-{number}.wav"
            (root / filename).write_bytes(bytes([number]))
            clips.append(
                {
                    "speaker": name,
                    "path": filename,
                    "session": f"private-session-{split}",
                    "condition": "noise" if number == 9 else "clean",
                    "split": split,
                    **(
                        {"reviewed_single_speaker": True}
                        if split == "enrollment"
                        else {"known": name in {ALPHA, BETA}}
                    ),
                }
            )
    path = root / "input.json"
    path.write_text(json.dumps({"version": 1, "source": source, "clips": clips}))
    return path


def alter(path, index, /, **values):
    raw = json.loads(path.read_bytes())
    raw["clips"][index].update(values)
    path.write_text(json.dumps(raw))


def stub_model(monkeypatch):
    vectors = {
        1: [1, 0, 0],
        2: [0, 1, 0],
        3: [1, 0, 0],
        4: [1, 0, 0],
        5: [0, 1, 0],
        6: [0.6, 0, 0.8],
        7: [1, 0, 0],
        8: [0, 1, 0],
        9: [0.7, 0, 0.714],
    }

    def audio(self, path, *args):
        return np.full(48000, path.read_bytes()[0] / 32, dtype=np.float32), 16000

    def encode(self, samples, rate):
        row = vectors[int(samples[0] * 32)]
        if isinstance(row, Exception):
            raise row
        return SpeakerVector(np.asarray(row), SPACE)

    monkeypatch.setattr(SpeakerEmbedder, "_load_audio_segment", audio)
    monkeypatch.setattr(SpeakerEmbedder, "_encode", encode)
    monkeypatch.setattr(SpeakerEmbedder, "embedding_space", property(lambda _: SPACE))
    return vectors


@pytest.fixture
def model(monkeypatch):
    return stub_model(monkeypatch)


def runner(path):
    return SpeakerIdentityBenchmarkRunner(
        path, backend="resemblyzer", device="cpu", max_unknown_far=0
    )


def call(*args):
    return handle_speakers_command(build_parser().parse_args(["speakers", *map(str, args)]))


def evaluate(path, output, far=0):
    return call(
        "evaluate", path, "--backend", "resemblyzer", "--max-unknown-far", far, "--output", output
    )


def test_report_replays_without_raw_material_or_registry(tmp_path, model, monkeypatch, capsys):
    path = manifest(tmp_path)
    out = tmp_path / "private" / "result.json"

    def forbidden(*args, **kwargs):
        raise AssertionError("registry must stay closed")

    monkeypatch.setattr(SpeakerRegistry, "__init__", forbidden)
    # Held-out unknown passes a development threshold, so retain results but fail the target.
    assert evaluate(path, out) == 1
    assert out.exists()
    if os.name == "posix":
        assert stat.S_IMODE(out.stat().st_mode) == 0o600
    log = capsys.readouterr()
    raw = out.read_text()
    for private in (
        "private-clip",
        "private-session",
        ALPHA,
        BETA,
        "visitor-",
        str(tmp_path),
        "[1, 0, 0]",
    ):
        assert private not in log.out + log.err + raw
    doc = json.loads(raw)
    result = BenchmarkResult.from_dict(doc["benchmark_result"])
    assert result.receipt.evidence == "synthetic_smoke"
    assert result.receipt.measurement == "measured"
    assert (result.receipt.device, result.receipt.backend, result.receipt.model_revision) == (
        "cpu",
        "resemblyzer",
        "fixed-revision",
    )
    assert result.samples_evaluated == 3
    assert result.config["enrollment_clips"] == 3
    assert result.config["embedding_space"]["normalization"] == "l2-float32-v1"
    summary = doc["summary"]
    assert result.config["development_threshold"] == summary["threshold"]
    assert "development_threshold" not in {m.name for m in result.metrics}
    assert summary["held_out_target_met"] is False
    assert summary["development"]["at_threshold"]["unknown_false_accept_rate"] == 0
    assert summary["test"]["at_threshold"]["unknown_false_accept_rate"] == 1
    assert summary["test_by_condition"]["noise"]["unknown_accepts"] == 1
    assert summary["test_by_condition"]["noise"]["known_probes"] == 0
    assert summary["test_by_condition"]["clean"]["correct_accepts"] == 2
    monkeypatch.setattr(SpeakerEmbedder, "__init__", forbidden)
    assert call("verify-evaluation", out) == 0


def test_calibration_is_independent_of_held_out_scores_and_never_activates(tmp_path, model):
    path = manifest(tmp_path, source="consented")
    experiment = runner(path)
    with pytest.raises(VoiceEvaluationError):
        experiment.report()
    first = experiment.run()
    before = experiment.report()["summary"]
    model[9] = [0, 0, 1]
    second = experiment.run()
    after = experiment.report()["summary"]
    assert first.receipt.evidence == "unverified"
    assert first.receipt.run_id != second.receipt.run_id
    assert first.receipt.dataset_digest == second.receipt.dataset_digest
    assert first.receipt.manifest_digest == second.receipt.manifest_digest
    assert before["threshold"] == after["threshold"]
    assert before["development"] == after["development"]
    assert before["held_out_target_met"] is False and after["held_out_target_met"] is True
    with pytest.raises(VoiceEvaluationError):
        experiment.run(limit=2)
    with pytest.raises(VoiceEvaluationError):
        experiment.report()


def test_no_operating_point_produces_partial_receipt_not_a_zero_rate(tmp_path, model):
    model[6] = [1, 0, 0]
    path = manifest(tmp_path)
    out = tmp_path / "report.json"
    assert evaluate(path, out) == 1
    doc = json.loads(out.read_bytes())
    verify_evaluation(doc)
    assert doc["summary"]["threshold"] is None
    assert doc["summary"]["held_out_target_met"] is None
    assert doc["summary"]["test"]["at_threshold"] is None
    assert doc["benchmark_result"]["receipt"]["measurement"] == "partial"
    metric = {m["name"]: m for m in doc["benchmark_result"]["metrics"]}["verification_far"]
    assert metric["value"] is None and metric["reason"] == "no_feasible_development_threshold"


@pytest.mark.parametrize(
    ("index", "changes"),
    [
        (0, {"condition": "overlap"}),
        (0, {"reviewed_single_speaker": False}),
        (0, {"reviewed_single_speaker": 1}),
        (1, {"condition": "private-reader"}),
        (1, {"speaker": ""}),
        (1, {"speaker": " two"}),
        (1, {"session": "zero\0one"}),
        (1, {"speaker": "bob\nbob"}),
        (1, {"speaker": 5}),
        (1, {"path": "file\0.wav"}),
        (1, {"path": "/private-example.wav"}),
        (1, {"unexpected": True}),
        (2, {"split": "holdout"}),
        (4, {"path": "private-clip-2.wav"}),
        (4, {"known": "true"}),
        (4, {"speaker": ALPHA}),
        (5, {"known": True}),
        (7, {"session": "private-session-development"}),
        (8, {"speaker": "visitor-development"}),
        (8, {"path": "../outside.wav"}),
        (8, {"path": "missing.wav"}),
    ],
)
def test_bad_declarations_rejected_before_inference(tmp_path, index, changes):
    path = manifest(tmp_path)
    alter(path, index, **changes)
    with pytest.raises(VoiceEvaluationError) as error:
        load_corpus(path)
    assert "private-" not in str(error.value)


def test_repeat_audio_is_rejected_across_aliases_and_same_content(tmp_path, model):
    path = manifest(tmp_path)
    (tmp_path / "private-clip-8.wav").write_bytes(bytes([2]))
    with pytest.raises(VoiceEvaluationError, match="Repeated"):
        runner(path).run()


@pytest.mark.parametrize("cause", ["silent", "short", "clipped"])
def test_enrollment_goes_through_registry_quality_check(tmp_path, model, monkeypatch, cause):
    audio = {"silent": np.zeros(48000), "short": np.full(16000, 0.1), "clipped": np.ones(48000)}[
        cause
    ]
    monkeypatch.setattr(SpeakerEmbedder, "_load_audio_segment", lambda *args: (audio, 16000))
    with pytest.raises(SampleError):
        runner(manifest(tmp_path)).run()


def test_cli_does_not_leak_provider_messages_or_replace_existing_data(tmp_path, model, capsys):
    path = manifest(tmp_path)
    before = path.read_bytes()
    assert evaluate(path, path) == 1
    assert path.read_bytes() == before
    out = tmp_path / "result.json"
    model[5] = RuntimeError("private-input-path")
    assert evaluate(path, out) == 1
    assert not out.exists()
    captured = capsys.readouterr()
    assert "private-input-path" not in captured.out + captured.err


def test_score_and_summary_tampering_fails_even_after_digest_refresh(tmp_path, model):
    path = manifest(tmp_path)
    experiment = runner(path)
    experiment.run()
    for field in ("threshold", "score", "metric", "evidence", "revision", "trial_count"):
        doc = experiment.report()
        if field == "threshold":
            doc["summary"]["threshold"] = 0.0
        elif field == "score":
            doc["scores"]["development"]["unknown_best"][0][0] = 0
        elif field == "metric":
            doc["benchmark_result"]["metrics"][0]["value"] = 0.999
        elif field == "evidence":
            doc["benchmark_result"]["receipt"]["evidence"] = "dataset"
        elif field == "revision":
            doc["benchmark_result"]["receipt"]["model_revision"] = "different"
        else:
            doc["benchmark_result"]["samples_evaluated"] = 99
        doc.pop("report_sha256")
        doc["report_sha256"] = content_digest(doc)
        with pytest.raises(VoiceEvaluationError):
            verify_evaluation(doc)


def test_mismatched_embedding_space_fails_closed(tmp_path, model, monkeypatch):
    other = EmbeddingSpace("resemblyzer", "model", "other", 3, "mono-16k")
    monkeypatch.setattr(SpeakerEmbedder, "embedding_space", property(lambda _: other))
    with pytest.raises(VoiceEvaluationError, match="embedding spaces"):
        runner(manifest(tmp_path)).run()


def test_direct_evaluation_prints_device_before_inference(tmp_path, model, capsys):
    model[1] = RuntimeError("encoder unavailable")
    with pytest.raises(RuntimeError):
        runner(manifest(tmp_path)).run()
    captured = capsys.readouterr()
    assert "Speaker evaluation using resemblyzer on cpu" in captured.err
    assert not captured.out


@pytest.mark.parametrize("kind", ["report", "manifest"])
def test_missing_input_identified_without_disclosing_the_path(tmp_path, capsys, kind):
    path = tmp_path / "private-name.json"
    if kind == "report":
        assert call("verify-evaluation", path) == 1
    else:
        assert evaluate(path, tmp_path / "out.json") == 1
    captured = capsys.readouterr()
    assert f"evaluation {kind} path" in captured.err
    assert "private-name" not in captured.err
    assert not captured.out


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("enrollment_clips", 1),
        ("gallery_size", 3),
        ("split_counts", {"enrollment": 3, "development": 3, "test": 5}),
        ("split_counts", {"enrollment": 3, "development": True, "test": 3}),
        ("split_counts", {"enrollment": 3, "development": 3}),
        ("aggregation", "last"),
        ("development_threshold", 0.01),
        ("protocol", "different"),
        ("source", "consented"),
        ("limit", 1),
        ("dataset", "local_audio"),
        ("split", "development"),
        ("track", "different"),
    ],
)
def test_replay_checks_protocol_after_rehashing(tmp_path, model, field, value):
    experiment = runner(manifest(tmp_path))
    experiment.run()
    doc = experiment.report()
    result = doc["benchmark_result"]
    result["config"][field] = value
    result["receipt"]["config_hash"] = compute_config_hash(result["config"])
    doc.pop("report_sha256")
    doc["report_sha256"] = content_digest(doc)
    with pytest.raises(VoiceEvaluationError):
        verify_evaluation(doc)


def test_repeated_fields_rejected_in_both_artifacts(tmp_path, model):
    path = manifest(tmp_path)
    new = tmp_path / "report.json"
    assert evaluate(path, new, 0.05) == 1
    new.write_text('{"format":"unexpected",' + new.read_text()[1:])
    assert call("verify-evaluation", new) == 1
    path.write_text('{"source":"consented",' + path.read_text()[1:])
    with pytest.raises(VoiceEvaluationError, match="Invalid"):
        load_corpus(path)


def test_multi_sample_scores_match_persisted_profile_decisions(tmp_path, model):
    from transcription.benchmark.voice_scores import VoiceScores

    path = manifest(tmp_path)
    # Unequal magnitudes and different directions make naive vector averaging visible.
    model[3] = [0, 0, 20]
    experiment = runner(path)
    experiment.run()
    report = experiment.report()

    def vector(index):
        return SpeakerVector(np.asarray(model[index]), SPACE)

    with SpeakerRegistry(tmp_path / "independent.db") as registry:
        alpha = registry.register_speaker(ALPHA, vector(1))
        registry.register_speaker(BETA, vector(2))
        assert registry.update_speaker(alpha, vector(3))
        for start, split in [(4, "development"), (7, "test")]:
            expected = VoiceScores(2)
            for offset, target in enumerate([ALPHA, BETA, None]):
                ranked = registry.rank_speakers(vector(start + offset), limit=2)
                scores = {match.speaker.name: match.similarity for match in ranked}
                expected.add([scores[ALPHA], scores[BETA]], offset if target else None)
            if split == "development":
                assert expected.to_dict() == report["scores"]["development"]
            assert expected.describe(report["summary"]["threshold"]) == report["summary"][split]
