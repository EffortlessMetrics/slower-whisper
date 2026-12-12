"""Summary evaluation never contacts a real model in these tests."""

from __future__ import annotations

import json
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks import eval_summaries
from transcription.benchmark.results import BenchmarkResult
from transcription.benchmark_cli import SemanticBenchmarkRunner
from transcription.benchmarks import EvalSample
from transcription.llm_provider import AnthropicProvider, LLMResponse
from transcription.models import Segment, Transcript
from transcription.receipt import build_receipt


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("SLOWER_WHISPER_BENCHMARK_SUMMARY_MODEL", raising=False)
    monkeypatch.setattr(
        AnthropicProvider, "complete_sync", lambda *a, **kw: pytest.fail("Unexpected provider call")
    )


@pytest.fixture
def selection(tmp_path, monkeypatch):
    root = tmp_path / "ami"
    monkeypatch.setenv("SLOWER_WHISPER_BENCHMARKS", str(tmp_path))
    for subdirectory in ("splits", "audio", "annotations"):
        (root / subdirectory).mkdir(parents=True)
    (root / "splits/test.txt").write_text("A\nB\n")
    for name in ("A", "B"):
        (root / f"annotations/{name}.json").write_text(
            json.dumps(
                {
                    "transcript": "reference text",
                    "summary": f"reference {name}",
                    "metadata": {"roles": {"spk": "Owner"}},
                }
            )
        )
        with wave.open(str(root / f"audio/{name}.wav"), "wb") as stream:
            stream.setparams((1, 2, 16000, 0, "NONE", ""))
            stream.writeframes(bytes(32000))
    return root


@pytest.fixture
def providers(monkeypatch):
    from transcription import api
    from transcription.benchmark.asr_session import ASREvaluationSession

    monkeypatch.setattr(eval_summaries, "_provider_available", lambda: True)
    monkeypatch.setattr(api, "enrich_transcript", lambda transcript, *_: transcript)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    calls = []
    decoded = []
    responses = []

    def ask(self, system, user):
        calls.append((self.config.model, system, user))
        item = responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return LLMResponse(text=item, raw_response=SimpleNamespace(model="reported-model"))

    monkeypatch.setattr(AnthropicProvider, "complete_sync", ask)

    def recognize(self, audio, config):
        assert config.device == "cpu" and config.enable_diarization
        decoded.append(audio.name)
        return Transcript(
            file_name=audio.name,
            language="en",
            segments=[Segment(id=0, start=0, end=1, text="sentences", speaker={"id": "spk"})],
            meta={
                "diarization": {"status": "ok", "backend": "pyannote.audio"},
                "receipt": build_receipt(
                    model="tiny", device="cpu", compute_type="int8", backend="faster-whisper"
                ).to_dict(),
            },
        )

    monkeypatch.setattr(ASREvaluationSession, "transcribe", recognize)
    return SimpleNamespace(calls=calls, decoded=decoded, responses=responses)


def scores(**override):
    return json.dumps(
        {"faithfulness": 0, "coverage": 8, "clarity": 7, "comments": "checked", **override}
    )


def evaluate(tmp_path, *extra):
    path = tmp_path / "results/report.json"
    code = eval_summaries.main(
        [
            "--output",
            str(path),
            "--model",
            "configured-model",
            "--asr-model",
            "tiny",
            "--device",
            "cpu",
            *extra,
        ]
    )
    doc = json.loads(path.read_text())
    return code, doc, BenchmarkResult.from_dict(doc["benchmark_result"])


@pytest.mark.parametrize(
    "bad",
    [
        "not json",
        "[]",
        "{}",
        scores(coverage=True),
        scores(coverage="5"),
        scores(coverage=-0.1),
        scores(coverage=11),
        scores(coverage=float("nan")),
        scores(coverage=None),
    ],
)
def test_invalid_judgement_never_becomes_zero(bad):
    from transcription.benchmark.summary import parse_scores

    with pytest.raises(ValueError):
        parse_scores(bad)


def test_measured_zero_and_fenced_output():
    from transcription.benchmark.summary import parse_scores

    assert parse_scores("```json\n" + scores() + "\n```")["faithfulness"] == 0


def test_real_transcript_api_and_ordered_selection(selection, providers, tmp_path):
    (selection / "annotations/B.json").unlink()
    providers.responses.extend(["candidate", scores()])
    code, details, result = evaluate(tmp_path, "--n", "1")
    assert code == 0
    assert providers.decoded == ["A.wav"]
    assert all(call[0] == "configured-model" for call in providers.calls)
    assert "sentences" in providers.calls[0][2] and "reference text" not in providers.calls[0][2]
    assert "reference A" in providers.calls[1][2]
    assert details["aggregate_scores"]["avg_faithfulness"] == 0
    assert details["metadata"]["timestamp"] == result.timestamp
    assert result.receipt.measurement == "measured"
    assert result.receipt.mode == "summary"
    assert result.receipt.provider == "anthropic" and result.receipt.model == "reported-model"
    assert result.config["components"]["asr"]["model"] == "tiny"
    assert result.receipt.dataset_digest


def test_cached_source_bound_to_audio_and_transcription_settings(selection, providers, tmp_path):
    for _ in range(5):
        providers.responses.extend(["candidate", scores()])
    cache = tmp_path / "cache"
    args = ["--n", "1", "--use-cache", "--cache-dir", str(cache)]
    _, first, original = evaluate(tmp_path, *args)
    _, repeated, same = evaluate(tmp_path, *args)
    assert providers.decoded == ["A.wav"]
    assert original.receipt.stable_projection() == same.receipt.stable_projection()
    assert first["results"][0]["cache_hit"] is False
    assert repeated["results"][0]["cache_hit"] is True
    path = Path(first["results"][0]["transcript_path"])
    path.write_text(path.read_text().replace("sentences", "other content"))
    _, third, _ = evaluate(tmp_path, *args)
    assert not third["results"][0]["cache_hit"]
    assert "other content" not in str(providers.calls)
    data = selection / "audio/A.wav"
    data.write_bytes(data.read_bytes() + b"changed")
    _, _, changed = evaluate(tmp_path, *args)
    assert changed.receipt.dataset_digest != original.receipt.dataset_digest
    _, _, reconfigured = evaluate(tmp_path, *args, "--asr-model", "base")
    assert original.receipt.config_hash != reconfigured.receipt.config_hash
    assert providers.decoded == ["A.wav"] * 4


@pytest.mark.parametrize(
    "failure", [RuntimeError("private details"), "private details", scores(coverage=False)]
)
def test_one_failed_judge_invalidates_run_without_changing_other_scores(
    selection, providers, tmp_path, failure, capsys
):
    providers.responses.extend(["first", scores(), "second", failure])
    code, details, result = evaluate(tmp_path)
    assert code == 1 and result.samples_failed == 1 and result.samples_evaluated == 1
    assert result.receipt.measurement == "invalidated"
    assert details["aggregate_scores"]["avg_coverage"] == 8
    assert all(m.measured_count == 1 and m.total_count == 2 for m in result.metrics)
    assert "private details" not in str(details) + str(capsys.readouterr())
    assert "test-key" not in str(details)


def test_missing_provider_stops_before_transcription(selection, monkeypatch, tmp_path):
    from transcription.benchmark.asr_session import ASREvaluationSession

    monkeypatch.setattr(ASREvaluationSession, "transcribe", lambda *_: pytest.fail("ASR ran"))
    code, doc, result = evaluate(tmp_path)
    assert code and result.receipt.measurement in {"unavailable", "invalidated"}
    assert all(m.value is None and m.reason for m in result.metrics)
    assert doc["aggregate_scores"]["avg_clarity"] is None


def test_analysis_uses_selected_model_and_an_analysis_failure_retains_scores(
    selection, providers, tmp_path
):
    providers.responses.extend(["candidate", scores(), RuntimeError("private diagnostics")])
    code, details, result = evaluate(tmp_path, "--n", "1", "--analyze-failures")
    assert code == 1 and result.samples_evaluated == 1
    assert (
        all(call[0] == "configured-model" for call in providers.calls) and len(providers.calls) == 3
    )
    assert details["failure_analysis"]["error"]
    assert "private diagnostics" not in str(details)


def test_cli_and_script_agree_on_scores_and_selected_model(providers, monkeypatch):
    monkeypatch.setenv("SLOWER_WHISPER_BENCHMARK_SUMMARY_MODEL", "requested")
    providers.responses.extend(["text", scores()])
    runner = SemanticBenchmarkRunner("semantic", "ami", mode="summary")
    sample = EvalSample("ami", "A", Path("A.wav"), "input", "reference")
    data = runner.evaluate_sample(sample)
    assert data["faithfulness"] == 0 and data["coverage"] == 8
    assert providers.calls and all(call[0] == "requested" for call in providers.calls)
    assert runner.runtime["model"] == "reported-model"


def test_no_partial_or_unbounded_judge_scores_in_cli(providers, monkeypatch):
    providers.responses.extend(["candidate", scores(coverage=12)])
    runner = SemanticBenchmarkRunner("semantic", "ami", mode="summary")
    sample = EvalSample("ami", "A", Path("A.wav"), "input", "reference")
    monkeypatch.setattr(runner, "get_samples", lambda limit: [sample])
    result = runner.run()
    assert result.samples_failed == 1
    assert result.receipt.measurement == "invalidated"
    assert all(m.value is None for m in result.metrics)


def test_cli_no_summary_calls_without_a_requested_summary(providers):
    runner = SemanticBenchmarkRunner("semantic", "ami", mode="tags")
    runner.evaluate_sample(EvalSample("ami", "A", Path("A.wav"), "input", "reference"))
    assert not providers.calls


def test_prosody_reaches_the_prompt_only_when_measured(selection, providers, monkeypatch, tmp_path):
    from transcription import api

    calls = []

    def enrich(transcript, audio_path, config):
        assert config.enable_prosody and not config.enable_emotion and config.device == "cpu"
        calls.append(audio_path)
        ok = len(calls) == 1
        transcript.segments[0].audio_state = {
            "rendering": "[audio: high pitch]" if ok else "[audio: neutral]",
            "extraction_status": {
                "prosody": "success" if ok else "failed",
                "errors": [] if ok else ["failed"],
            },
        }
        return transcript

    monkeypatch.setattr(api, "enrich_transcript", enrich)
    for _ in range(3):
        providers.responses.extend(["candidate", scores()])
    _, detail, yes = evaluate(tmp_path, "--n", "1")
    assert "high pitch" in providers.calls[0][2]
    assert detail["metadata"]["audio_cues_used"]
    _, detail, no = evaluate(tmp_path, "--n", "1", "--no-audio-cues")
    assert "high pitch" not in providers.calls[2][2]
    assert not detail["metadata"]["audio_cues_used"]
    assert yes.receipt.dataset_digest != no.receipt.dataset_digest
    assert yes.receipt.config_hash != no.receipt.config_hash
    _, detail, _ = evaluate(tmp_path, "--n", "1")
    assert "neutral" not in providers.calls[4][2]
    assert not detail["metadata"]["audio_cues_used"] and len(calls) == 2


def test_summary_failure_analysis_runs_only_for_scored_low_cases(providers):
    assert not eval_summaries.analyze_failures([], "test-key")["bad_cases"]
    assert not providers.calls
    providers.responses.append(
        json.dumps({"categories": {"omission": 1}, "recommendations": ["state decisions"]})
    )
    rows = [
        {"meeting_id": "failed", "score": None},
        {"meeting_id": "low", "score": json.loads(scores())},
    ]
    analysis = eval_summaries.analyze_failures(rows, "test-key", model="selected")
    assert analysis["bad_cases"] == ["low"]
    assert analysis["runtime"]["model"] == "reported-model"


def test_incomplete_diarization_stops_before_summary(selection, providers, tmp_path, monkeypatch):
    from transcription.benchmark.asr_session import ASREvaluationSession

    def no_speakers(*args):
        return Transcript(
            file_name="A.wav",
            language="en",
            segments=[Segment(id=0, start=0, end=1, text="content")],
        )

    monkeypatch.setattr(ASREvaluationSession, "transcribe", no_speakers)
    code, _, result = evaluate(tmp_path, "--n", "1")
    assert code == 1 and result.samples_failed == 1
    assert not providers.calls


def test_controlled_summary_setting_does_not_leak_between_runs(providers, monkeypatch):
    runner = SemanticBenchmarkRunner("semantic", "ami", mode="summary")
    sample = EvalSample("ami", "A", Path("A.wav"), "input", "reference")
    monkeypatch.setattr(runner, "get_samples", lambda limit: [sample])
    providers.responses.extend(["candidate", scores()])
    real = runner.run()
    assert real.receipt.model == "reported-model"
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    missing = runner.run()
    assert missing.receipt.model is None
    assert missing.receipt.measurement == "unavailable"
    assert all(m.reason == "missing_api_key" for m in missing.metrics)


def test_different_models_are_not_attributed_to_one_run(monkeypatch):
    from transcription.benchmark.summary import EvaluationModel

    versions = iter(["v1", "v2"])

    def ask(self, *args):
        return LLMResponse(text="content", raw_response=SimpleNamespace(model=next(versions)))

    monkeypatch.setattr(AnthropicProvider, "complete_sync", ask)
    client = EvaluationModel("anthropic", "user-alias")
    client.generate("one")
    client.generate("two")
    assert client.runtime == {"provider": "anthropic"}


def test_duplicate_response_fields_are_ambiguous():
    from transcription.benchmark.summary import parse_scores

    with pytest.raises(ValueError, match="Duplicate"):
        parse_scores('{"faithfulness":8,"coverage":5,"coverage":6,"clarity":8}')


def test_invalid_limit_or_blank_model_stops_before_paid_calls(selection, providers):
    with pytest.raises(ValueError):
        eval_summaries.evaluate(n=0)
    with pytest.raises(ValueError):
        eval_summaries.evaluate(model=" ")
    assert not providers.decoded
    assert not providers.calls


def test_cli_keeps_keyword_backend_and_model_separate(providers, monkeypatch):
    providers.responses.extend(["candidate", scores()])
    runner = SemanticBenchmarkRunner("semantic", "ami", mode="both")
    sample = EvalSample("ami", "support_call", Path("support_call.wav"), "input", "reference")
    monkeypatch.setattr(runner, "get_samples", lambda limit: [sample])
    result = runner.run()
    assert result.receipt.backend == "keyword-annotator"
    assert result.receipt.model == "reported-model"
    assert result.receipt.provider == "anthropic"
    assert result.receipt.mode == "both"
