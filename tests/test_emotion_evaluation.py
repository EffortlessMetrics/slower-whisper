"""Coverage, reference identity and scoring for both public emotion evaluation paths."""

from __future__ import annotations

import json
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest

from transcription.benchmark.results import BenchmarkResult
from transcription.benchmarks import iter_iemocap_clips


@pytest.fixture()
def corpus(tmp_path, monkeypatch):
    root = tmp_path / "iemocap/Session1"
    monkeypatch.setenv("SLOWER_WHISPER_BENCHMARKS", str(tmp_path))
    dialogue = "Ses01F_script01_1"
    labels = root / f"dialog/EmoEvaluation/{dialogue}.txt"
    labels.parent.mkdir(parents=True)
    audio = root / f"sentences/wav/{dialogue}"
    audio.mkdir(parents=True)
    samples = []
    for index, label in enumerate(("neu", "hap", "ang")):
        clip = f"{dialogue}_F00{index}"
        with wave.open(str(audio / f"{clip}.wav"), "wb") as stream:
            stream.setparams((1, 2, 16000, 0, "NONE", "NONE"))
            stream.writeframes(bytes(32000))
        samples.append(f"[0 - 1]\t{clip}\t{label}\t[{index + 1}, 2.5, 4]\n")
    # This value must never be attributed to the shorter, valid ID.
    labels.write_text(f"[0 - 1]\t{dialogue}_F0000\tsad\t[5, 5, 5]\n" + "".join(samples))
    return labels


@pytest.fixture()
def recognizer(monkeypatch):
    from transcription import emotion
    from transcription._emotion_source import Checkpoint, EmotionSources

    calls = []

    def sources(device, dimensional, categorical, *_):
        calls.append(("identify", device, dimensional, categorical))
        dim = Checkpoint("/private/affect", None, "1" * 64) if dimensional else None
        cat = Checkpoint("/private/emotions", None, "2" * 64) if categorical else None
        return EmotionSources("cpu", dim, cat)

    def categorical(audio, sr):
        assert sr == 16000 and audio.ndim == 1
        calls.append("categorical")
        return {
            "categorical": {
                "primary": "calm",
                "confidence": 0.75,
                "all_scores": {"calm": 0.75, "sad": 0.25},
            }
        }

    def dimensional(audio, sr):
        assert sr == 16000 and audio.ndim == 1
        calls.append("dimensional")
        return {
            name: {"score": 0.5, "level": "medium"} for name in ("valence", "arousal", "dominance")
        }

    model = SimpleNamespace(
        extract_emotion_categorical=categorical, extract_emotion_dimensional=dimensional
    )
    monkeypatch.setattr(emotion, "EMOTION_AVAILABLE", True)
    monkeypatch.setattr(emotion, "identify_emotion_sources", sources)
    monkeypatch.setattr(emotion, "get_emotion_recognizer", lambda **kw: model)
    return calls, model


def test_dialogue_ratings_exact_clip_and_valid_scale(corpus, monkeypatch):
    opened = []
    original = Path.open

    def observed(path, *args, **kwargs):
        if path == corpus:
            opened.append(path)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", observed)
    samples = list(iter_iemocap_clips())
    assert opened == [corpus]
    assert [s.reference_emotions for s in samples] == [["neutral"], ["happy"], ["angry"]]
    assert samples[0].metadata["ratings"] == {"valence": 0, "arousal": 0.375, "dominance": 0.75}


@pytest.mark.parametrize("bad", ["0", "6", "5.1", "nan", "inf", "-inf", "nonsense", "2,4"])
def test_invalid_dimensional_references_are_not_scored(bad):
    from benchmarks.eval_emotion import parse_iemocap_dimensional

    assert parse_iemocap_dimensional(f"[0 - 1]\tclip\tneu\t[{bad}, 3, 4]") is None


def test_one_pass_both_modes_preserves_coverage_and_undefined_correlation(
    corpus, recognizer, tmp_path, monkeypatch
):
    import soundfile as sf

    from benchmarks import eval_emotion

    reads = []
    read = sf.read

    def count_reads(path, *args, **kwargs):
        reads.append(path)
        return read(path, *args, **kwargs)

    monkeypatch.setattr(sf, "read", count_reads)
    output = tmp_path / "out/scores.json"
    assert (
        eval_emotion.main(
            ["--mode", "both", "--session", "Session1", "--output", str(output), "--device", "cpu"]
        )
        == 0
    )
    raw = output.read_text()
    assert "NaN" not in raw and "/private/" not in raw
    data = json.loads(raw)
    result = BenchmarkResult.from_dict(data["benchmark_result"])
    assert len(reads) == 3
    assert recognizer[0].count(("identify", "cpu", True, True)) == 1
    assert result.samples_evaluated == 3 and not result.samples_failed
    assert result.split == "Session1"
    assert result.receipt.backend == "transformers" and result.receipt.model is None
    assert result.receipt.measurement == "partial"
    assert result.config["components"]["categorical"]["model_revision"] == "2" * 64
    assert result.config["components"]["dimensional"]["model_revision"] == "1" * 64
    assert data["metadata"]["timestamp"] == result.timestamp
    assert data["categorical"]["accuracy"] == pytest.approx(1 / 3)
    assert data["categorical"]["f1_weighted"] == pytest.approx(1 / 6)
    assert data["dimensional"]["valence"]["correlation"] is None
    assert data["dimensional"]["valence"]["mae"] == pytest.approx(0.25)
    metrics = {m.name: m for m in result.metrics}
    assert metrics["accuracy"].measured_count == 3
    assert metrics["valence_correlation"].reason == "insufficient_variation"
    assert metrics["valence_correlation"].measured_count == 0


def test_standard_runner_reuses_model_identity_for_one_run_and_agrees(corpus, recognizer):
    from benchmarks.eval_emotion import evaluate_categorical
    from transcription.benchmark_cli import EmotionBenchmarkRunner

    runner = EmotionBenchmarkRunner("emotion", "iemocap")
    metrics = runner.run().metrics
    assert len([c for c in recognizer[0] if not isinstance(c, str)]) == 1
    focus = evaluate_categorical()
    assert [m.value for m in metrics] == pytest.approx(
        [focus["accuracy"] * 100, focus["f1_weighted"] * 100]
    )
    runner.run(limit=1)
    assert len([c for c in recognizer[0] if not isinstance(c, str)]) == 3


def test_only_selected_ratings_affect_dimensional_receipt(corpus, recognizer):
    from benchmarks.eval_emotion import evaluate

    def digest(mode):
        report = evaluate(mode=mode, limit=1)
        return BenchmarkResult.from_dict(report["benchmark_result"]).receipt.dataset_digest

    before = {mode: digest(mode) for mode in ("categorical", "dimensional")}
    corpus.write_text(corpus.read_text().replace("[1, 2.5, 4]", "[3, 2.5, 4]"))
    assert before["categorical"] == digest("categorical")
    after = digest("dimensional")
    assert before["dimensional"] != after
    corpus.write_text(corpus.read_text().replace("[2, 2.5, 4]", "[5, 2.5, 4]"))
    assert after == digest("dimensional")


def test_failures_are_counted_and_masked(corpus, recognizer, tmp_path):
    from benchmarks.eval_emotion import main

    def failure(*args, **kwargs):
        raise RuntimeError("private input")

    recognizer[1].extract_emotion_categorical = failure
    output = tmp_path / "result.json"
    assert main(["--output", str(output)]) == 1
    raw = output.read_text()
    assert "private input" not in raw
    result = BenchmarkResult.from_dict(json.loads(raw)["benchmark_result"])
    assert result.receipt.measurement == "invalidated"
    assert result.samples_failed == 3 and not result.samples_evaluated
    assert all(m.value is None and m.reason for m in result.metrics)
    assert result.receipt.model is None


def test_unavailable_selection_has_no_success_or_model_load(corpus, recognizer, tmp_path):
    from benchmarks.eval_emotion import main

    output = tmp_path / "empty.json"
    assert main(["--session", "Session2", "--output", str(output)]) == 1
    result = BenchmarkResult.from_dict(json.loads(output.read_text())["benchmark_result"])
    assert result.receipt.measurement == "unavailable"
    assert not recognizer[0]
    with pytest.raises(SystemExit):
        main(["--limit", "0"])


def test_bad_dimensional_ratings_do_not_erase_categorical_references(corpus, recognizer):
    from benchmarks.eval_emotion import evaluate

    corpus.write_text(corpus.read_text().replace("[1, 2.5, 4]", "[nan, 3, 3]"))
    assert evaluate(mode="categorical")["categorical"]["n_samples"] == 3
    result = evaluate(mode="dimensional")["benchmark_result"]
    assert result["samples_failed"] == 1 and result["samples_evaluated"] == 2
    assert all(item["total_count"] == 3 for item in result["metrics"])


@pytest.mark.parametrize(
    ("name", "before", "after"),
    [
        ("valence_correlation", -0.5, -0.25),
        ("f1_macro", 0.4, 0.7),
        ("arousal_mae", 0.2, 0.1),
        ("dominance_rmse", 0.6, 0.5),
    ],
)
def test_improvements_do_not_trip_quality_gate(name, before, after):
    from transcription.benchmark.baselines import compare_with_baseline, create_baseline_from_result
    from transcription.benchmark.results import BenchmarkMetric

    def selection(value):
        return BenchmarkResult(
            "emotion",
            "iemocap",
            "test",
            3,
            0,
            [
                BenchmarkMetric(
                    name,
                    value,
                    "coefficient" if "correlation" in name else "fraction",
                    measured_count=3,
                    total_count=3,
                )
            ],
            dataset_digest="d" * 64,
        )

    baseline = create_baseline_from_result(selection(before))
    assert compare_with_baseline(selection(after), baseline, mode="gate").overall_passed


def test_mapping_is_explicit_and_scores_can_reach_zero(corpus, recognizer):
    from benchmarks.eval_emotion import evaluate
    from transcription.benchmark.results import BenchmarkResult

    corpus.write_text(corpus.read_text().replace("\tneu\t", "\texc\t"))

    def happy(*args, **kwargs):
        return {"categorical": {"primary": "happy", "confidence": 1, "all_scores": {"happy": 1}}}

    recognizer[1].extract_emotion_categorical = happy
    raw, grouped = [
        BenchmarkResult.from_dict(evaluate(limit=1, group_related=group)["benchmark_result"])
        for group in (False, True)
    ]
    assert raw.metrics[0].value == 0 and not raw.metrics[0].reason
    assert grouped.metrics[0].value == 1
    assert raw.receipt.config_hash != grouped.receipt.config_hash
    assert raw.receipt.dataset_digest == grouped.receipt.dataset_digest


@pytest.mark.parametrize("score", [float("nan"), float("inf"), -1, 1.01])
def test_invalid_model_scores_are_counted(corpus, recognizer, score):
    from benchmarks.eval_emotion import evaluate

    def bad(*args, **kwargs):
        return {
            "categorical": {"primary": "neutral", "confidence": score, "all_scores": {"neutral": 1}}
        }

    recognizer[1].extract_emotion_categorical = bad
    result = evaluate(limit=1)["benchmark_result"]
    assert result["samples_failed"] == 1
    assert result["receipt"]["measurement"] == "invalidated"


def test_undefined_and_perfect_correlations():
    from transcription.benchmark.emotion import regression

    def row(truth, predicted):
        return {
            "reference": dict.fromkeys(("valence", "arousal", "dominance"), truth),
            "predicted": dict.fromkeys(("valence", "arousal", "dominance"), predicted),
        }

    assert regression([row(0.5, 0.2)])["arousal"]["correlation"] is None
    assert regression([row(0.5, 0.2), row(0.5, 0.1)])["arousal"]["correlation"] is None
    scores = regression([row(0, 0), row(0.5, 0.5), row(1, 1)])
    assert scores["arousal"] == {"correlation": 1.0, "mae": 0.0, "rmse": 0.0}


def test_failed_model_setup_is_attempted_once_per_run(corpus, monkeypatch):
    from benchmarks.eval_emotion import evaluate
    from transcription import emotion

    calls = []

    def unavailable(*args, **kwargs):
        calls.append(True)
        raise OSError("unavailable")

    monkeypatch.setattr(emotion, "identify_emotion_sources", unavailable)
    for _ in range(2):
        result = evaluate()["benchmark_result"]
        assert result["samples_failed"] == 3 and not result["samples_evaluated"]
        assert result["receipt"]["measurement"] == "invalidated"
    assert len(calls) == 2


def test_stereo_resampling_and_nonfinite_audio(tmp_path):
    import numpy as np
    import soundfile as sf

    from transcription.benchmark.emotion import _load

    path = tmp_path / "clip.wav"
    stereo = np.column_stack([np.full(8000, 0.1), np.full(8000, 0.3)])
    sf.write(path, stereo, 8000)
    samples = _load(path)
    assert samples.shape == (16000,)
    assert float(samples.mean()) == pytest.approx(0.2, abs=1e-4)
    stereo[1, 0] = np.nan
    sf.write(path, stereo, 16000, subtype="FLOAT")
    with pytest.raises(ValueError, match="Invalid audio"):
        _load(path)
