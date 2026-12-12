"""Speaker utility must retain the comparison that actually ran, including failures."""

from __future__ import annotations

import json
import shutil
from dataclasses import replace
from types import SimpleNamespace

import pytest

from benchmarks import eval_speaker_utility as utility
from transcription.benchmark.baselines import _higher_is_better
from transcription.benchmark.results import BenchmarkResult
from transcription.llm_provider import LLMResponse, OpenAIProvider


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(
        OpenAIProvider, "complete_sync", lambda *a, **kw: pytest.fail("Unexpected provider call")
    )


@pytest.fixture
def provider(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    calls = []
    replies = []

    def ask(self, system, user):
        calls.append((self.config.model, system, json.loads(user)))
        answer = replies.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return LLMResponse(
            text=answer, raw_response=SimpleNamespace(model=self.config.model + "-resolved")
        )

    monkeypatch.setattr(OpenAIProvider, "complete_sync", ask)
    return calls, replies


def evaluate(tmp_path, *flags):
    path = tmp_path / "reports/result.json"
    markdown = path.with_suffix(".md")
    rc = utility.main([*flags, "--output-json", str(path), "--output-md", str(markdown)])
    data = json.loads(path.read_text())
    result = BenchmarkResult.from_dict(data["benchmark_result"])
    block = markdown.read_text().split("```json\n", 1)[1].split("\n```", 1)[0]
    assert json.loads(block) == data["benchmark_result"]
    assert "test-key" not in json.dumps(data)
    return rc, data, result


def test_offline_selection_is_explicit_even_with_a_configured_provider(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    rc, data, result = evaluate(tmp_path)
    assert rc == 0
    assert data["wins"] == {"enriched": 5}
    assert data["total"] == len(data["results"]) == data["selected"] == 5
    assert result.samples_evaluated == 5
    assert result.receipt.measurement == "measured"
    assert result.receipt.evidence == "synthetic_smoke"
    assert result.receipt.backend == "lexical-overlap"
    assert result.receipt.provider is None and result.receipt.model is None
    assert result.receipt.manifest_digest and result.receipt.dataset_digest
    assert result.config["components"]["summary"]["backend"] == "extractive-prefix"
    assert result.metrics[0].name == "enriched_win_rate"
    assert result.metrics[0].value == 1 and result.metrics[0].unit == "fraction"
    assert _higher_is_better("enriched_win_rate")
    assert str(utility.DEFAULT_SAMPLES.parent) not in json.dumps(data)
    _, _, again = evaluate(tmp_path)
    assert again.receipt.run_id != result.receipt.run_id
    assert again.receipt.stable_projection() == result.receipt.stable_projection()


def test_zero_is_not_one_and_has_no_synthetic_score(tmp_path):
    rc, data, result = evaluate(tmp_path, "--limit", "0")
    assert rc and data["total"] == data["selected"] == result.samples_evaluated == 0
    assert data["results"] == [] and data["wins"] == {}
    assert result.receipt.measurement == "unavailable"
    assert result.receipt.dataset_digest is None
    assert result.metrics[0].value is None and result.metrics[0].total_count == 0


@pytest.mark.parametrize("flag", ["--llm-model", "--judge-model"])
def test_requested_provider_never_becomes_an_offline_win(tmp_path, flag):
    rc, data, result = evaluate(tmp_path, flag, "requested", "--limit", "2")
    assert rc and data["wins"] == {} and data["total"] == 0
    assert result.receipt.measurement == "invalidated"
    assert result.samples_failed == 2
    assert not result.receipt.provider
    assert result.metrics[0].value is None
    assert "OPENAI_API_KEY" in str(result.errors)


def test_separate_generation_and_judge_models_without_repeating_context(provider, tmp_path):
    calls, replies = provider
    replies.extend(["base one", "extra one", "B", "base two", "extra two", "A"])
    rc, data, result = evaluate(
        tmp_path, "--llm-model", "writer", "--judge-model", "judge", "--limit", "2"
    )
    assert rc == 0 and data["wins"] == {"enriched": 2}
    assert [call[0] for call in calls] == ["writer", "writer", "judge"] * 2
    assert calls[0][1] == calls[1][1]
    assert set(calls[0][2]) == {"conversation"}
    assert set(calls[1][2]) == {"conversation", "speaker_summary"}
    assert calls[1][2]["conversation"].count("double charged") == 1
    assert "Agent" in calls[1][2]["speaker_summary"]
    assert calls[2][2]["A"] == "base one" and calls[2][2]["B"] == "extra one"
    assert calls[5][2]["A"] == "extra two" and calls[5][2]["B"] == "base two"
    assert result.receipt.provider == "openai" and result.receipt.model is None
    assert result.config["components"]["summary"]["model"] == "writer-resolved"
    assert result.config["components"]["judge"]["model"] == "judge-resolved"
    assert result.config["settings"]["summary_model"] == "writer"
    assert result.config["settings"]["judge_model"] == "judge"
    assert result.config["settings"]["prompt_digest"]


def test_summary_model_is_the_default_judge(provider, tmp_path):
    calls, replies = provider
    replies.extend(["base", "extra", " tie "])
    rc, data, result = evaluate(tmp_path, "--llm-model", "writer", "--limit", "1")
    assert rc == 0 and len(calls) == 3 and data["wins"] == {"tie": 1}
    assert result.receipt.model == "writer-resolved"
    assert result.metrics[0].value == 0


def test_judge_only_uses_local_extracts_and_retains_wins_on_partial_failure(provider, tmp_path):
    calls, replies = provider
    replies.extend(["A", "choice b", RuntimeError("private request details")])
    rc, data, result = evaluate(tmp_path, "--judge-model", "judge", "--limit", "3")
    assert rc and len(calls) == 3
    assert "private request details" not in json.dumps(data)
    assert data["wins"] == {"baseline": 1}
    assert result.samples_failed == 2 and result.samples_evaluated == data["total"] == 1
    assert result.metrics[0].measured_count == 1 and result.metrics[0].total_count == 3
    assert result.metrics[0].value == 0
    assert result.receipt.measurement == "invalidated"
    assert result.config["components"]["summary"]["backend"] == "extractive-prefix"


@pytest.mark.parametrize("answer", ["  ", RuntimeError("private request details")])
def test_generation_failure_skips_judging_without_fallback(tmp_path, provider, answer):
    calls, replies = provider
    replies.append(answer)
    rc, data, result = evaluate(tmp_path, "--llm-model", "writer", "--limit", "1")
    assert rc and len(calls) == 1 and data["total"] == 0
    assert result.metrics[0].value is None
    assert "private request details" not in json.dumps(data)


def test_custom_manifest_resolves_relative_inputs_before_changing_directory(tmp_path, monkeypatch):
    path = tmp_path / "custom/rows.jsonl"
    path.parent.mkdir()
    sample = utility.load_samples(utility.DEFAULT_SAMPLES)[0]
    copied = path.parent / "sample.json"
    shutil.copy(sample.transcript_path, copied)
    row = {"transcript_path": "sample.json", "reference_summary": sample.reference_summary}
    path.write_text(json.dumps(row) + "\n" + "broken tail\n")
    monkeypatch.chdir(tmp_path)
    rc, _, first = evaluate(tmp_path, "--samples", str(path), "--limit", "1")
    assert rc == 0 and first.receipt.evidence == "unverified"
    copied.write_text(copied.read_text() + "\n")
    _, _, second = evaluate(tmp_path, "--samples", str(path), "--limit", "1")
    assert first.receipt.dataset_digest != second.receipt.dataset_digest
    assert first.receipt.manifest_digest == second.receipt.manifest_digest
    assert utility.main(["--samples", str(path)]) == 1


def test_programmatic_selection_tracks_transcript_labels_reference_and_order(tmp_path):
    samples = utility.load_samples(utility.DEFAULT_SAMPLES)[:2]

    def digest(rows):
        data = utility.run_eval(rows)
        result = BenchmarkResult.from_dict(data["benchmark_result"])
        assert result.receipt.evidence == "unverified" and result.receipt.manifest_digest is None
        return result.receipt.dataset_digest

    original = digest(samples)
    assert original != digest(reversed(samples))
    assert original != digest([replace(samples[0], reference_summary="other"), samples[1]])
    assert original != digest([replace(samples[0], speaker_labels={}), samples[1]])
    copied = tmp_path / "renamed.json"
    shutil.copy(samples[0].transcript_path, copied)
    assert original == digest([replace(samples[0], transcript_path=str(copied)), samples[1]])


def test_limits_do_not_pull_an_extra_row():
    def rows():
        yield utility.load_samples(utility.DEFAULT_SAMPLES)[0]
        pytest.fail("Consumed past limit")

    assert utility.run_eval(rows(), limit=1)["total"] == 1
    with pytest.raises(ValueError, match="limit"):
        utility.run_eval([], limit=-1)


@pytest.mark.parametrize("problem", ["empty", "missing", "malformed", "reference", "labels"])
def test_unusable_selection_is_rejected_before_paid_request(provider, tmp_path, problem):
    calls, _ = provider
    sample = utility.load_samples(utility.DEFAULT_SAMPLES)[0]
    path = tmp_path / "sample.json"
    if problem == "reference":
        sample = replace(sample, reference_summary=" ")
    elif problem == "labels":
        sample = replace(sample, speaker_labels={"spk": 1})
    else:
        if problem == "empty":
            path.write_text('{"schema_version": 2, "file": "empty.wav","segments":[]}')
        elif problem == "malformed":
            path.write_text("not JSON")
        sample = replace(sample, transcript_path=str(path))
    data = utility.run_eval([sample], llm_model="writer")
    assert not calls and not data["total"]
    result = BenchmarkResult.from_dict(data["benchmark_result"])
    assert result.samples_failed == 1 and result.metrics[0].value is None


def test_preserve_helper_signatures_and_lexical_tie_policy():
    assert utility.summarize_baseline("  one\n two ") == "one two"
    assert utility.summarize_enriched("turn", "speaker") == "turn"
    assert utility.judge_pair("a b c", "a", "a c") == "enriched"
    assert utility.judge_pair("a b c", "a", "b") == "tie"
    with pytest.raises(ValueError):
        utility.judge_pair("", "a", "b")


@pytest.mark.parametrize("target", ["rows.jsonl", "sample.json"])
def test_output_cannot_overwrite_an_input(tmp_path, target):
    selection = tmp_path / "rows.jsonl"
    source = tmp_path / "sample.json"
    selection.write_text('{"transcript_path":"sample.json","reference_summary":"a"}')
    shutil.copy(utility.load_samples(utility.DEFAULT_SAMPLES)[0].transcript_path, source)
    original = (tmp_path / target).read_bytes()
    assert utility.main(["--samples", str(selection), "--output-json", str(tmp_path / target)]) == 1
    assert (tmp_path / target).read_bytes() == original


@pytest.mark.parametrize("reverse", [False, True])
def test_tie_margin_is_inclusive_for_both_presentations(reverse):
    words = [f"word{i}" for i in range(50)]
    reference = " ".join(words)
    for matches, winner in ((4, "tie"), (5, "baseline" if reverse else "enriched")):
        summaries = [" ".join(words[:3]), " ".join(words[:matches])]
        if reverse:
            summaries.reverse()
        assert utility.judge_pair(reference, *summaries) == winner


@pytest.mark.parametrize("stored", ["absent", "partial", "stale"])
def test_unlabeled_or_stale_turns_cannot_drop_a_correction(tmp_path, provider, stored):
    calls, replies = provider
    replies.extend(["base", "extra", "tie"])
    path = tmp_path / "correction.json"
    first = "We can move delivery to Tuesday."
    last = "Actually, cancel the delivery."
    transcript = {
        "schema_version": 2,
        "file": "example.wav",
        "segments": [
            {"id": 0, "start": 0, "end": 1, "speaker": {"id": "a"}, "text": first},
            {"id": 1, "start": 1, "end": 2, "text": last},
        ],
    }
    if stored != "absent":
        transcript["turns"] = [
            {
                "id": "turn_0",
                "speaker_id": "a",
                "segment_ids": [0] if stored == "partial" else [0, 1],
                "start": 0,
                "end": 2,
                "text": first,
            }
        ]
    path.write_text(json.dumps(transcript))
    report = utility.run_eval([utility.Sample(str(path), last)], llm_model="writer")
    assert report["total"] == 1
    for _, _, prompt in calls[:2]:
        text = prompt["conversation"]
        assert text.count(first) == text.count(last) == 1
        assert text.index(first) < text.index(last)


def test_complete_typed_turns_use_the_enriched_rendering(provider):
    from transcription.benchmark.speaker_utility import SpeakerComparison
    from transcription.models import Segment, Transcript, Turn

    calls, replies = provider
    replies.extend(["base", "extra", "tie"])
    text = "Can we ship today?"
    transcript = Transcript(
        file_name="question.wav",
        language="en",
        segments=[Segment(id=0, start=0, end=1, text=text, speaker={"id": "a"})],
        turns=[Turn(id="turn_0", speaker_id="a", segment_ids=[0], start=0, end=1, text=text)],
    )
    SpeakerComparison("writer", None).compare(
        utility.Sample("unused", "A asks about shipping."), transcript, 0
    )
    assert "question_count=1" in calls[1][2]["conversation"]
