"""Check the public enrichment API against real WAV intervals and saved schema-v2 files."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest

from transcription import (
    EnrichmentConfig,
    Segment,
    Transcript,
    enrich_directory,
    enrich_transcript,
    load_transcript,
    save_transcript,
)
from transcription.validation import validate_transcript_json

pytest.importorskip("pytest_bdd")
from pytest_bdd import given, parsers, scenarios, then, when  # noqa: E402

scenarios("../features/enrichment.feature")


@dataclass
class Project:
    root: Path
    inputs: dict[str, bytes] = field(default_factory=dict)
    recordings: list[str] = field(default_factory=list)

    def document(self, filename: str) -> Path:
        return self.root / "whisper_json" / Path(filename).with_suffix(".json")

    def audio(self, filename: str) -> Path:
        return self.root / "input_audio" / filename

    def add(self, filename: str, *, with_audio: bool = True) -> None:
        transcript = Transcript(
            filename, "en", [Segment(0, 0, 2, "First phrase"), Segment(1, 2, 4, "Second phrase")]
        )
        path = self.document(filename)
        save_transcript(transcript, path)
        self.inputs[filename] = path.read_bytes()
        if with_audio:
            # Two steady voiced intervals with deliberately different pitch and volume.
            sf = pytest.importorskip("soundfile")
            t = np.arange(32000) / 16000
            audio = np.concatenate(
                [0.1 * np.sin(2 * np.pi * 180 * t), 0.4 * np.sin(2 * np.pi * 260 * t)]
            )
            sf.write(self.audio(filename), audio, 16000)
            self.recordings.append(filename)

    def run(self, *, prosody=True, emotion=False, skip=True) -> list[Transcript]:
        config = EnrichmentConfig(
            device="cpu", enable_prosody=prosody, enable_emotion=emotion, skip_existing=skip
        )
        results = enrich_directory(self.root, config)
        assert sorted(t.file_name for t in results) == sorted(self.recordings)
        for transcript in results:
            saved = load_transcript(self.document(transcript.file_name), strict=True)
            assert [s.id for s in saved.segments] == [0, 1]
            assert [s.audio_state for s in saved.segments] == [
                s.audio_state for s in transcript.segments
            ]
        return results


@given("a clean test project directory", target_fixture="project")
def clean_project(tmp_path):
    (tmp_path / "input_audio").mkdir()
    (tmp_path / "whisper_json").mkdir()
    return Project(tmp_path)


@given(parsers.parse('a transcribed file "{filename}" exists'))
@given(parsers.parse('a transcript object for "{filename}"'))
def add_recording(project, filename):
    project.add(filename)


@given("transcribed files exist:")
def add_recordings(project, datatable):
    for (filename,) in datatable[1:]:
        project.add(filename)


@given("the corresponding audio file exists")
def audio_exists(project):
    (name,) = project.recordings
    assert project.audio(name).is_file()


@given("the transcript is already enriched")
def already_enriched(project):
    (transcript,) = project.run(skip=False)
    assert transcript.meta["audio_enrichment"]["success_count"] == 2
    name = transcript.file_name
    project.inputs[name] = project.document(name).read_bytes()


@given(parsers.parse('a transcript JSON for "{filename}" exists'))
def add_missing(project, filename):
    project.add(filename, with_audio=False)


@given(parsers.parse('the audio file "{filename}" does not exist'))
def audio_missing(project, filename):
    assert not project.audio(filename).exists()


@when("I enrich the transcript with prosody enabled", target_fixture="results")
@when("I enrich the directory with prosody enabled", target_fixture="results")
@when("I enrich the directory with skip_existing enabled", target_fixture="results")
def with_prosody(project):
    return project.run()


@when("I enrich the transcript with emotion enabled", target_fixture="results")
def with_emotion(project):
    return project.run(prosody=False, emotion=True)


@when("I enrich the transcript with prosody and emotion enabled", target_fixture="results")
def with_both(project):
    return project.run(emotion=True)


@when("I enrich the transcript object with prosody enabled", target_fixture="results")
def enrich_object(project):
    (filename,) = project.recordings
    source = load_transcript(project.document(filename))
    enriched = enrich_transcript(
        source, project.audio(filename), EnrichmentConfig(enable_emotion=False)
    )
    assert project.document(filename).read_bytes() == project.inputs[filename]
    return [enriched]


@pytest.fixture
def states(results):
    assert results
    states = []
    for transcript in results:
        assert len(transcript.segments) == 2
        for segment in transcript.segments:
            assert segment.audio_state, (transcript.file_name, segment.id)
            states.append(segment.audio_state)
    return states


@then("the transcript has audio_state for all segments")
@then("all transcripts have audio_state data")
@then("the enriched transcript has audio_state")
def all_states_present(project, states):
    assert len(states) == 2 * len(project.recordings)


@then("each audio_state contains prosody data")
@then("the prosody features include pitch, energy, and rate")
def prosody_present(states):
    for state in states:
        status = state["extraction_status"]
        assert status["prosody"] == "success", status["errors"]
        assert {"pitch", "energy", "rate", "pauses"} <= state["prosody"].keys()


@then("each audio_state has extraction_status")
@then("each transcript has extraction_status")
@then("each extraction_status has valid status values")
def check_status(states):
    for state in states:
        status = state["extraction_status"]
        assert status["errors"] == []
        assert status["prosody"] == "success"
        assert status["emotion_dimensional"] == ("success" if state["emotion"] else "skipped")
        assert status["emotion_categorical"] == "skipped"


@then("each audio_state contains emotion data")
def emotion_present(states):
    for state in states:
        status = state["extraction_status"]
        assert status["emotion_dimensional"] == "success", status["errors"]
        assert state["emotion"]


@then("the emotion data includes dimensional values")
@then("each audio_state emotion has valid score ranges")
def emotion_scores(states):
    for state in states:
        for key in ("valence", "arousal", "dominance"):
            score = state["emotion"][key]["score"]
            assert isinstance(score, float) and 0.0 <= score <= 1.0


@then(parsers.parse('the transcript for "{filename}" is unchanged'))
def unchanged(project, filename):
    assert project.document(filename).read_bytes() == project.inputs[filename]


@then(parsers.parse('the enrichment skips "{filename}"'))
def missing_file_skipped(project, results, filename, caplog):
    assert filename not in {t.file_name for t in results}
    unchanged(project, filename)
    assert any(
        filename in message and "Audio file not found" in message for message in caplog.messages
    )


@then("other files are enriched successfully")
def others_saved(project, states):
    assert project.recordings
    for name in project.recordings:
        assert project.document(name).read_bytes() != project.inputs[name]
    prosody_present(states)


@then("each audio_state has a text rendering")
@then("each audio_state has a rendering field")
@then("the rendering is a human-readable text description")
def nonempty_rendering(states):
    for state in states:
        assert isinstance(state["rendering"], str) and state["rendering"].strip()


@then('the rendering matches the format "[audio: ...]"')
def rendering_format(states):
    for state in states:
        rendering = state["rendering"]
        assert rendering.startswith("[audio:") and rendering.endswith("]")
        assert rendering[len("[audio:") : -1].strip()


@then("the prosody levels are relative to the two recorded intervals")
def relative_prosody(states):
    prosody_present(states)
    assert [s["prosody"]["energy"]["level"] for s in states] == ["low", "high"]


@then("the baseline is computed from sampled segments")
def sampled_baseline(results, states):
    (transcript,) = results
    meta = transcript.meta["audio_enrichment"]
    assert meta["speaker_baseline_computed"] is True
    baseline = meta["speaker_baseline"]
    assert baseline["sample_count"] == 2
    assert baseline["quality"] == "low_samples"
    measured = [s["prosody"]["energy"]["db_rms"] for s in states]
    assert baseline["energy_median"] == pytest.approx(np.median(measured))
    assert baseline["energy_std"] == pytest.approx(np.std(measured))


@then("the transcript JSON validates against schema v2")
def schema_valid(project):
    assert project.inputs
    for name in project.inputs:
        valid, errors = validate_transcript_json(project.document(name))
        assert valid, errors


@then("each audio_state prosody has valid level enums")
def prosody_levels(states):
    prosody_present(states)
    for state in states:
        for name in ("pitch", "energy", "rate"):
            assert state["prosody"][name]["level"] in {
                "very_low",
                "low",
                "neutral",
                "high",
                "very_high",
                "unknown",
            }
