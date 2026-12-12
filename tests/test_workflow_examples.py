"""Exercise the workflow entry points against actual saved transcript JSON."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

from examples.workflows._transcript import feature_groups
from examples.workflows.meeting_transcription import MeetingAnalyzer
from examples.workflows.podcast_processing import PodcastAnalyzer
from transcription import Segment, Transcript, save_transcript

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
WORKFLOWS = ("workflows/meeting_transcription.py", "workflows/podcast_processing.py")


def run_example(root, name, *args):
    return subprocess.run(
        [sys.executable, str(EXAMPLES / name), *args],
        cwd=root,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=25,
    )


def check_commands(message):
    assert "slower-whisper transcribe --root ." in message
    assert "slower-whisper enrich --root ." in message
    assert "raw_audio/" in message
    assert "Traceback" not in message


@pytest.mark.parametrize("script", WORKFLOWS)
def test_help_and_missing_transcript_explain_the_same_cli_project(tmp_path, script):
    result = run_example(tmp_path, script, "--help")
    assert result.returncode == 0, result.stderr
    check_commands(result.stdout)
    audio = tmp_path / "meeting.wav"
    audio.touch()
    missing = run_example(tmp_path, script, "--audio", str(audio))
    assert missing.returncode == 1
    check_commands(missing.stderr)
    assert "meeting.json" in missing.stderr and "whisper_json" in missing.stderr


def test_prompt_walkthrough_works_without_interactive_input(tmp_path):
    result = run_example(tmp_path, "llm_integration/quick_start.py")
    assert result.returncode == 0, result.stderr
    check_commands(result.stdout)
    assert "whisper_json/your_audio.json" in result.stdout


@pytest.mark.parametrize("silent", [True, False])
def test_saved_transcript_with_optional_features_disabled(tmp_path, silent):
    audio = tmp_path / "raw_audio" / "recording.wav"
    audio.parent.mkdir()
    audio.touch()
    group = {
        "prosody": {
            "pitch": {"level": "high", "contour": "falling"},
            "energy": {"level": "high", "db_rms": -20.0},
            "rate": {"level": "high", "syllables_per_sec": 4.0},
            "pauses": {"count": 0},
        },
        "emotion": None,
    }
    segment = Segment(id=0, start=0.0, end=2.5, text="It works.", audio_state=group)
    transcript = Transcript(
        file_name=audio.name, language="en", segments=[] if silent else [segment]
    )
    source = tmp_path / "whisper_json" / "recording.json"
    source.parent.mkdir()
    save_transcript(transcript, source)
    original = source.read_bytes()
    for script in WORKFLOWS:
        result = run_example(tmp_path, script, "--audio", str(audio))
        assert result.returncode == 0, result.stderr
    assert source.read_bytes() == original
    reports = tmp_path / "outputs"
    meeting = reports / "meetings"
    assert (reports / "podcasts/recording_show_notes.md").is_file()
    with (meeting / "recording.csv").open(encoding="utf-8") as rows:
        data = list(csv.DictReader(rows))
    if silent:
        assert data == []
        assert json.loads((meeting / "recording_engagement.json").read_text()) == []
    else:
        assert data[0]["pitch_level"] == "high"
        assert data[0]["emotion_category"] == data[0]["arousal_score"] == ""
        assert data[0]["pause_count"] == "0"
        assert (
            json.loads((meeting / "recording_engagement.json").read_text())[0]["engagement_score"]
            > 0
        )


def test_v2_and_prior_feature_layouts_produce_the_same_observed_scores():
    axis = {"arousal": {"score": 0.75}, "valence": {"score": 0.0}}
    prosody = {"energy": {"db_rms": 0}, "pitch": None}
    modern = Segment(
        id=0, start=0, end=1, text="Test.", audio_state={"emotion": axis, "prosody": prosody}
    )
    prior = Segment(
        id=1,
        start=1,
        end=2,
        text="Test.",
        audio_state={"emotion": {"dimensional": axis}, **prosody},
    )
    assert feature_groups(modern) == feature_groups(prior)
    transcript = Transcript(file_name="test.wav", language="en", segments=[modern, prior])
    assert PodcastAnalyzer(transcript)._calculate_engagement_score(modern) == pytest.approx(0.6)
    timeline = MeetingAnalyzer(transcript).calculate_engagement_timeline(window_size=1)
    assert len(timeline) == 2
    assert all(row["engagement_score"] == pytest.approx(0.675) for row in timeline)


def test_strong_prosody_and_empty_rerun_replace_both_meeting_reports(tmp_path):
    audio = tmp_path / "raw_audio/recording.wav"
    audio.parent.mkdir()
    audio.touch()
    source = tmp_path / "whisper_json/recording.json"
    source.parent.mkdir()
    reports = tmp_path / "outputs/meetings"
    group = {
        "prosody": {
            "pitch": {"level": "very_high"},
            "energy": {"level": "very_loud", "db_rms": -10.0},
            "rate": {"level": "very_fast", "syllables_per_sec": 7.0},
        }
    }
    segment = Segment(id=0, start=0, end=1, text="Great!", audio_state=group)
    transcript = Transcript(file_name=audio.name, language="en", segments=[segment])
    for observed in (True, False):
        if not observed:
            segment.audio_state = None
        save_transcript(transcript, source)
        process = run_example(tmp_path, "workflows/meeting_transcription.py", "--audio", str(audio))
        assert process.returncode == 0, process.stderr
        moments = json.loads((reports / "recording_key_moments.json").read_text())
        timeline = json.loads((reports / "recording_engagement.json").read_text())
        assert bool(timeline) is observed
        if observed:
            assert [moment["type"] for moment in moments] == ["high_excitement"]
        else:
            assert timeline == moments == []
