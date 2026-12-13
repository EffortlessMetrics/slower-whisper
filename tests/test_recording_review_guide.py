"""The guide and installed qualification use the same file and command arguments."""

from __future__ import annotations

import shlex
from pathlib import Path

from scripts.check_recording_workflow import SOURCE, STEPS
from scripts.verify_code_examples import GUIDES, fenced_blocks
from transcription.dogfood import _parser


def test_review_workflow_uses_installed_arguments():
    root = Path(__file__).resolve().parents[1]
    name = "docs/ADVANTAGE_LAYER_QUICKSTART.md"
    assert name in GUIDES
    document = (root / name).read_text(encoding="utf-8")
    commands = []
    for _, language, code in fenced_blocks(document):
        assert language == "bash"
        lines = code.replace("\\\n", " ").splitlines()
        commands.extend(shlex.split(line) for line in lines if line)
    recording, change, *steps = commands
    assert recording[0] == "slower-whisper-dogfood"
    args = _parser().parse_args(recording[1:])
    assert args.file.name == "selected recording.wav"
    assert args.device == "cpu" and args.model == "tiny"
    assert args.diarization is False and not args.with_llm
    assert args.save_results == args.root / "observations.json"
    assert change == ["cd", str(args.root)]
    assert SOURCE == "whisper_json/selected_recording.json"
    assert steps == [["slower-whisper", *shlex.split(value)] for value in STEPS.values()]
