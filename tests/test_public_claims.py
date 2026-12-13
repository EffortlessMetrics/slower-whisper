"""Keep current instructions aligned with the installed and mounted interfaces."""

from __future__ import annotations

import ast
import csv
import inspect
import json
import os
import re
import stat
from collections import Counter
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from scripts import verify_code_examples as examples
from transcription import (
    EnrichmentConfig,
    StreamingEnrichmentSession,
    StreamingSession,
    TranscriptionConfig,
    transcribe_bytes,
)
from transcription._config_file import read_config_file
from transcription.cli import build_parser

ROOT = Path(__file__).resolve().parents[1]


def test_current_guides_match_python_and_cli_interfaces():
    if os.name == "posix" and (ROOT / ".git").exists():
        assert (ROOT / "scripts/verify_code_examples.py").stat().st_mode & stat.S_IXUSR
    assert not (issues := examples.verify(ROOT)), "\n".join(map(str, issues))


@pytest.mark.parametrize(
    "command",
    [
        "python transcribe_pipeline.py --audio meeting.wav",
        "python3 ./scripts/audio_enrich.py",
        "uv run python -m scripts.transcribe_pipeline",
        "python -m scripts.audio_enrich --skip-existing",
        "slower-whisper enrich --enrich-config=stage.json",
        'logger.error("Use slower-whisper-enrich here")',
    ],
)
def test_removed_commands_fail_in_text_and_help(command):
    for filename in ("README.md", "examples/demo.py", "docs/MIGRATION_V2.md"):
        findings = list(examples.check_removed(Path(filename), f"Instructions\n{command}"))
        assert len(findings) == 1 and findings[0].line == 2


def test_historical_reference_cannot_mask_a_broken_replacement(tmp_path):
    archive = tmp_path / "docs" / "archive" / "prior.md"
    archive.parent.mkdir(parents=True)
    archive.touch()
    guide = tmp_path / "docs" / "current.md"
    guide.touch()
    current = set(examples.current_files(tmp_path))
    assert Path("docs/current.md") in current
    assert Path("docs/archive/prior.md") not in current

    migration = Path("docs/MIGRATION_V2.md")
    row = "| `audio_enrich.py` | `slower-whisper enrich` |"
    assert not list(examples.check_removed(migration, row))
    assert list(
        examples.check_removed(migration, row.replace("slower-whisper enrich", "audio_enrich.py"))
    )
    assert list(
        examples.check_removed(migration, row.replace("audio_enrich.py", "python audio_enrich.py"))
    )


def test_python_and_shell_examples_fail_on_drift_without_running_commands():
    guide = Path("README.md")
    code = "from transcription import transcribe_bytes as tx, missing\nx = tx(data, format='wav')"
    findings = list(examples.check_python(guide, 10, code, {"transcribe_bytes": transcribe_bytes}))
    assert [i.line for i in findings] == [11, 12]
    assert "missing" in findings[0].message and "format" in findings[1].message
    assert list(examples.check_python(guide, 10, "from import", {}))
    issues = list(examples.check_cli(guide, 3, "slower-whisper export data.json", build_parser()))
    assert len(issues) == 1 and "--format" in issues[0].message


@pytest.mark.parametrize("language", ["json", "yaml"])
def test_configuration_examples_load_every_documented_option(tmp_path, language):
    if language == "yaml":
        pytest.importorskip("yaml")
    guide = (ROOT / "docs" / "CONFIGURATION.md").read_text()
    seen = set()
    for line, lang, code in examples.fenced_blocks(guide):
        if lang != language:
            continue
        path = tmp_path / f"example-{line}.{lang}"
        path.write_text(code, encoding="utf-8")
        data = read_config_file(path)
        if "segments" in data:
            continue  # Transcript output in the word-timestamp example.
        kind = EnrichmentConfig if "enable_prosody" in data else TranscriptionConfig
        config = kind.from_file(path)
        assert config._source_fields == set(data), f"Unrecognized option on line {line}"
        seen.add(kind)
    assert seen == {TranscriptionConfig, EnrichmentConfig}


@pytest.mark.parametrize(
    ("filename", "session_type"),
    [
        ("CONFIGURATION.md", StreamingEnrichmentSession),
        ("POST_PROCESSING.md", StreamingEnrichmentSession),
        ("LLM_PROMPT_PATTERNS.md", StreamingSession),
    ],
)
def test_streaming_examples_call_real_methods_and_flush(filename, session_type):
    guide = (ROOT / "docs" / filename).read_text()
    used = set()
    for _, lang, code in examples.fenced_blocks(guide):
        if lang != "python" or f"{session_type.__name__}(" not in code:
            continue
        for node in ast.walk(ast.parse(code)):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            target = node.func.value
            if isinstance(target, ast.Name) and target.id == "session":
                method = getattr(session_type, node.func.attr)
                kwargs = {kw.arg: kw.value for kw in node.keywords}
                inspect.signature(method).bind(None, *node.args, **kwargs)
                used.add(node.func.attr)
    assert {"ingest_chunk", "end_of_stream"} <= used


def test_documented_events_and_start_config_match_shipped_schema():
    schema = json.loads((ROOT / "transcription/schemas/stream_event.schema.json").read_text())
    validator = Draft202012Validator(schema)
    server = validator.evolve(schema={"$ref": "#StableWebSocketEvent"})
    config = validator.evolve(schema={"$ref": "#StableWebSocketConfig"})
    guide = (ROOT / "docs/STREAMING_API.md").read_text()
    supported = schema["$defs"]["StableWebSocketEvent"]["properties"]["type"]["enum"]
    table = guide.split("| Server message |", 1)[1].split("\n\n", 1)[0]
    assert sorted(re.findall(r"^\| `([A-Z_]+)` \|", table, re.M)) == sorted(supported)
    messages = [
        json.loads(code) for _, lang, code in examples.fenced_blocks(guide) if lang == "json"
    ]
    assert {"START_SESSION", "FINALIZED", "RESUME_SESSION"} <= {msg["type"] for msg in messages}
    for message in messages:
        if message["type"] == "START_SESSION":
            config.validate(message["config"])
        if message["type"] in supported:
            server.validate(message)
    assert "#StableWebSocketConfig" in guide and "#StableWebSocketEvent" in guide


def test_current_support_matrix_and_limits_are_visible():
    for path in ("README.md", "docs/INDEX.md", "ROADMAP.md", "CHANGELOG.md"):
        content = (ROOT / path).read_text().split("## Historical design notes")[0]
        current = re.split(r"^## \[\d", content, maxsplit=1, flags=re.M)[0].lower()
        assert "candidate" in current and "installed_product.md" in current
        assert "deprecated" in current and "sse" in current and "deferred" in current
        assert "process" in current
    matrix = (ROOT / "docs/INSTALLED_PRODUCT.md").read_text()
    assert all(term in matrix for term in ("Linux", "3.12", "3.13", "GPU", "CPU", "WebSocket"))
    assert "public-claim-audit" in matrix
    guide = (ROOT / "docs/STREAMING_API.md").read_text()
    sse = guide.split("## REST SSE API", 1)[1]
    assert "Experimental and deprecated" in sse
    assert "X-Transcription-Mode: batch" in sse
    assert all(f"Event: `{event}`" not in sse for event in ["progress", "segment_update", "done"])


@pytest.mark.parametrize("marker", ["```", "~~~~"])
def test_longer_closing_fence_does_not_hide_invalid_examples(tmp_path, monkeypatch, marker):
    guide = tmp_path / "README.md"
    guide.write_text(
        f"Text\n{marker}python\nfrom transcription import missing\n{marker}{marker[0]}\n"
    )
    monkeypatch.setattr(examples, "GUIDES", ("README.md",))
    [issue] = examples.verify(tmp_path)
    assert issue.line == 3 and "missing" in issue.message


def test_fence_length_marker_and_indentation_control_snippets():
    blocks = list(
        examples.fenced_blocks("  ````python title\n  x = 2\n  ```\n  ~~~~\n  `````\n~~~sh\nnext\n")
    )
    assert blocks == [(1, "python", "x = 2\n```\n~~~~\n"), (6, "sh", "next\n")]


def test_quickstart_does_not_write_back_to_the_cli_project():
    guide = (ROOT / "docs/QUICKSTART.md").read_text()
    assert 'root="python-output"' in guide
    assert 'root="."' not in guide


def test_maintainer_guide_points_to_existing_source_and_dataset_paths():
    guide = (ROOT / "CLAUDE.md").read_text(encoding="utf-8")
    surfaces = guide.split("## Key Surfaces", 1)[1].split("\n## ", 1)[0]
    paths = re.findall(r"^\| [^|]+ \| `([^`]+)` \|$", surfaces, re.MULTILINE)
    assert paths
    for path in paths:
        assert any(ROOT.glob(path)), path


@pytest.mark.parametrize(
    "name",
    [
        "README.md",
        "CONTRIBUTING.md",
        "CLAUDE.md",
        "AGENTS.md",
        ".github/workflows/README.md",
        "ROADMAP.md",
        *sorted(path.relative_to(ROOT).as_posix() for path in (ROOT / "docs").glob("*.md")),
        "docs/audit/EXHIBITS.md",
        "docs/audit/pr/_bundles/README.md",
        "docs/releases/RECOVERY.md",
        "docs/releases/CANDIDATES.md",
        "docs/releases/RELEASE.md",
        "docs/releases/PACKAGING.md",
        "docs/releases/GITHUB_RELEASE_v1.1.0.md",
        "docs/releases/RELEASE_CHECKLIST.md",
        "CHANGELOG.md",
    ],
)
def test_project_guides_link_to_existing_files_and_headings(name):
    """Check ordinary inline repository links offline, including the release path."""
    source = ROOT / name
    text = source.read_text(encoding="utf-8")
    if name == "CHANGELOG.md":
        text = re.split(r"^## \[\d", text, maxsplit=1, flags=re.M)[0]
    for link in re.findall(r"\[[^\]\n]*\]\(([^)\s]+)\)", text):
        if link.startswith(("http:", "https:", "mailto:")):
            continue
        relative, _, anchor = link.partition("#")
        path = source.parent / relative if relative else source
        assert path.exists(), f"{name} links to missing {link}"
        if anchor and path.suffix == ".md":
            headings = re.findall(r"^#{1,6}\s+(.+)$", path.read_text(encoding="utf-8"), re.M)
            slugs = {
                re.sub(r"[^\w -]", "", heading.strip().lower()).replace(" ", "-")
                for heading in headings
            }
            assert anchor in slugs, f"{name} links to missing heading {link}"


def test_candidate_review_accounts_for_each_proposal_once():
    directory = ROOT / "docs" / "releases"
    with (directory / "candidates.csv").open(encoding="utf-8", newline="") as source:
        proposals = list(csv.DictReader(source))
    numbers = [int(row["pull_request"]) for row in proposals]
    assert numbers == sorted(set(numbers))
    actual = Counter(
        (row["family"], row["disposition"], row["related_merges"]) for row in proposals
    )

    review = (directory / "CANDIDATES.md").read_text(encoding="utf-8")
    families = re.findall(
        r"^\| ([^|]+) \| (\d+) \| (reference|superseded|defer|reject) \| (.*?) \| ",
        review,
        re.M,
    )
    assert families and len({row[0] for row in families}) == len(families)
    reported = {
        (family, decision, " ".join(re.findall(r"/pull/(\d+)", links))): int(count)
        for family, count, decision, links in families
    }
    assert actual == reported
    for decision, total in Counter(row["disposition"] for row in proposals).items():
        assert f"**{decision.capitalize()} ({total})**" in review
