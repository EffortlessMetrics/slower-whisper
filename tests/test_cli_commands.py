"""Registration, help and config precedence in the installed command line."""

import argparse

import pytest

from transcription import cli
from transcription.cli_commands import cache, enrich, transcribe

COMMANDS = (
    "transcribe",
    "enrich",
    "cache",
    "samples",
    "export",
    "validate",
    "benchmark",
    "store",
    "outcomes",
    "doctor",
    "privacy",
    "speakers",
    "rag",
    "webhook",
)


def test_parser_and_dispatcher_cover_the_same_commands():
    assert cli.build_parser().commands == COMMANDS
    assert set(cli._command_handlers()) == set(COMMANDS)


@pytest.mark.parametrize("name", COMMANDS)
def test_help_works_before_command_execution(name, capsys):
    with pytest.raises(SystemExit) as result:
        cli.main([name, "--help"])
    assert result.value.code == 0
    output = capsys.readouterr()
    assert f"slower-whisper {name}" in output.out
    assert "--help" in output.out
    assert not output.err


def parse_in_isolation(builder, arguments):
    parser = argparse.ArgumentParser()
    builder(parser.add_subparsers(dest="command", required=True))
    isolated = parser.parse_args(arguments)
    assert isolated == cli.build_parser().parse_args(arguments)
    return isolated


@pytest.mark.parametrize("suffix", ["", "-json"])
def test_transcribe_standalone_aliases_and_precedence(tmp_path, monkeypatch, suffix):
    monkeypatch.setenv("SLOWER_WHISPER_LANGUAGE", "de")
    settings = tmp_path / "transcribe.json"
    settings.write_text('{"skip_existing_json": true, "model": "tiny"}', encoding="utf-8")
    args = parse_in_isolation(
        transcribe.build_transcribe_parser,
        ["transcribe", "--config", str(settings), f"--no-skip-existing{suffix}"],
    )
    config = cli._config_from_transcribe_args(args)
    assert config == transcribe.config_from_transcribe_args(args)
    assert config.language == "de"
    assert config.model == "tiny"
    assert config.skip_existing_json is False


@pytest.mark.parametrize(
    ("options", "turns", "stats"),
    [
        ([], True, False),
        (["--enable-speaker-analytics", "--no-enable-turn-metadata"], True, True),
        (["--enable-speaker-stats", "--no-enable-speaker-analytics"], False, False),
    ],
)
def test_enrichment_standalone_grouped_flags(tmp_path, monkeypatch, options, turns, stats):
    monkeypatch.setenv("SLOWER_WHISPER_ENRICH_MAX_WORKERS", "7")
    settings = tmp_path / "enrich.json"
    settings.write_text(
        '{"enable_turn_metadata": true, "enable_speaker_stats": false, "use_cache": true}',
        encoding="utf-8",
    )
    args = parse_in_isolation(
        enrich.build_enrich_parser,
        ["enrich", "--config", str(settings), "--no-cache", *options],
    )
    config = cli._config_from_enrich_args(args)
    assert config == enrich.config_from_enrich_args(args)
    assert config.enable_turn_metadata is turns
    assert config.enable_speaker_stats is stats
    assert config.use_cache is False
    assert config.max_workers == 7


def test_cache_standalone_parser_keeps_confirmation_aliases():
    args = parse_in_isolation(cache.build_cache_parser, ["cache", "--clear", "enrichment", "-y"])
    assert args.clear == "enrichment"
    assert args.force
    assert not args.show
