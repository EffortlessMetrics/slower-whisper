"""Tests for cache command confirmation prompt and --force flag."""

from unittest.mock import patch

import pytest

from transcription.cli import main


@pytest.fixture
def populated_cache(tmp_path, monkeypatch):
    """Make the prompt depend on an actual entry, including in the cancellation tests."""
    root = tmp_path / "cache"
    monkeypatch.setenv("SLOWER_WHISPER_CACHE_ROOT", str(root))
    whisper = root / "whisper"
    whisper.mkdir(parents=True)
    entry = whisper / "model.bin"
    entry.write_bytes(b"fixture")
    return entry


class TestCacheClearConfirmation:
    """Tests for interactive confirmation on cache --clear."""

    def test_interactive_prompt_yes_proceeds(self, populated_cache, capsys):
        """Answering 'y' to prompt clears the cache."""
        with (
            patch("builtins.input", return_value="y") as mock_input,
            patch("sys.stdin.isatty", return_value=True),
        ):
            exit_code = main(["cache", "--clear", "whisper"])

            assert exit_code == 0
            assert mock_input.called
            assert not populated_cache.exists()
            assert populated_cache.parent.is_dir()
            captured = capsys.readouterr()
            assert "Cleared Whisper cache" in captured.out

    def test_interactive_prompt_no_aborts(self, populated_cache, capsys):
        """Answering 'n' to prompt aborts without clearing."""
        with (
            patch("builtins.input", return_value="n") as mock_input,
            patch("sys.stdin.isatty", return_value=True),
        ):
            exit_code = main(["cache", "--clear", "whisper"])

            assert exit_code == 0
            assert mock_input.called
            assert populated_cache.read_bytes() == b"fixture"
            captured = capsys.readouterr()
            assert "Aborted" in captured.out

    @pytest.mark.parametrize("force_flag", ["--force", "-f", "-y"])
    def test_force_flags_skip_prompt(self, populated_cache, force_flag):
        """--force and its aliases skip the confirmation prompt entirely."""
        with (
            patch("builtins.input") as mock_input,
            patch("sys.stdin.isatty", return_value=True),
        ):
            exit_code = main(["cache", "--clear", "whisper", force_flag])

            assert exit_code == 0
            assert not mock_input.called
            assert not populated_cache.exists()
            assert populated_cache.parent.is_dir()


class TestCacheClearNonInteractive:
    """Tests for non-interactive (piped/scripted) cache --clear behavior."""

    def test_non_interactive_without_force_fails(self, populated_cache, capsys):
        """Non-interactive mode without --force returns error."""
        with (
            patch("builtins.input") as mock_input,
            patch("sys.stdin.isatty", return_value=False),
        ):
            exit_code = main(["cache", "--clear", "whisper"])

            assert exit_code == 1
            assert not mock_input.called
            assert populated_cache.read_bytes() == b"fixture"
            captured = capsys.readouterr()
            assert "requires --force" in captured.err

    def test_non_interactive_with_force_succeeds(self, populated_cache, capsys):
        """Non-interactive mode with --force proceeds normally."""
        with patch("sys.stdin.isatty", return_value=False):
            exit_code = main(["cache", "--clear", "whisper", "--force"])

            assert exit_code == 0
            assert not populated_cache.exists()
            assert populated_cache.parent.is_dir()


def test_show_walks_each_location_once_without_creating_directories(tmp_path, monkeypatch, capsys):
    from transcription.cli_commands import cache

    root = tmp_path / "empty"
    monkeypatch.setenv("SLOWER_WHISPER_CACHE_ROOT", str(root))
    monkeypatch.setenv("SLOWER_WHISPER_SAMPLES", str(root / "samples"))
    monkeypatch.setenv("HF_HOME", str(root / "hf"))
    monkeypatch.setenv("TORCH_HOME", str(root / "torch"))
    with (
        patch.object(cache, "_cache_size", wraps=cache._cache_size) as size,
        patch.object(cache, "get_cache_size", return_value=100) as walk,
        patch.object(cache, "_measurement_paths", wraps=cache._measurement_paths) as database,
    ):
        assert main(["cache", "--show"]) == 0
    assert size.call_count == len(cache.CACHE_NAMES)
    assert {call.args[0] for call in size.call_args_list} == set(cache.CACHE_NAMES)
    assert len({call.args[1] for call in size.call_args_list}) == len(cache.CACHE_NAMES)
    assert walk.call_count == len(cache.CACHE_NAMES) - 1
    database.assert_called_once_with(root / "enrichment")
    assert "600.0 B" in capsys.readouterr().out
    assert not root.exists()
