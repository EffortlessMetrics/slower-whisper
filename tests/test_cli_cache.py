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
    monkeypatch.setenv("HF_HUB_CACHE", str(root / "hf" / "hub"))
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


@pytest.fixture
def managed(tmp_path, monkeypatch):
    root = tmp_path / "managed"
    for name, path in {
        "SLOWER_WHISPER_CACHE_ROOT": root,
        "SLOWER_WHISPER_SAMPLES": root / "samples",
        "HF_HOME": root / "hf",
        "HF_HUB_CACHE": root / "hf" / "hub",
        "TORCH_HOME": root / "torch",
    }.items():
        monkeypatch.setenv(name, str(path))
    return root


def save(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"fixture")
    return path


def test_all_counts_and_clears_only_managed_downloads(managed, capsys):
    settings = [save(managed / key / "settings.json") for key in ("hf", "torch")]
    downloads = [save(managed / key / "hub" / "model") for key in ("hf", "torch")]
    downloads.append(save(managed / "samples" / "sample.wav"))
    assert main(["cache", "--show"]) == 0
    assert "Total:        21.0 B" in capsys.readouterr().out
    assert main(["cache", "--clear", "all", "--force"]) == 0
    assert all(not path.exists() for path in downloads)
    assert all(path.read_bytes() == b"fixture" for path in settings)


def test_model_snapshots_count_the_blob_once_and_ignore_link_targets(managed, capsys):
    from transcription import dogfood_utils

    root = managed / "whisper"
    blob = save(root / "blobs" / "weights")
    external = save(managed.parent / "other" / "weights")
    save(managed / "hf" / "settings.json")
    save(managed / "torch" / "settings.json")
    snapshot = root / "snapshots" / "revision"
    snapshot.mkdir(parents=True)
    (snapshot / "model.bin").symlink_to(blob)
    (snapshot / "same-weights").hardlink_to(blob)
    (snapshot / "external").symlink_to(external)
    (snapshot / "missing").symlink_to(root / "missing")
    (snapshot / "linked").symlink_to(external.parent, target_is_directory=True)
    assert main(["cache", "--show"]) == 0
    assert "Total:        7.0 B" in capsys.readouterr().out
    report = dogfood_utils.get_model_cache_status()
    assert report["caches"]["whisper"]["bytes"] == report["total_bytes"] == 7
    assert dogfood_utils._get_cache_size(snapshot / "linked") == 0
    assert main(["cache", "--clear", "whisper", "--force"]) == 0
    assert external.read_bytes() == b"fixture"


def test_cache_size_skips_vanished_files(managed, monkeypatch):
    from transcription.cli_commands.shared import get_cache_size

    path = save(managed / "weights")
    real_lstat = type(path).lstat

    def disappearing(file):
        if file == path:
            file.unlink()
        return real_lstat(file)

    monkeypatch.setattr(type(path), "lstat", disappearing)
    assert get_cache_size(managed) == 0
    assert not path.exists()


@pytest.mark.parametrize(
    "key,variable",
    [
        ("hf", "HF_HOME"),
        ("hf", "HF_HUB_CACHE"),
        ("torch", "TORCH_HOME"),
        ("samples", "SLOWER_WHISPER_SAMPLES"),
    ],
)
def test_overrides_are_excluded_from_show_and_clear(managed, monkeypatch, capsys, key, variable):
    custom = managed.parent / "other application"
    keep = save(custom / "recording")
    if variable == "HF_HOME":
        monkeypatch.delenv("HF_HUB_CACHE")
    monkeypatch.setenv(variable, str(custom))
    weight = save(managed / "whisper" / "model")
    assert main(["cache", "--show"]) == 0
    shown = capsys.readouterr().out
    assert str(custom) in shown and "shared" in shown
    assert "Total:        7.0 B" in shown
    assert main(["cache", "--clear", key, "--force"]) == 1
    assert "shared" in capsys.readouterr().err
    assert main(["cache", "--clear", "all", "--force"]) == 0
    assert str(custom) in capsys.readouterr().err
    assert keep.read_bytes() == b"fixture"
    assert not weight.exists()


def test_overlapping_sample_override_excludes_the_containing_cache(managed, monkeypatch):
    samples = managed / "emotion" / "my recordings"
    keep = save(samples / "sample.wav")
    monkeypatch.setenv("SLOWER_WHISPER_SAMPLES", str(samples))
    assert main(["cache", "--clear", "emotion", "--force"]) == 1
    assert main(["cache", "--clear", "all", "--force"]) == 0
    assert keep.read_bytes() == b"fixture"


def test_linked_hub_home_is_shared(managed):
    other = managed.parent / "other"
    keep = save(other / "hub" / "model")
    managed.mkdir()
    (managed / "hf").symlink_to(other, target_is_directory=True)
    assert main(["cache", "--clear", "hf", "--force"]) == 1
    assert main(["cache", "--clear", "all", "--force"]) == 0
    assert keep.read_bytes() == b"fixture"


def test_whole_project_as_sample_override_is_never_removed(managed, monkeypatch):
    project = managed.parent / "project"
    keep = save(project / "reports" / "notes.txt")
    monkeypatch.setenv("SLOWER_WHISPER_SAMPLES", str(project))
    assert main(["cache", "--clear", "all", "--force"]) == 0
    assert keep.read_bytes() == b"fixture"
