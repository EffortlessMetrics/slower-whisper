"""One verified extraction path shared by the setup, fetch and legacy download scripts."""

from __future__ import annotations

import hashlib
import io
import json
import subprocess
import sys
import tarfile
from pathlib import Path

import numpy as np
import pytest

from scripts import benchmark_corpus as corpus
from scripts import fetch_datasets
from transcription.benchmarks import get_benchmarks_root, iter_librispeech

ROOT = Path(__file__).resolve().parents[1]
SPLIT = "dev-other"
DATASET = f"librispeech-{SPLIT}"


def run(script, *args, expected=0):
    execution = subprocess.run(
        [sys.executable, "-S", str(ROOT / "scripts" / script), *args],
        capture_output=True,
        text=True,
        check=False,
    )
    assert execution.returncode == expected, execution.stdout + execution.stderr
    return execution.stdout + execution.stderr


def add_file(archive, name, data):
    entry = tarfile.TarInfo(f"LibriSpeech/{SPLIT}/44/111/{name}")
    entry.size = len(data)
    archive.addfile(entry, io.BytesIO(data))


@pytest.fixture
def split(tmp_path, monkeypatch):
    import soundfile as sf

    fixture = tmp_path / "fixtures"
    monkeypatch.setenv("SLOWER_WHISPER_CACHE_ROOT", str(tmp_path / "default"))
    monkeypatch.setenv("SLOWER_WHISPER_BENCHMARKS", str(tmp_path / "external"))
    monkeypatch.setenv("SLOWER_WHISPER_BENCHMARK_FIXTURES", str(fixture))

    binary = io.BytesIO()
    sf.write(binary, np.zeros(16000), 16000, format="FLAC")
    package = tmp_path / "source.tar.gz"
    with tarfile.open(package, "w:gz") as archive:
        for n in range(2):
            add_file(archive, f"44-111-{n:04}.flac", binary.getvalue())
        add_file(archive, "44-111.trans.txt", b"44-111-0000 FIRST\n44-111-0001 SECOND\n")

    manifest = Path("datasets/asr") / DATASET / "manifest.json"
    data = json.loads((ROOT / "benchmarks" / manifest).read_text())
    data["download"].update(
        size_bytes=package.stat().st_size,
        sha256=hashlib.sha256(package.read_bytes()).hexdigest(),
    )
    data["meta"].update(speaker_count=1, sample_count=2)
    path = fixture / manifest
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(data))
    return package


def test_scripts_and_runners_share_one_verified_directory(split, tmp_path, monkeypatch):
    assert get_benchmarks_root() == corpus.get_cache_dir() == tmp_path / "external"
    monkeypatch.delenv("SLOWER_WHISPER_BENCHMARKS")
    assert corpus.get_cache_dir() == get_benchmarks_root() == tmp_path / "default/benchmarks"
    run("setup_benchmark_datasets.py", "setup", DATASET, "--archive", str(split))
    for script, flags in [
        ("setup_benchmark_datasets.py", ["verify", DATASET]),
        ("fetch_datasets.py", ["verify", "--dataset", DATASET]),
        ("download_datasets.py", ["--verify", "--dataset", DATASET]),
    ]:
        run(script, *flags)
    # The second invocation must reuse the verified copy without making a request.
    run("download_datasets.py", "--dataset", DATASET)
    run("fetch_datasets.py", "fetch", "--dataset", DATASET)
    samples = list(iter_librispeech(split=SPLIT))
    assert [s.reference_transcript for s in samples] == ["FIRST", "SECOND"]
    assert all(s.audio_path.is_file() for s in samples)
    assert not (get_benchmarks_root() / "asr").exists()
    index = json.loads((corpus.split_directory(SPLIT) / corpus.INDEX).read_text())
    assert index["archive_sha256"] == corpus.calculate_sha256(split)
    assert "FIRST" not in str(index)


def test_download_stream_is_checked_before_extraction(split, monkeypatch):
    requests = []

    def download(url, *, timeout):
        requests.append((url, timeout))
        return split.open("rb")

    monkeypatch.setattr(corpus, "urlopen", download)
    corpus.install_split(SPLIT)
    corpus.install_split(SPLIT)
    assert requests == [(corpus.manifest_for(SPLIT)["download"]["url"], 90)]
    split.write_bytes(b"a" * split.stat().st_size)
    with pytest.raises(ValueError, match="mismatch"):
        corpus.install_split(SPLIT, force=True)
    corpus.verify_split(SPLIT)
    assert not list(corpus.split_directory(SPLIT).parent.glob(".staging-*"))


@pytest.mark.parametrize(
    "damage", ["missing", "unpaired", "duplicate", "invalid", "audio", "transcript", "index"]
)
def test_verification_reads_every_recording_and_reference(split, damage):
    corpus.install_split(SPLIT, archive=split)
    root = corpus.split_directory(SPLIT)
    chapter = root / "44" / "111"
    audio = chapter / "44-111-0001.flac"
    ref = chapter / "44-111.trans.txt"
    if damage == "missing":
        audio.unlink()
    elif damage == "unpaired":
        (chapter / "extra.flac").write_bytes(audio.read_bytes())
    elif damage == "duplicate":
        ref.write_text(ref.read_text() * 2)
    elif damage == "invalid":
        audio.write_bytes(b"")
    elif damage == "audio":
        audio.write_bytes(audio.read_bytes() + b"changed")
    elif damage == "transcript":
        ref.write_text(ref.read_text().replace("SECOND", "CHANGED"))
    else:
        (root / corpus.INDEX).unlink()
    with pytest.raises(ValueError):
        corpus.verify_split(SPLIT)
    run("setup_benchmark_datasets.py", "verify", DATASET, expected=1)
    run("fetch_datasets.py", "verify", "--dataset", DATASET, expected=1)
    run("download_datasets.py", "--verify", "--dataset", DATASET, expected=1)


def test_failed_swap_restores_the_original(split, monkeypatch):
    corpus.install_split(SPLIT, archive=split)
    directory = corpus.split_directory(SPLIT)
    original = directory / "user-note"
    original.write_text("keep")
    rename = Path.rename

    def interrupt(source, dest):
        if source.name == SPLIT and source.parent != directory.parent:
            raise OSError("swap interrupted")
        return rename(source, dest)

    with monkeypatch.context() as m:
        m.setattr(Path, "rename", interrupt)
        with pytest.raises(OSError, match="interrupted"):
            corpus.install_split(SPLIT, archive=split, force=True)
    assert original.read_text() == "keep"
    corpus.verify_split(SPLIT)
    corpus.install_split(SPLIT, archive=split, force=True)
    [backup] = directory.parent.glob(f".{SPLIT}-previous-*")
    assert (backup / "user-note").read_text() == "keep"
    corpus.verify_split(SPLIT)


def test_malformed_manifests_are_counted_as_validation_failures(tmp_path, monkeypatch):
    target = tmp_path / "asr" / "missing"
    target.mkdir(parents=True)
    (target / "manifest.json").write_text("{")
    monkeypatch.setattr(fetch_datasets, "MANIFEST_DIR", tmp_path)
    assert fetch_datasets.validate_manifests() == (0, 1)


@pytest.mark.parametrize("track", ["asr", "streaming"])
def test_split_alias_and_explicit_selection_share_manifest(split, track, capsys, monkeypatch):
    from transcription.benchmark_cli import get_benchmark_runner
    from transcription.cli import main

    corpus.install_split(SPLIT, archive=split)
    args = ["--track", track, "--limit", "1", "--dry-run"]
    capsys.readouterr()
    assert main(["benchmark", *args, "--dataset", DATASET]) == 0
    output = capsys.readouterr().out
    assert SPLIT in output and "44-111-0000" in output and "44-111-0001" not in output
    assert "test-clean" not in output
    assert main(["benchmark", "run", *args, "--dataset", "librispeech", "--split", SPLIT]) == 0
    assert output == capsys.readouterr().out
    assert main(["benchmark", "run", *args, "--dataset", DATASET, "--split", "dev-clean"]) == 1
    runner = get_benchmark_runner(track, DATASET)
    manifest = corpus.fixture_root() / "datasets" / "asr" / DATASET / "manifest.json"
    assert runner.dataset == "librispeech" and runner.split == SPLIT
    result = runner.run(limit=0)
    assert result.receipt.manifest_digest == corpus.calculate_sha256(manifest)
    assert get_benchmark_runner(track, "librispeech").split == "test-clean"
    assert get_benchmark_runner(track, "librispeech", "dev").split == "dev-clean"


@pytest.mark.parametrize(
    "problem", ["missing", "duplicate", "no_text", "wrong_chapter", "unpaired"]
)
def test_runtime_never_shrinks_a_broken_librispeech_selection(split, problem):
    from transcription.cli import main

    corpus.install_split(SPLIT, archive=split)
    root = corpus.split_directory(SPLIT) / "44" / "111"
    ref = root / "44-111.trans.txt"
    audio = root / "44-111-0001.flac"
    if problem == "missing":
        audio.unlink()
    elif problem == "unpaired":
        (root / "extra.flac").write_bytes(audio.read_bytes())
    elif problem == "no_text":
        ref.write_text(ref.read_text().replace(" SECOND", ""))
    elif problem == "wrong_chapter":
        ref.write_text(ref.read_text().replace("44-111-0001", "44-222-0001"))
    else:
        ref.write_text(ref.read_text() * 2)

    with pytest.raises(ValueError):
        list(iter_librispeech(split=SPLIT))
    assert main(["benchmark", "--track", "asr", "--dataset", DATASET, "--dry-run"]) == 1


def test_interrupted_download_produces_normal_staging_error(split, monkeypatch):
    from http.client import IncompleteRead

    def interrupt(*args, **kwargs):
        raise IncompleteRead(b"", 100)

    monkeypatch.setattr(corpus, "urlopen", interrupt)
    with pytest.raises(corpus.STAGING_ERRORS):
        corpus.install_split(SPLIT)
    assert not corpus.split_directory(SPLIT).exists()


@pytest.mark.parametrize("flags", [[SPLIT], ["--subset", SPLIT], [f"--subset={SPLIT}"]])
def test_shell_installer_uses_the_verified_cache_from_another_directory(split, tmp_path, flags):
    script = ROOT / "scripts/download_librispeech.sh"
    result = subprocess.run(
        [str(script), *flags, "--archive", str(split)], cwd=tmp_path, text=True, capture_output=True
    )
    assert result.returncode == 0, result.stderr
    corpus.verify_split(SPLIT)
    (corpus.split_directory(SPLIT) / corpus.INDEX).unlink()
    assert subprocess.run([str(script), *flags], cwd=tmp_path, capture_output=True).returncode == 1
    assert (
        subprocess.run([str(script), "--subset"], cwd=tmp_path, capture_output=True).returncode == 2
    )


@pytest.mark.parametrize("defect", ["array", "split", "version", "count", "bytes"])
def test_malformed_archive_contract_cannot_start_installation(split, defect):
    manifest = corpus.fixture_root() / "datasets" / "asr" / DATASET / "manifest.json"
    data = json.loads(manifest.read_text(encoding="utf-8"))
    if defect == "array":
        data = []
    elif defect == "split":
        data["split"] = "train"
    elif defect == "version":
        data["schema_version"] = True
    elif defect == "count":
        data["meta"]["speaker_count"] = True
    else:
        data["download"]["size_bytes"] = float(split.stat().st_size)
    manifest.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="manifest"):
        corpus.install_split(SPLIT, archive=split)
    assert not corpus.split_directory(SPLIT).exists()
