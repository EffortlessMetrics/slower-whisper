"""Shared, manifest-driven LibriSpeech staging. Requires only the Python standard library."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tarfile
import tempfile
import uuid
from http.client import HTTPException
from pathlib import Path
from typing import Any
from urllib.request import urlopen

SPLITS = ("test-clean", "test-other", "dev-clean", "dev-other")
INDEX = ".slower-whisper-index.json"
STAGING_ERRORS = (
    OSError,
    EOFError,
    HTTPException,
    ValueError,
    KeyError,
    TypeError,
    tarfile.TarError,
)


def get_cache_dir() -> Path:
    """Match transcription.benchmarks even when called before package installation."""
    override = os.getenv("SLOWER_WHISPER_BENCHMARKS")
    if override:
        return Path(override).expanduser()
    default = Path.home() / ".cache" / "slower-whisper"
    return Path(os.getenv("SLOWER_WHISPER_CACHE_ROOT") or default).expanduser() / "benchmarks"


def fixture_root() -> Path:
    default = Path(__file__).resolve().parents[1] / "benchmarks"
    return Path(os.getenv("SLOWER_WHISPER_BENCHMARK_FIXTURES") or default).expanduser()


def calculate_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def manifest_for(split: str) -> dict[str, Any]:
    if split not in SPLITS:
        raise ValueError("Unknown LibriSpeech evaluation split")
    dataset = f"librispeech-{split}"
    location = fixture_root() / "datasets" / "asr" / dataset / "manifest.json"
    manifest = json.loads(location.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError(f"Expected a manifest object in {location}")
    archive = manifest["download"]
    counts = (
        archive["size_bytes"],
        manifest["meta"]["sample_count"],
        manifest["meta"]["speaker_count"],
    )
    if (
        manifest["id"] != dataset
        or manifest["track"] != "asr"
        or manifest["split"] != split.partition("-")[0]
        or type(manifest["schema_version"]) is not int
        or manifest["schema_version"] != 1
        or archive["extraction_path"] != f"LibriSpeech/{split}"
        or not re.fullmatch("[0-9a-f]{64}", archive["sha256"])
        or any(type(n) is not int or n <= 0 for n in counts)
    ):
        raise ValueError(f"Inconsistent archive metadata in {location}")
    return manifest


def split_directory(split: str) -> Path:
    if split not in SPLITS:
        raise ValueError("Unknown LibriSpeech evaluation split")
    return get_cache_dir() / "librispeech" / "LibriSpeech" / split


def _index(directory: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    """Read every chapter. Missing, duplicated or unmatched utterances invalidate the split."""
    expected = manifest["meta"]
    references: set[Path] = set()
    speakers: set[str] = set()
    files = {}
    for path in sorted(directory.rglob("*.trans.txt")):
        speaker, chapter, filename = path.relative_to(directory).parts
        prefix = f"{speaker}-{chapter}"
        if filename != f"{prefix}.trans.txt" or not speaker.isdigit() or not chapter.isdigit():
            raise ValueError(f"Unexpected chapter location for {path.name}")
        speakers.add(speaker)
        files[path.relative_to(directory).as_posix()] = calculate_sha256(path)
        rows = path.read_text(encoding="utf-8").splitlines()
        if not rows:
            raise ValueError(f"No references in {filename}")
        for number, row in enumerate(rows, 1):
            fields = row.split(maxsplit=1)
            if len(fields) != 2 or not re.fullmatch(rf"{prefix}-[0-9]+", fields[0]):
                raise ValueError(f"Invalid reference at {filename} line {number}")
            audio = path.with_name(fields[0] + ".flac")
            if audio in references or not audio.is_file():
                raise ValueError(f"Missing or duplicate utterance {fields[0]}")
            references.add(audio)
            with audio.open("rb") as stream:
                if stream.read(4) != b"fLaC" or audio.stat().st_size <= 42:
                    raise ValueError(f"Missing FLAC data for {fields[0]}")
                stream.seek(0)
                files[audio.relative_to(directory).as_posix()] = hashlib.file_digest(
                    stream, "sha256"
                ).hexdigest()
    if references != set(directory.rglob("*.flac")):
        raise ValueError("Unpaired audio in the extracted split")
    if len(references) != expected["sample_count"] or len(speakers) != expected["speaker_count"]:
        raise ValueError(
            f"Expected {expected['sample_count']} recordings from {expected['speaker_count']} "
            f"speakers, found {len(references)} from {len(speakers)}"
        )
    return {
        "schema_version": 1,
        "dataset": manifest["id"],
        "archive_sha256": manifest["download"]["sha256"],
        "source": manifest["source"],
        "license": manifest["license"],
        "files": files,
    }


def verify_split(split: str) -> None:
    """Recheck both the complete selection and the hashes recorded after extraction."""
    directory = split_directory(split)
    if not directory.is_dir():
        raise FileNotFoundError(f"LibriSpeech {split} is absent from {directory}")
    current = _index(directory, manifest_for(split))
    if not (directory / INDEX).is_file():
        raise ValueError(
            "No verified extraction index. Import the original archive with --archive "
            "or run setup with --force to retain a backup and install a verified copy."
        )
    if current != json.loads((directory / INDEX).read_text(encoding="utf-8")):
        raise ValueError(f"LibriSpeech {split} differs from the verified extraction")


def _download(target: Path, remote: dict[str, Any], archive: Path | None) -> None:
    """Copy, count and hash in one pass. Only the checked private copy is extracted."""
    sha = hashlib.sha256()
    size = 0
    source = archive.open("rb") if archive else urlopen(remote["url"], timeout=90)
    with source, target.open("xb") as out:
        while chunk := source.read(1024 * 1024):
            size += len(chunk)
            if size > remote["size_bytes"]:
                raise ValueError("Archive exceeds the size in the manifest")
            sha.update(chunk)
            out.write(chunk)
    if size != remote["size_bytes"] or sha.hexdigest() != remote["sha256"]:
        raise ValueError(f"Archive size or SHA-256 mismatch ({size} bytes, {sha.hexdigest()})")


def install_split(split: str, *, force: bool = False, archive: Path | None = None) -> None:
    """Stage on the target filesystem. Preserve existing recordings until all checks pass."""
    manifest = manifest_for(split)
    directory = split_directory(split)
    if directory.exists() and not force:
        verify_split(split)
        print(f"Verified existing split at {directory}")
        return

    print(f"{manifest['source']['name']} ({manifest['license']['id']})")
    print(f"Source {archive or manifest['download']['url']}")
    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".staging-", dir=directory.parent) as temp:
        root = Path(temp)
        package = root / "source.tar.gz"
        _download(package, manifest["download"], archive)
        with tarfile.open(package, "r:gz") as tf:
            tf.extractall(root, filter="data")
        staged = root / manifest["download"]["extraction_path"]
        index = _index(staged, manifest)
        (staged / INDEX).write_text(json.dumps(index, sort_keys=True) + "\n", encoding="utf-8")

        backup = None
        if directory.exists():
            if not force:
                raise FileExistsError("Another process installed this split. Verify it first.")
            backup = directory.with_name(f".{split}-previous-{uuid.uuid4().hex}")
            directory.rename(backup)
        try:
            staged.rename(directory)
        except BaseException:
            if backup is not None:
                backup.rename(directory)
            raise
        if backup is not None:
            print(f"Previous copy retained at {backup}")
    print(f"Verified and installed {manifest['meta']['sample_count']} recordings at {directory}")
