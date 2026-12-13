"""Prepare a verified, offline faster-whisper base snapshot in the CI cache."""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory

REPO_ID = "Systran/faster-whisper-base"
MANIFEST = Path(__file__).with_name("benchmark-model.sha256")


def read_manifest(path: Path) -> tuple[str, dict[str, str]]:
    """Read the public source revision and four sha256sum-compatible entries."""
    source, _, entries = path.read_text(encoding="ascii").partition("\n")
    prefix = f"# https://huggingface.co/{REPO_ID}/tree/"
    revision = source.removeprefix(prefix)
    if not source.startswith(prefix) or not re.fullmatch(r"[a-f0-9]{40}", revision):
        raise ValueError("Expected a pinned public benchmark model revision")

    hashes: dict[str, str] = {}
    for line in entries.splitlines():
        match = re.fullmatch(r"([a-f0-9]{64})  ([a-z.]+)", line)
        if not match or match[2] in hashes:
            raise ValueError("Invalid or duplicate benchmark digest")
        hashes[match[2]] = match[1]
    if hashes.keys() != {"config.json", "model.bin", "tokenizer.json", "vocabulary.txt"}:
        raise ValueError("Unexpected benchmark manifest contents")
    return revision, hashes


REVISION, SHA256 = read_manifest(MANIFEST)


def _fetch(filename: str, directory: Path) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(
        hf_hub_download(
            repo_id=REPO_ID,
            filename=filename,
            revision=REVISION,
            local_dir=directory,
            token=False,
        )
    )


def _matches(path: Path, digest: str) -> bool:
    if path.is_symlink() or not path.is_file():
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == digest


def prepare(root: Path) -> int:
    """Verify each restored file and fetch only missing or damaged inputs."""
    repo = root / "whisper" / ("models--" + REPO_ID.replace("/", "--"))
    snapshot = repo / "snapshots" / REVISION
    snapshot.mkdir(parents=True, exist_ok=True)
    if {path.name for path in snapshot.iterdir()} - SHA256.keys():
        raise ValueError("Unexpected file in the benchmark snapshot")

    fetched = 0
    with TemporaryDirectory(dir=repo) as staging:
        for name, digest in SHA256.items():
            target = snapshot / name
            if _matches(target, digest):
                continue
            candidate = _fetch(name, Path(staging))
            if not _matches(candidate, digest):
                raise ValueError(f"SHA-256 mismatch for benchmark input {name}")
            candidate.replace(target)
            fetched += 1

        # faster-whisper asks the Hub for the default revision of 'base'.
        # Resolve that request locally only after the entire snapshot verifies.
        ref = repo / "refs" / "main"
        ref.parent.mkdir(exist_ok=True)
        pending = Path(staging) / "revision"
        pending.write_text(REVISION, encoding="ascii")
        pending.replace(ref)

    print(f"Verified {len(SHA256)} files for {REPO_ID} at {REVISION} ({fetched} downloaded)")
    return fetched


if __name__ == "__main__":
    prepare(Path(os.environ["SLOWER_WHISPER_CACHE_ROOT"]))
