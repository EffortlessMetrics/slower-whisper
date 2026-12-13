"""Prepare a verified, offline faster-whisper base snapshot in the CI cache."""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory

REPO_ID = "Systran/faster-whisper-base"
MANIFEST = Path(__file__).with_name("benchmark-model.sha256")
ASR_FILES = frozenset({"config.json", "model.bin", "tokenizer.json", "vocabulary.txt"})


def read_manifest(
    path: Path, repo_id: str = REPO_ID, files: frozenset[str] = ASR_FILES
) -> tuple[str, dict[str, str]]:
    """Read an immutable Hub source and exactly the expected sha256sum entries."""
    source, _, entries = path.read_text(encoding="ascii").partition("\n")
    prefix = f"# https://huggingface.co/{repo_id}/tree/"
    revision = source.removeprefix(prefix)
    if not source.startswith(prefix) or not re.fullmatch(r"[a-f0-9]{40}", revision):
        raise ValueError("Expected a pinned public benchmark model revision")

    hashes: dict[str, str] = {}
    for line in entries.splitlines():
        match = re.fullmatch(r"([a-f0-9]{64})  (.+)", line)
        if (
            not match
            or match[2] in hashes
            or not all(
                re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", part) for part in match[2].split("/")
            )
        ):
            raise ValueError("Invalid or duplicate benchmark digest")
        hashes[match[2]] = match[1]
    if hashes.keys() != files:
        raise ValueError("Unexpected benchmark manifest contents")
    return revision, hashes


REVISION, SHA256 = read_manifest(MANIFEST)


def _fetch(repo_id: str, revision: str, filename: str, directory: Path) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(
        hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            revision=revision,
            local_dir=directory,
            token=False,
        )
    )


def _matches(path: Path, digest: str) -> bool:
    if path.is_symlink() or not path.is_file():
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == digest


def prepare_snapshot(cache: Path, repo_id: str, revision: str, hashes: dict[str, str]) -> int:
    """Verify each restored file and fetch only missing or damaged inputs."""
    repo = cache / ("models--" + repo_id.replace("/", "--"))
    snapshot = repo / "snapshots" / revision
    snapshot.mkdir(parents=True, exist_ok=True)
    # Encoders can have nested modules, such as MiniLM's pooling configuration.
    directories = {parent for name in hashes for parent in Path(name).parents}
    for path in snapshot.rglob("*"):
        relative = path.relative_to(snapshot)
        if relative in directories and path.is_dir() and not path.is_symlink():
            continue
        if relative.as_posix() not in hashes or path.is_dir():
            raise ValueError(f"Unexpected file in the snapshot for {repo_id}")

    fetched = 0
    with TemporaryDirectory(dir=repo) as staging:
        for name, digest in hashes.items():
            target = snapshot / name
            if _matches(target, digest):
                continue
            candidate = _fetch(repo_id, revision, name, Path(staging))
            if not _matches(candidate, digest):
                raise ValueError(f"SHA-256 mismatch for {repo_id} input {name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            candidate.replace(target)
            fetched += 1

        # Resolve the Hub's default revision only after every file verifies.
        ref = repo / "refs" / "main"
        ref.parent.mkdir(exist_ok=True)
        pending = Path(staging) / "revision"
        pending.write_text(revision, encoding="ascii")
        pending.replace(ref)

    print(f"Verified {len(hashes)} files for {repo_id} at {revision} ({fetched} downloaded)")
    return fetched


def prepare(root: Path) -> int:
    """Prepare the base ASR checkpoint used for benchmark comparisons."""
    return prepare_snapshot(root / "whisper", REPO_ID, REVISION, SHA256)


if __name__ == "__main__":
    prepare(Path(os.environ["SLOWER_WHISPER_CACHE_ROOT"]))
