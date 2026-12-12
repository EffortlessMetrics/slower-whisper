"""Pin the exact emotion inputs used by the optional segment cache."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


@dataclass(frozen=True, slots=True)
class Checkpoint:
    name: str
    revision: str | None
    fingerprint: str


@dataclass(frozen=True, slots=True)
class EmotionSources:
    device: str
    dimensional: Checkpoint | None
    categorical: Checkpoint | None


@lru_cache(maxsize=64)
def _file_digest(path: Path, identity: tuple[int, ...]) -> bytes:
    """Stream large local weights once per file identity and modification."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").digest()


def _local_identity(directory: Path) -> str:
    # Transformers reads the preprocessing and model config, the optional shard
    # index and the safetensors weights. Ignore unrelated files in the directory.
    weights = sorted(directory.glob("*.safetensors"))
    if not weights:
        raise ValueError("No local safetensors checkpoint to identify")
    files = [directory / "config.json", directory / "preprocessor_config.json"]
    files.extend(sorted(directory.glob("*.safetensors.index.json")))
    hasher = hashlib.sha256()
    for file in [*files, *weights]:
        info = file.stat()
        identity = info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns
        hasher.update(file.name.encode("utf-8") + b"\0")
        hasher.update(_file_digest(file, identity))
    return hasher.hexdigest()


def identify_checkpoint(name: str, cache_dir: Path) -> Checkpoint:
    """Use the installed Hub snapshot, resolving only config on a cold model cache."""
    directory = Path(name)
    if directory.is_dir():
        resolved = directory.resolve()
        return Checkpoint(str(resolved), None, _local_identity(resolved))

    from huggingface_hub import hf_hub_download, try_to_load_from_cache

    config = try_to_load_from_cache(name, "config.json", cache_dir=cache_dir)
    if not isinstance(config, str):
        config = hf_hub_download(name, "config.json", cache_dir=cache_dir)
    # The Hub cache stores snapshots/<commit>/config.json. Do not resolve the
    # symlink to the content-addressed blob, whose name is a different digest.
    revision = Path(config).parent.name
    if not re.fullmatch("[a-f0-9]{40}", revision):
        raise ValueError("Unable to identify an immutable model revision")
    return Checkpoint(name, revision, revision)
