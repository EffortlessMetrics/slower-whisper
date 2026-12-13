"""Inspect Hub snapshots without loading weights, creating paths or fetching files."""

import stat
from pathlib import Path

from .cache import CachePaths


def _present(path: Path) -> bool:
    try:
        info = path.stat()  # Follow the Hub's links to its blob store.
    except (FileNotFoundError, NotADirectoryError):
        return False
    return stat.S_ISREG(info.st_mode) and info.st_size > 0


def _repositories(root: Path, *requirements: tuple[str, ...]) -> list[str]:
    """Count a repository once if one revision contains every required file group."""
    result = []
    for repo in root.glob("models--*"):
        for snapshot in (repo / "snapshots").glob("*"):
            if all(any(_present(snapshot / name) for name in names) for names in requirements):
                result.append(repo.name)
                break
    return sorted(result)


def model_inventory(paths: CachePaths, hub: Path) -> dict[str, list[str] | int]:
    """Report the file sets used by the built-in ASR and emotion models.

    Generic Hub and diarization weights are informative only. They do not
    establish that a pipeline, a specific revision or its dependencies work.
    """
    weights = ("model.safetensors", "pytorch_model.bin", "model.bin")
    return {
        "whisper_models": _repositories(
            paths.whisper_root,
            ("model.bin",),
            ("config.json",),
            ("tokenizer.json",),
            ("vocabulary.txt", "vocabulary.json"),
        ),
        "emotion_models": _repositories(
            paths.emotion_root,
            ("model.safetensors",),
            ("config.json",),
            ("preprocessor_config.json",),
        ),
        "diarization_models_count": len(_repositories(paths.diarization_root, weights)),
        "hf_models_count": len(_repositories(hub, weights)),
    }
