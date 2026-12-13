"""Cache management for slower-whisper model downloads.

This module provides centralized control over where all heavy model weights
are downloaded and cached. By default, all models live under:

    $SLOWER_WHISPER_CACHE_ROOT (default: ~/.cache/slower-whisper)

This ensures:
1. One-time downloads of multi-GB models (Whisper, pyannote, emotion)
2. Reuse across virtualenvs and runs
3. Explicit control over cache location and cleanup

Environment variables respected:
- SLOWER_WHISPER_CACHE_ROOT: Root cache directory
- HF_HOME: Hugging Face cache (defaults to $ROOT/hf)
- TORCH_HOME: PyTorch cache (defaults to $ROOT/torch)
"""

from __future__ import annotations

import logging
import os
import stat
from collections.abc import Mapping, MutableMapping
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

ENRICHMENT_DATABASE = "measurements.sqlite3"
DEFAULT_ROOT = Path.home() / ".cache" / "slower-whisper"


@dataclass
class CachePaths:
    """Centralized cache paths for all slower-whisper models and artifacts.

    Attributes:
        root: Root cache directory for all slower-whisper data
        hf_home: Hugging Face hub cache (HF_HOME)
        torch_home: PyTorch cache (TORCH_HOME)
        whisper_root: Whisper model weights (faster-whisper download_root)
        emotion_root: Emotion recognition models (transformers cache_dir)
        diarization_root: Pyannote diarization models (pipeline cache_dir)
        samples_root: Sample datasets for testing (synthetic + mini datasets)
        benchmarks_root: Benchmark evaluation datasets (AMI, IEMOCAP, LibriCSS, etc.)
    """

    root: Path
    hf_home: Path
    torch_home: Path
    whisper_root: Path
    emotion_root: Path
    diarization_root: Path
    samples_root: Path
    benchmarks_root: Path

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> CachePaths:
        """Construct cache paths from environment variables.

        Args:
            env: Environment dict (defaults to os.environ)

        Returns:
            CachePaths with resolved paths
        """
        if env is None:
            env = os.environ
        root = Path(env.get("SLOWER_WHISPER_CACHE_ROOT", DEFAULT_ROOT)).expanduser()

        # Respect HF_HOME / TORCH_HOME if user set them explicitly
        hf_home = Path(env.get("HF_HOME", root / "hf")).expanduser()
        torch_home = Path(env.get("TORCH_HOME", root / "torch")).expanduser()

        # Model-specific subdirectories
        whisper_root = root / "whisper"
        emotion_root = root / "emotion"
        diarization_root = root / "diarization"

        # Dataset directories
        samples_root = root / "samples"
        benchmarks_root = root / "benchmarks"

        return cls(
            root=root,
            hf_home=hf_home,
            torch_home=torch_home,
            whisper_root=whisper_root,
            emotion_root=emotion_root,
            diarization_root=diarization_root,
            samples_root=samples_root,
            benchmarks_root=benchmarks_root,
        )

    @property
    def enrichment_root(self) -> Path:
        """Keep opt-in measurements separate from downloaded models and samples."""
        return self.root / "enrichment"

    def ensure_dirs(self) -> CachePaths:
        """Create all cache directories if they don't exist.

        Returns:
            Self for method chaining
        """
        for path in [
            self.root,
            self.hf_home,
            self.torch_home,
            self.whisper_root,
            self.emotion_root,
            self.diarization_root,
            self.samples_root,
            self.benchmarks_root,
        ]:
            path.mkdir(parents=True, exist_ok=True)
        return self


def hub_cache_path(paths: CachePaths) -> Path:
    """Locate Hub downloads independently of other files in HF_HOME."""
    return Path(os.environ.get("HF_HUB_CACHE") or paths.hf_home / "hub").expanduser()


def get_cache_size(path: Path) -> int:
    """Count regular files once per cache, ignoring snapshot links to blobs."""
    if path.is_symlink():
        return 0
    total = 0
    hardlinks: set[tuple[int, int]] = set()
    for folder, _, names in path.walk():
        for name in names:
            try:
                info = (folder / name).lstat()
            except OSError:
                # Downloads can move or disappear while a report is being built.
                continue
            if not stat.S_ISREG(info.st_mode):
                continue
            if info.st_nlink > 1:
                identity = (info.st_dev, info.st_ino)
                if identity in hardlinks:
                    continue
                hardlinks.add(identity)
            total += info.st_size
    return total


def configure_global_cache_env(
    env: MutableMapping[str, str] | None = None, *, create_dirs: bool = True
) -> CachePaths:
    """Set missing model cache defaults without overwriting caller settings.

    Package imports use ``create_dirs=False`` so inspecting metadata, help, or
    existing transcripts works with a read-only home. Explicit callers retain
    the directory-creation contract. Each mapping is configured independently.
    """
    if env is None:
        env = os.environ
    paths = CachePaths.from_env(env)
    if create_dirs:
        paths.ensure_dirs()
    env.setdefault("HF_HOME", str(paths.hf_home))
    env.setdefault("TORCH_HOME", str(paths.torch_home))
    env.setdefault("HF_HUB_CACHE", str(paths.hf_home / "hub"))
    return paths
