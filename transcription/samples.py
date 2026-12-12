"""Sample dataset management for dogfooding and evaluation.

Use locally staged recordings for speech tests and deterministic tone fixtures
for checking audio paths without model downloads or an external account.

Sample datasets are cached under:
    $SLOWER_WHISPER_CACHE_ROOT/samples (default: ~/.cache/slower-whisper/samples)

Environment variables respected:
- SLOWER_WHISPER_CACHE_ROOT: Root cache directory
- SLOWER_WHISPER_SAMPLES: Override samples cache location
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import shlex
import shutil
import struct
import tarfile
import urllib.request
import wave
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal

from transcription.cache import CachePaths
from transcription.exceptions import SampleExistsError

logger = logging.getLogger(__name__)

SampleDatasetName = Literal[
    "mini_diarization",  # 2-speaker student/professor conversations (Kaggle)
    "ami_sample",  # AMI Meeting Corpus sample (future)
]


@dataclass
class SampleDataset:
    """Metadata for a sample dataset.

    Attributes:
        name: Unique dataset identifier
        description: Human-readable description
        url: Direct download URL (no auth required)
        sha256: Expected SHA256 hash for integrity check
        archive_format: Archive type ('zip' or 'tar.gz')
        test_files: List of test files to extract (relative to archive root)
        source_url: Original dataset homepage (for attribution)
        license: License type (e.g., "CC BY 4.0", "MIT")
    """

    name: str
    description: str
    url: str
    sha256: str
    archive_format: Literal["zip", "tar.gz"]
    test_files: list[str]
    source_url: str
    license: str


# Registry of available sample datasets
# Note: URLs must be direct downloads (no auth, no redirects requiring cookies)
SAMPLE_DATASETS: dict[SampleDatasetName, SampleDataset] = {
    # This dataset requires an authorized manual download from Kaggle.
    "mini_diarization": SampleDataset(
        name="mini_diarization",
        description="2-speaker student/professor conversations for diarization testing",
        url="",
        sha256="",
        archive_format="zip",
        test_files=["dataset/test/test.wav"],
        source_url="https://www.kaggle.com/datasets/wiradkp/mini-speech-diarization",
        license="CC BY 4.0 (Kaggle)",
    ),
    # Future: AMI Meeting Corpus sample
}


def get_samples_cache_dir() -> Path:
    """Get the samples cache directory.

    Returns:
        Path to samples cache directory
    """
    # Respect SLOWER_WHISPER_SAMPLES if set, otherwise use cache root
    if samples_override := os.environ.get("SLOWER_WHISPER_SAMPLES"):
        return Path(samples_override).expanduser()

    paths = CachePaths.from_env()
    return paths.root / "samples"


def verify_sha256(file_path: Path, expected_sha256: str) -> bool:
    """Verify file integrity using SHA256.

    Args:
        file_path: Path to file to verify
        expected_sha256: Expected SHA256 hex digest

    Returns:
        True if hash matches, False otherwise
    """
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        # Read in chunks to handle large files
        for chunk in iter(lambda: f.read(8192), b""):
            sha256.update(chunk)
    return sha256.hexdigest() == expected_sha256


def download_file(url: str, dest: Path, show_progress: bool = True) -> None:
    """Download a file from URL to dest with progress reporting.

    Args:
        url: Download URL
        dest: Destination file path
        show_progress: Show download progress (default: True)
    """
    dest.parent.mkdir(parents=True, exist_ok=True)

    def reporthook(block_num: int, block_size: int, total_size: int) -> None:
        if not show_progress or total_size <= 0:
            return
        downloaded = block_num * block_size
        percent = min(100, downloaded * 100 / total_size)
        mb_downloaded = downloaded / (1024 * 1024)
        mb_total = total_size / (1024 * 1024)
        logger.info(
            f"Downloading: {percent:5.1f}% ({mb_downloaded:6.1f}/{mb_total:6.1f} MB)",
            extra={"percent": percent, "mb_downloaded": mb_downloaded, "mb_total": mb_total},
        )
        if downloaded >= total_size:
            logger.info("Download completed")

    urllib.request.urlretrieve(url, dest, reporthook=reporthook)


def extract_archive(
    archive_path: Path,
    extract_to: Path,
    archive_format: Literal["zip", "tar.gz"],
    members: list[str] | None = None,
) -> None:
    """Extract archive to destination directory.

    Args:
        archive_path: Path to archive file
        extract_to: Destination directory
        archive_format: Archive type ('zip' or 'tar.gz')
        members: Specific members to extract (None = extract all)
    """
    extract_to.mkdir(parents=True, exist_ok=True)

    if archive_format == "zip":
        with zipfile.ZipFile(archive_path, "r") as zf:
            if members:
                zf.extractall(extract_to, members=members)
            else:
                zf.extractall(extract_to)
    elif archive_format == "tar.gz":
        with tarfile.open(archive_path, "r:gz") as tf:
            if members:
                # Filter members by name
                to_extract = [m for m in tf.getmembers() if m.name in members]
                tf.extractall(extract_to, members=to_extract, filter="data")
            else:
                tf.extractall(extract_to, filter="data")
    else:
        raise ValueError(f"Unsupported archive format: {archive_format}")


def download_sample_dataset(
    dataset_name: SampleDatasetName,
    cache_dir: Path | None = None,
    force_download: bool = False,
) -> Path:
    """Download and cache a sample dataset.

    Args:
        dataset_name: Name of dataset to download
        cache_dir: Override cache directory (default: auto-detect)
        force_download: Re-download even if cached (default: False)

    Returns:
        Path to extracted dataset directory

    Raises:
        ValueError: If dataset requires manual download (e.g., Kaggle auth)
        RuntimeError: If download or extraction fails
    """
    dataset = SAMPLE_DATASETS.get(dataset_name)
    if not dataset:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    cache_dir = cache_dir or get_samples_cache_dir()
    dataset_dir = cache_dir / dataset.name
    archive_path = cache_dir / f"{dataset.name}.{dataset.archive_format}"

    # Check if already downloaded and valid
    if not force_download:
        if dataset_dir.exists():
            # Verify test files exist
            all_exist = all((dataset_dir / f).is_file() for f in dataset.test_files)
            if all_exist:
                logger.info(
                    f"Dataset '{dataset.name}' already cached",
                    extra={"dataset": dataset.name, "path": str(dataset_dir)},
                )
                return dataset_dir

    if dataset.name == "mini_diarization":
        target = shlex.quote(str(dataset_dir.resolve()))
        raise ValueError(
            f"Dataset '{dataset.name}' requires manual download from {dataset.source_url}.\n"
            f"Place the extracted files under {dataset_dir}, or use the Kaggle CLI:\n"
            f"  kaggle datasets download -d wiradkp/mini-speech-diarization -p {target} --unzip\n"
            f"Then run slower-whisper samples download {dataset.name} to verify the files."
        )

    # Download if URL is provided
    if not dataset.url:
        raise ValueError(
            f"Dataset '{dataset.name}' has no direct download URL. "
            f"See {dataset.source_url} for manual download instructions."
        )

    logger.info(
        f"Starting download of '{dataset.name}'",
        extra={"dataset": dataset.name, "url": dataset.url},
    )
    download_file(dataset.url, archive_path)

    # Verify integrity
    if dataset.sha256:
        logger.info(
            "Verifying download integrity",
            extra={"dataset": dataset.name},
        )
        if not verify_sha256(archive_path, dataset.sha256):
            raise RuntimeError(
                f"Download integrity check failed for {dataset.name}. "
                f"Expected SHA256: {dataset.sha256}"
            )

    # Extract
    logger.info(
        "Extracting archive",
        extra={"dataset": dataset.name, "path": str(dataset_dir)},
    )
    extract_archive(archive_path, dataset_dir, dataset.archive_format, dataset.test_files)

    # Clean up archive to save space
    archive_path.unlink()

    logger.info(
        f"Dataset '{dataset.name}' ready",
        extra={"dataset": dataset.name, "path": str(dataset_dir)},
    )
    return dataset_dir


def list_sample_datasets() -> dict[str, dict[str, str]]:
    """List all available sample datasets with metadata.

    Returns:
        Dict mapping dataset name to metadata dict
    """
    return {
        name: {
            "description": ds.description,
            "source_url": ds.source_url,
            "license": ds.license,
            "test_files": ", ".join(ds.test_files),
        }
        for name, ds in SAMPLE_DATASETS.items()
    }


def get_sample_test_files(dataset_name: SampleDatasetName) -> list[Path]:
    """Get paths to test files for a sample dataset.

    Args:
        dataset_name: Name of dataset

    Returns:
        List of absolute paths to test files

    Raises:
        FileNotFoundError: If dataset not cached
    """
    dataset = SAMPLE_DATASETS.get(dataset_name)
    if not dataset:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    cache_dir = get_samples_cache_dir()
    dataset_dir = cache_dir / dataset.name

    if not dataset_dir.exists():
        raise FileNotFoundError(
            f"Dataset '{dataset_name}' not cached. "
            f"Run slower-whisper samples download {dataset_name} first."
        )

    test_files = [dataset_dir / f for f in dataset.test_files]

    # Verify all exist
    missing = [f for f in test_files if not f.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Test files missing for '{dataset_name}': {missing}. "
            f"Run slower-whisper samples download {dataset_name} for setup instructions."
        )

    return test_files


@contextmanager
def _staged_sample(destination: Path, overwrite: bool) -> Iterator[Path]:
    """Publish only a complete file. An unattended write cannot win a naming race."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not overwrite and os.path.lexists(destination):
        raise SampleExistsError(f"File already exists: {destination}", [destination])
    with NamedTemporaryFile(dir=destination.parent, prefix=".sample-", delete=False) as file:
        temporary = Path(file.name)
    try:
        yield temporary
        if overwrite:
            os.replace(temporary, destination)
        else:
            try:
                os.link(temporary, destination)
            except FileExistsError as exc:
                raise SampleExistsError(
                    f"File already exists: {destination}", [destination]
                ) from exc
    finally:
        temporary.unlink(missing_ok=True)


def copy_sample_to_project(
    dataset_name: SampleDatasetName, project_raw_audio_dir: Path, overwrite: bool = True
) -> list[Path]:
    """Copy sample dataset test files to a project's raw_audio directory.

    Args:
        dataset_name: Name of dataset
        project_raw_audio_dir: Path to project's raw_audio/ directory
        overwrite: Whether to overwrite existing files (default: True)

    Returns:
        List of paths to copied files in project directory

    Raises:
        SampleExistsError: If files exist and overwrite is False

    Example:
        >>> from pathlib import Path
        >>> copied = copy_sample_to_project("mini_diarization", Path("raw_audio"))
        >>> # Now can run: slower-whisper transcribe --enable-diarization
    """
    test_files = get_sample_test_files(dataset_name)
    project_raw_audio_dir.mkdir(parents=True, exist_ok=True)

    # Pre-calculate destinations and check for conflicts
    conflicts = []
    destinations = []

    for src in test_files:
        # Use dataset name prefix to avoid collisions
        dest_name = f"{dataset_name}_{src.name}"
        dest = project_raw_audio_dir / dest_name
        destinations.append((src, dest))

        if not overwrite and os.path.lexists(dest):
            conflicts.append(dest)

    if conflicts:
        raise SampleExistsError(
            f"Found {len(conflicts)} existing files that would be overwritten",
            existing_files=conflicts,
        )

    copied_files = []
    for src, dest in destinations:
        with _staged_sample(dest, overwrite) as temporary:
            shutil.copy(src, temporary)
        copied_files.append(dest)
        logger.info(
            "Copied sample file",
            extra={"dataset": dataset_name, "source": src.name, "destination": str(dest)},
        )

    return copied_files


def generate_synthetic_tones(output_path: Path, speakers: int, *, overwrite: bool = False) -> None:
    """Write two cycles of alternating tones as mono 16 kHz PCM, without speech."""
    if type(speakers) is not int or speakers not in (2, 3, 4):
        raise ValueError("Choose 2, 3 or 4 alternating tones")

    rate = 16_000
    frequencies = (120, 220, 320, 420)[:speakers]
    gap = bytes(2 * (rate // 5))

    def tone(frequency: int) -> bytes:
        # Integer frequencies repeat after one second. Reuse the whole block.
        step = math.tau * frequency / rate
        values = (round(3276.8 * math.sin(step * i)) for i in range(rate))
        return struct.pack(f"<{rate}h", *values)

    with _staged_sample(output_path, overwrite) as temporary:
        blocks = [tone(frequency) for frequency in frequencies]
        with wave.open(str(temporary), "wb") as stream:
            stream.setparams((1, 2, rate, 0, "NONE", "NONE"))
            for index, block in enumerate(blocks * 2):
                if index:
                    stream.writeframesraw(gap)
                for _ in range(3):
                    stream.writeframesraw(block)

    logger.info(
        "Generated alternating test tones",
        extra={"path": str(output_path), "sample_rate": rate, "frequencies": frequencies},
    )


def generate_synthetic_2speaker(output_path: Path) -> None:
    """Write the original two-tone sequence, preserving the library's overwrite behavior."""
    generate_synthetic_tones(output_path, 2, overwrite=True)
