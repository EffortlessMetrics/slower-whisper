#!/usr/bin/env python3
"""Setup and download benchmark datasets for slower-whisper evaluation.

This script provides a unified interface for downloading, extracting, and
validating the standard benchmark datasets used for ASR and diarization
evaluation.

Supported Datasets:
- LibriSpeech (ASR): test-clean, dev-clean, test-other, dev-other
- AMI Meeting Corpus (Diarization): headset-mix recordings
- CALLHOME American English (Diarization): telephone conversations

Usage:
    # Show available datasets and their status
    python scripts/setup_benchmark_datasets.py status

    # Download and setup LibriSpeech test-clean
    python scripts/setup_benchmark_datasets.py setup librispeech-test-clean

    # Download all LibriSpeech splits
    python scripts/setup_benchmark_datasets.py setup --all-librispeech

    # Verify downloaded datasets
    python scripts/setup_benchmark_datasets.py verify librispeech-test-clean

    # Generate SHA256 hashes for manual downloads
    python scripts/setup_benchmark_datasets.py hash /path/to/file.tar.gz
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import benchmark_corpus as corpus

get_cache_dir = corpus.get_cache_dir
MANIFEST_DIR = corpus.fixture_root() / "datasets"
LIBRISPEECH_SPLITS = corpus.SPLITS

AMI_DEV_MEETINGS = [
    "ES2006a",
    "ES2006b",
    "ES2006c",
    "ES2006d",
    "ES2007a",
    "ES2007b",
    "ES2007c",
    "ES2007d",
    "ES2008a",
    "ES2008b",
    "ES2008c",
    "ES2008d",
    "ES2009a",
    "ES2009b",
    "ES2009c",
    "ES2009d",
    "IS1006a",
    "IS1006b",
    "IS1006c",
    "IS1006d",
]


@dataclass
class DatasetStatus:
    """Status information for a benchmark dataset."""

    id: str
    track: str
    available: bool
    path: Path | None
    sample_count: int | None
    size_on_disk_mb: float | None
    notes: str


# =============================================================================
# LibriSpeech
# =============================================================================


def setup_librispeech(split: str, force: bool = False, archive: Path | None = None) -> bool:
    try:
        corpus.install_split(split, force=force, archive=archive)
        return True
    except corpus.STAGING_ERRORS as exc:
        print(f"LibriSpeech installation failed. {exc}", file=sys.stderr)
        return False


def verify_librispeech(split: str) -> tuple[bool, list[str]]:
    try:
        corpus.verify_split(split)
        return True, []
    except corpus.STAGING_ERRORS as exc:
        return False, [str(exc)]


# =============================================================================
# AMI Setup
# =============================================================================


def check_ami_status() -> DatasetStatus:
    """Check the selected pairs rather than treating a directory as a usable dataset."""
    path = get_cache_dir() / "diarization" / "ami-headset"
    try:
        from transcription.benchmark.inventory import selected_samples
        from transcription.benchmark.recordings import ami_root

        path = ami_root(get_cache_dir())
        samples = selected_samples("diarization", "ami", "test")
        size_mb = sum(row.require_audio().stat().st_size for row in samples) / (1024 * 1024)
        return DatasetStatus(
            "ami-headset",
            "diarization",
            True,
            path,
            len(samples),
            size_mb,
            f"{len(samples)} local test recordings paired with speaker references",
        )
    except (ValueError, OSError, KeyError, TypeError, ImportError) as exc:
        return DatasetStatus("ami-headset", "diarization", False, path, 0, None, str(exc))


def _create_split(path: Path, ids: list[str]) -> bool:
    """Publish a complete file without replacing a concurrently created selection."""
    if path.exists():
        return False
    with TemporaryDirectory(dir=path.parent) as directory:
        staged = Path(directory) / path.name
        staged.write_text("\n".join(ids) + "\n", encoding="utf-8")
        try:
            path.hardlink_to(staged)
        except FileExistsError:
            return False
    return True


def setup_ami_rttm(force: bool = False) -> bool:
    """Prepare empty directories and missing split lists. Never rewrite a local selection."""
    root = get_cache_dir() / "diarization" / "ami-headset"
    try:
        manifest = corpus.fixture_root() / "datasets/diarization/ami-headset/manifest.json"
        data = json.loads(manifest.read_text(encoding="utf-8"))
        meetings = data["test_meetings"]
        if (
            not isinstance(meetings, list)
            or not meetings
            or len(set(meetings)) != len(meetings)
            or len(meetings) != data["meta"]["sample_count"]
            or not all(
                isinstance(key, str) and re.fullmatch("[A-Za-z0-9][A-Za-z0-9_.-]*", key)
                for key in meetings
            )
        ):
            raise ValueError("Invalid AMI test selection")
        for name in ("audio", "rttm", "splits"):
            (root / name).mkdir(parents=True, exist_ok=True)
        for split, ids in (("test", meetings), ("dev", AMI_DEV_MEETINGS)):
            path = root / "splits" / f"{split}.txt"
            if _create_split(path, ids):
                print(f"Created {path} ({len(ids)} meetings)")
            else:
                print(f"Kept existing split {path}")
    except corpus.STAGING_ERRORS as exc:
        print(f"Failed to prepare AMI layout. {exc}", file=sys.stderr)
        return False
    print(
        f"Prepared {root}. Stage licensed audio and RTTM files as described in docs/AMI_SETUP.md."
    )
    return True


def print_callhome_info():
    """Print information about CALLHOME dataset setup."""
    print(f"\n{'=' * 60}")
    print("CALLHOME American English")
    print("=" * 60)
    print()
    print("  CALLHOME is a telephone speech corpus from the Linguistic Data")
    print("  Consortium (LDC). It requires purchase or institutional membership.")
    print()
    print("  Why CALLHOME?")
    print("  - Standard 2-speaker diarization benchmark")
    print("  - Narrowband (8kHz) telephone audio")
    print("  - Casual conversational speech")
    print("  - Complements AMI's meeting recordings")
    print()
    print("  License: LDC User Agreement")
    print("  URL: https://catalog.ldc.upenn.edu/LDC97S42")
    print()
    print("  If your institution has LDC membership, contact your library")
    print("  or research computing department for access.")
    print()
    print("  After obtaining CALLHOME, stage it at:")
    print(f"    {get_cache_dir()}/diarization/callhome-english/")
    print()
    print("  Expected structure:")
    print("    callhome-english/")
    print("      audio/")
    print("        <call_id>.wav  (8kHz mono WAV)")
    print("      rttm/")
    print("        <call_id>.rttm")
    print("      splits/")
    print("        test.txt")


# =============================================================================
# Status Command
# =============================================================================


def cmd_status(args: argparse.Namespace) -> int:
    """Show status of all benchmark datasets."""
    cache_dir = get_cache_dir()

    print("\nBenchmark Dataset Status")
    print("=" * 70)
    print(f"Cache directory: {cache_dir}")
    print()

    # LibriSpeech
    print("LibriSpeech (ASR)")
    print("-" * 70)
    for split in LIBRISPEECH_SPLITS:
        info = corpus.manifest_for(split)["meta"]
        target_dir = corpus.split_directory(split)

        if target_dir.exists():
            flac_count = len(list(target_dir.rglob("*.flac")))
            status = f"Present ({flac_count} files, run verify to check contents)"
        else:
            status = "Not downloaded"

        print(
            f"  {split:<15} {info['total_duration_hours']:.1f}h  {info['sample_count']:>5} samples  {status}"
        )

    # AMI
    print()
    print("AMI Meeting Corpus (Diarization)")
    print("-" * 70)
    ami_status = check_ami_status()
    if ami_status.available:
        print(f"  ami-headset      {ami_status.notes}")
        if ami_status.size_on_disk_mb:
            print(f"                   Size: {ami_status.size_on_disk_mb:.1f} MB")
    else:
        print(f"  ami-headset      {ami_status.notes}")

    # CALLHOME
    print()
    print("CALLHOME American English (Diarization)")
    print("-" * 70)
    callhome_dir = cache_dir / "diarization" / "callhome-english"
    if callhome_dir.exists():
        audio_files = (
            list((callhome_dir / "audio").glob("*.wav"))
            if (callhome_dir / "audio").exists()
            else []
        )
        print(f"  callhome-english Found {len(audio_files)} audio files")
    else:
        print("  callhome-english Not downloaded (requires LDC license)")

    # Smoke datasets
    print()
    from scripts.fetch_datasets import load_all_manifests

    print("Smoke datasets")
    for dataset in load_all_manifests():
        if dataset.is_smoke:
            print(f"  {dataset.id} " + ("staged" if dataset.is_available else "missing files"))
    return 0


# =============================================================================
# Setup Command
# =============================================================================


def cmd_setup(args: argparse.Namespace) -> int:
    """Setup one or more benchmark datasets."""
    if args.archive and (
        args.all_librispeech or not (args.dataset or "").startswith("librispeech-")
    ):
        print("--archive requires one LibriSpeech split.", file=sys.stderr)
        return 1
    if args.all_librispeech:
        success = True
        for split in LIBRISPEECH_SPLITS:
            if not setup_librispeech(split, force=args.force):
                success = False
        return 0 if success else 1

    if args.dataset:
        dataset = args.dataset.lower()

        # LibriSpeech splits
        if dataset.startswith("librispeech-"):
            split = dataset.replace("librispeech-", "")
            return 0 if setup_librispeech(split, force=args.force, archive=args.archive) else 1

        # AMI
        if dataset in ("ami", "ami-headset"):
            return 0 if setup_ami_rttm(force=args.force) else 1

        # CALLHOME
        if dataset in ("callhome", "callhome-english"):
            print_callhome_info()
            return 0

        print(f"ERROR: Unknown dataset: {dataset}")
        print()
        print("Available datasets:")
        print("  LibriSpeech: librispeech-test-clean, librispeech-dev-clean,")
        print("               librispeech-test-other, librispeech-dev-other")
        print("  AMI:         ami-headset")
        print("  CALLHOME:    callhome-english (requires LDC license)")
        return 1

    print("ERROR: Specify --dataset or --all-librispeech")
    return 1


# =============================================================================
# Verify Command
# =============================================================================


def cmd_verify(args: argparse.Namespace) -> int:
    """Verify a benchmark dataset installation."""
    dataset = args.dataset.lower()

    if dataset == "ami":
        from transcription.benchmark.inventory import selected_samples
        from transcription.benchmark.recordings import ami_root

        root = ami_root(get_cache_dir())
        annotated = root.name == "ami" and not any((root / "rttm").glob("*.rttm"))
        track = args.track or ("semantic" if annotated else "diarization")
        try:
            selected = selected_samples(track, "ami", args.split or "test")
        except (OSError, KeyError, ValueError, TypeError) as exc:
            print(f"Invalid AMI {track} selection ({exc})", file=sys.stderr)
            return 1
        print(f"Verified {len(selected)} AMI recordings for {track}.")
        return 0
    if args.track or args.split:
        print("The --track and --split options apply to verify ami.", file=sys.stderr)
        return 1

    if dataset.startswith("librispeech-"):
        split = dataset.replace("librispeech-", "")
        if split not in LIBRISPEECH_SPLITS:
            print(f"ERROR: Unknown LibriSpeech split: {split}")
            return 1

        print(f"Verifying LibriSpeech {split}...")
        valid, errors = verify_librispeech(split)
        if valid:
            print("  PASSED")
            return 0
        else:
            print("  FAILED:")
            for err in errors:
                print(f"    - {err}")
            return 1

    from scripts.fetch_datasets import find_dataset, verify_dataset

    name = {"callhome": "callhome-english"}.get(dataset, dataset)
    info = find_dataset(name)
    if info:
        valid, errors = verify_dataset(info)
        print("Selection verified" if valid else "\n".join(errors))
        return 0 if valid else 1

    print(f"ERROR: Unknown dataset: {dataset}")
    return 1


# =============================================================================
# Hash Command
# =============================================================================


def cmd_hash(args: argparse.Namespace) -> int:
    """Calculate SHA256 hash of a file."""
    filepath = Path(args.file)
    if not filepath.exists():
        print(f"ERROR: File not found: {filepath}")
        return 1

    print(f"Calculating SHA256 hash of: {filepath}")
    hash_value = corpus.calculate_sha256(filepath)
    print(f"SHA256: {hash_value}")

    # Also show file size
    size_mb = filepath.stat().st_size / (1024 * 1024)
    print(f"Size: {size_mb:.2f} MB")

    return 0


# =============================================================================
# Main
# =============================================================================


def main() -> int:
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Setup and manage benchmark datasets for slower-whisper evaluation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  Show dataset status:
    python scripts/setup_benchmark_datasets.py status

  Download LibriSpeech test-clean:
    python scripts/setup_benchmark_datasets.py setup librispeech-test-clean

  Download all LibriSpeech splits:
    python scripts/setup_benchmark_datasets.py setup --all-librispeech

  Verify installation:
    python scripts/setup_benchmark_datasets.py verify librispeech-test-clean

  Calculate hash for manual download:
    python scripts/setup_benchmark_datasets.py hash /path/to/dataset.tar.gz

Environment:
  SLOWER_WHISPER_BENCHMARKS: Override default cache directory
""",
    )
    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    # status command
    subparsers.add_parser("status", help="Show status of all benchmark datasets")

    # setup command
    setup_parser = subparsers.add_parser("setup", help="Download and setup a dataset")
    setup_parser.add_argument(
        "--archive", type=Path, help="Verify and import an existing LibriSpeech tar.gz"
    )
    setup_parser.add_argument("dataset", nargs="?", help="Dataset ID to setup")
    setup_parser.add_argument(
        "--all-librispeech",
        action="store_true",
        help="Download all LibriSpeech splits",
    )
    setup_parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-download even if exists",
    )

    # verify command
    verify_parser = subparsers.add_parser("verify", help="Verify a dataset installation")
    verify_parser.add_argument("dataset", help="Dataset ID to verify")
    verify_parser.add_argument(
        "--track", choices=["semantic", "diarization", "streaming"], help="AMI task to verify"
    )
    verify_parser.add_argument(
        "--split", choices=["train", "dev", "test", "all"], help="AMI selection (default test)"
    )

    # hash command
    hash_parser = subparsers.add_parser("hash", help="Calculate SHA256 hash of a file")
    hash_parser.add_argument("file", help="File to hash")

    args = parser.parse_args()

    if args.command == "status":
        return cmd_status(args)
    elif args.command == "setup":
        return cmd_setup(args)
    elif args.command == "verify":
        return cmd_verify(args)
    elif args.command == "hash":
        return cmd_hash(args)
    else:
        parser.print_help()
        return 1


if __name__ == "__main__":
    sys.exit(main())
