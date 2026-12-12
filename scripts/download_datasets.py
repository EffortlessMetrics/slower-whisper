#!/usr/bin/env python3
"""Download and verify benchmark datasets.

This script downloads benchmark datasets based on their manifest files,
verifies SHA256 hashes, and stages them in the benchmark cache directory.

Usage:
    python scripts/download_datasets.py --dataset librispeech-test-clean
    python scripts/download_datasets.py --dataset librispeech-test-clean --verify
    python scripts/download_datasets.py --list
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import fetch_datasets as datasets

get_cache_dir = datasets.get_cache_dir


def load_manifest(dataset_id: str) -> tuple[dict[str, Any], Path] | None:
    info = datasets.find_dataset(dataset_id)
    return (info.manifest, info.manifest_path.parent) if info else None


def list_datasets() -> list[dict[str, Any]]:
    return [
        {
            "id": info.id,
            "track": info.track,
            "split": info.split,
            "description": info.description,
            "available": info.is_available,
            "download_required": info.requires_download,
            "sample_count": info.sample_count,
        }
        for info in datasets.load_all_manifests()
    ]


def download_dataset(dataset_id: str, force: bool = False, verify_only: bool = False) -> bool:
    info = datasets.find_dataset(dataset_id)
    if not info:
        print(f"Unknown dataset {dataset_id}", file=sys.stderr)
        return False
    if not verify_only:
        return datasets.fetch_dataset(info, force=force)
    valid, issues = datasets.verify_dataset(info)
    print("Verified" if valid else "\n".join(issues))
    return valid


def main() -> int:
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Download and verify benchmark datasets",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  List all datasets:
    python scripts/download_datasets.py --list

  Download a dataset:
    python scripts/download_datasets.py --dataset librispeech-test-clean

  Verify existing download:
    python scripts/download_datasets.py --dataset librispeech-test-clean --verify

  Force re-download:
    python scripts/download_datasets.py --dataset librispeech-test-clean --force
""",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List all available datasets",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        help="Dataset ID to download (e.g., librispeech-test-clean)",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Only verify existing download, don't download",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-download even if exists",
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        help="Override cache directory (default: ~/.cache/slower-whisper/benchmarks)",
    )

    args = parser.parse_args()

    # Set cache dir from args if provided
    if args.cache_dir:
        os.environ["SLOWER_WHISPER_BENCHMARKS"] = args.cache_dir

    if args.list:
        datasets = list_datasets()
        if not datasets:
            print("No datasets found")
            return 1

        print("\nAvailable benchmark datasets:")
        print("-" * 80)
        print(f"{'ID':<30} {'Track':<15} {'Split':<8} {'Status':<12} {'Samples'}")
        print("-" * 80)

        for ds in datasets:
            status = (
                "Available"
                if ds["available"]
                else ("Download" if ds["download_required"] else "Missing")
            )
            print(
                f"{ds['id']:<30} {ds['track']:<15} {ds['split']:<8} {status:<12} {ds['sample_count']}"
            )

        print("-" * 80)
        print(f"\nCache directory: {get_cache_dir()}")
        print("Set SLOWER_WHISPER_BENCHMARKS to override")
        return 0

    if args.dataset:
        success = download_dataset(args.dataset, force=args.force, verify_only=args.verify)
        return 0 if success else 1

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
