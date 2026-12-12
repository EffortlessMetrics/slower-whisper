#!/usr/bin/env python3
"""Fetch and manage benchmark datasets using manifest infrastructure.

This script provides a unified interface for downloading, verifying, and
managing benchmark datasets based on their manifest files.

Features:
- Download datasets by name from manifest
- Verify checksums for integrity
- Show licensing information
- Support partial downloads (smoke vs full)
- Validate manifests against schema

Usage:
    # List all available datasets
    python scripts/fetch_datasets.py list

    # Fetch smoke datasets only (for CI)
    python scripts/fetch_datasets.py fetch --smoke

    # Fetch a specific dataset
    python scripts/fetch_datasets.py fetch --dataset librispeech-test-clean

    # Verify dataset integrity
    python scripts/fetch_datasets.py verify --dataset asr-smoke

    # Show dataset license info
    python scripts/fetch_datasets.py license --dataset commonvoice_en_smoke

    # Validate manifest schema
    python scripts/fetch_datasets.py validate
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import benchmark_corpus as corpus

MANIFEST_DIR = corpus.fixture_root() / "datasets"
SCHEMA_PATH = corpus.fixture_root() / "manifest_schema.json"
get_cache_dir = corpus.get_cache_dir
calculate_sha256 = corpus.calculate_sha256


def _split(dataset: str) -> str | None:
    return dataset.removeprefix("librispeech-") if dataset.startswith("librispeech-") else None


def _staged(dataset: str, track: str, path: Path, manifest: dict[str, Any]) -> bool:
    if split := _split(dataset):
        return (corpus.split_directory(split) / corpus.INDEX).is_file()
    if samples := manifest.get("samples"):
        return all(
            sample.get("audio")
            and (path / sample["audio"]).is_file()
            and (not sample.get("reference_rttm") or (path / sample["reference_rttm"]).is_file())
            for sample in samples
        )
    if dataset in ("iemocap", "libricss", "commonvoice_en_smoke"):
        root = get_cache_dir() / dataset
    elif dataset == "ami-headset":
        root = get_cache_dir() / "ami"
    else:
        root = get_cache_dir() / track / dataset
    return root.is_dir() and any(
        file.suffix in {".flac", ".wav", ".mp3"} for file in root.rglob("*")
    )


@dataclass
class DatasetInfo:
    """Information about a benchmark dataset."""

    id: str
    track: str
    split: str
    description: str
    manifest_path: Path
    manifest: dict[str, Any]
    is_smoke: bool
    is_available: bool
    requires_download: bool
    license_id: str
    license_name: str
    sample_count: int


# ============================================================================
# Manifest Loading
# ============================================================================


def load_all_manifests() -> list[DatasetInfo]:
    """Load all dataset manifests from the manifest directory.

    Returns:
        List of DatasetInfo objects for all discovered manifests
    """
    datasets = []
    for track_dir in sorted(MANIFEST_DIR.iterdir()):
        if not track_dir.is_dir() or track_dir.name.startswith("."):
            continue

        track = track_dir.name

        for dataset_dir in sorted(track_dir.iterdir()):
            if not dataset_dir.is_dir():
                continue

            manifest_path = dataset_dir / "manifest.json"
            if not manifest_path.exists():
                continue

            try:
                with open(manifest_path) as f:
                    manifest = json.load(f)
            except json.JSONDecodeError as e:
                print(f"Warning: Invalid JSON in {manifest_path}: {e}", file=sys.stderr)
                continue

            dataset_id = manifest.get("id", dataset_dir.name)
            split = manifest.get("split", "unknown")
            is_smoke = split == "smoke"

            is_available = _staged(dataset_id, track, manifest_path.parent, manifest)
            download_info = manifest.get("download")
            requires_download = download_info is not None and download_info != {}

            license_info = manifest.get("license", {})
            meta = manifest.get("meta", {})

            datasets.append(
                DatasetInfo(
                    id=dataset_id,
                    track=track,
                    split=split,
                    description=manifest.get("description", ""),
                    manifest_path=manifest_path,
                    manifest=manifest,
                    is_smoke=is_smoke,
                    is_available=is_available,
                    requires_download=requires_download,
                    license_id=license_info.get("id", "Unknown"),
                    license_name=license_info.get("name", "Unknown License"),
                    sample_count=meta.get("sample_count", 0),
                )
            )

    return datasets


def find_dataset(dataset_id: str) -> DatasetInfo | None:
    """Find a dataset by ID.

    Args:
        dataset_id: Dataset identifier

    Returns:
        DatasetInfo if found, None otherwise
    """
    for dataset in load_all_manifests():
        if dataset.id == dataset_id:
            return dataset
    return None


# ============================================================================
# Verification
# ============================================================================


def verify_file(filepath: Path, expected_hash: str) -> bool:
    """Verify a file's SHA256 hash."""
    if not filepath.exists():
        return False
    actual_hash = calculate_sha256(filepath)
    return actual_hash.lower() == expected_hash.lower()


def verify_dataset(dataset: DatasetInfo) -> tuple[bool, list[str]]:
    """Verify a dataset's integrity.

    Args:
        dataset: Dataset to verify

    Returns:
        Tuple of (all_valid, list of error messages)
    """
    errors = []
    samples = dataset.manifest.get("samples", [])

    if split := _split(dataset.id):
        try:
            corpus.verify_split(split)
            return True, []
        except corpus.STAGING_ERRORS as exc:
            return False, [str(exc)]

    if not samples:
        return False, [
            "No committed references. Check the staged selection with the benchmark CLI."
        ]

    # Verify each sample
    verified_count = 0
    for sample in samples:
        sample_id = sample.get("id", "unknown")

        # Verify audio file
        audio_path = sample.get("audio")
        if audio_path:
            full_path = (dataset.manifest_path.parent / audio_path).resolve()
            if not full_path.exists():
                # Try cache dir for downloaded datasets
                cache_path = get_cache_dir() / dataset.track / dataset.id / Path(audio_path).name
                if cache_path.exists():
                    full_path = cache_path
                else:
                    errors.append(f"Sample {sample_id}: Audio not found: {audio_path}")
                    continue

            # Verify hash if provided
            audio_hash = sample.get("sha256") or sample.get("audio_sha256")
            if audio_hash:
                if not verify_file(full_path, audio_hash):
                    actual = calculate_sha256(full_path)
                    errors.append(
                        f"Sample {sample_id}: Hash mismatch. "
                        f"Expected: {audio_hash[:16]}..., Got: {actual[:16]}..."
                    )
                    continue

        # Verify RTTM file (diarization)
        rttm_path = sample.get("reference_rttm")
        if rttm_path:
            full_path = (dataset.manifest_path.parent / rttm_path).resolve()
            if not full_path.exists():
                cache_path = get_cache_dir() / dataset.track / dataset.id / Path(rttm_path).name
                if cache_path.exists():
                    full_path = cache_path
                else:
                    errors.append(f"Sample {sample_id}: RTTM not found: {rttm_path}")
                    continue

            rttm_hash = sample.get("rttm_sha256")
            if rttm_hash and not verify_file(full_path, rttm_hash):
                errors.append(f"Sample {sample_id}: RTTM hash mismatch")
                continue

        verified_count += 1

    if errors:
        print(f"  Verified {verified_count}/{len(samples)} samples")

    return len(errors) == 0, errors


# ============================================================================
# Download
# ============================================================================


def fetch_dataset(dataset: DatasetInfo, force: bool = False) -> bool:
    """Use the same verified archive path for all download entry points."""
    if split := _split(dataset.id):
        try:
            corpus.install_split(split, force=force)
            return True
        except corpus.STAGING_ERRORS as exc:
            print(f"Installation failed. {exc}", file=sys.stderr)
            return False
    if dataset.is_smoke and not dataset.requires_download:
        valid, errors = verify_dataset(dataset)
        print(f"{dataset.id} " + ("verified" if valid else ", ".join(errors)))
        return valid
    instructions = dataset.manifest.get("download") or {}
    print(f"{dataset.id} requires separate staging under {dataset.license_id}.")
    for key in ("instructions_url", "notes"):
        if value := instructions.get(key):
            print(value)
    return False


def validate_manifests() -> tuple[int, int]:
    """Validate all manifests against the JSON schema.

    Returns:
        Tuple of (valid_count, error_count)
    """
    try:
        import jsonschema
    except ImportError:
        print("Install jsonschema or run uv run --locked python scripts/fetch_datasets.py validate")
        return 0, 1

    try:
        schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
        jsonschema.Draft7Validator.check_schema(schema)
    except (ValueError, OSError, jsonschema.SchemaError) as error:
        print(f"Invalid or missing schema ({type(error).__name__})")
        return 0, 1

    valid = errors = 0
    seen = set()
    for path in sorted(MANIFEST_DIR.glob("*/*/manifest.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            jsonschema.validate(data, schema)
            if data["id"] in seen or path.parent.parent.name != data["track"]:
                raise ValueError("Track mismatch or duplicate dataset identifier")
            seen.add(data["id"])
            if split := _split(data["id"]):
                corpus.manifest_for(split)
            print(f"  [OK] {data['id']}")
            valid += 1
        except (ValueError, OSError, TypeError, KeyError, jsonschema.ValidationError) as exc:
            print(f"  [FAIL] {path} ({type(exc).__name__})")
            errors += 1

    return valid, errors if valid or errors else 1


# ============================================================================
# CLI Commands
# ============================================================================


def cmd_list(args: argparse.Namespace) -> int:
    """List all available datasets."""
    datasets = load_all_manifests()

    if not datasets:
        print("No datasets found")
        return 1

    print("\nBenchmark Datasets")
    print("=" * 90)
    print(f"{'ID':<30} {'Track':<15} {'Split':<8} {'Status':<12} {'License':<10} Samples")
    print("-" * 90)

    for ds in datasets:
        if args.smoke_only and not ds.is_smoke:
            continue
        if args.track and ds.track != args.track:
            continue

        if ds.is_available:
            status = "Staged"
        elif ds.is_smoke and not ds.requires_download:
            status = "Missing"
        elif ds.requires_download:
            status = "Download"
        else:
            status = "Manual"

        print(
            f"{ds.id:<30} {ds.track:<15} {ds.split:<8} {status:<12} {ds.license_id:<10} {ds.sample_count}"
        )

    print("-" * 90)
    print(f"\nCache directory: {get_cache_dir()}")
    print("Set SLOWER_WHISPER_BENCHMARKS to override")

    return 0


def cmd_fetch(args: argparse.Namespace) -> int:
    """Fetch datasets."""
    datasets = load_all_manifests()

    if args.dataset:
        # Fetch specific dataset
        dataset = find_dataset(args.dataset)
        if not dataset:
            print(f"ERROR: Dataset '{args.dataset}' not found")
            print("Use 'list' command to see available datasets")
            return 1
        success = fetch_dataset(dataset, force=args.force)
        return 0 if success else 1

    if args.smoke:
        # Fetch all smoke datasets
        smoke_datasets = [ds for ds in datasets if ds.is_smoke and not ds.requires_download]
        if not smoke_datasets:
            print("No smoke datasets found")
            return 1

        print(f"Fetching {len(smoke_datasets)} smoke dataset(s)...")
        all_success = True
        for dataset in smoke_datasets:
            if not fetch_dataset(dataset, force=args.force):
                all_success = False

        return 0 if all_success else 1

    if args.track:
        # Fetch all datasets for a track
        track_datasets = [ds for ds in datasets if ds.track == args.track]
        if not track_datasets:
            print(f"No datasets found for track '{args.track}'")
            return 1

        print(f"Fetching {len(track_datasets)} dataset(s) for track '{args.track}'...")
        all_success = True
        for dataset in track_datasets:
            if not fetch_dataset(dataset, force=args.force):
                all_success = False

        return 0 if all_success else 1

    print("Specify --dataset, --smoke, or --track")
    return 1


def cmd_verify(args: argparse.Namespace) -> int:
    """Verify dataset integrity."""
    if args.dataset:
        dataset = find_dataset(args.dataset)
        if not dataset:
            print(f"ERROR: Dataset '{args.dataset}' not found")
            return 1

        print(f"Verifying: {dataset.id}")
        valid, errors = verify_dataset(dataset)
        if valid:
            print("Verification: PASSED")
            return 0
        else:
            print("Verification: FAILED")
            for err in errors:
                print(f"  - {err}")
            return 1

    # Verify all available datasets
    datasets = load_all_manifests()
    available = [ds for ds in datasets if ds.is_available]

    if not available:
        print("No datasets available to verify")
        return 1

    print(f"Verifying {len(available)} dataset(s)...")
    all_valid = True

    for dataset in available:
        print(f"\n{dataset.id}:")
        valid, errors = verify_dataset(dataset)
        if valid:
            print("  PASSED")
        else:
            print("  FAILED")
            for err in errors:
                print(f"    - {err}")
            all_valid = False

    return 0 if all_valid else 1


def cmd_license(args: argparse.Namespace) -> int:
    """Show license information."""
    if args.dataset:
        dataset = find_dataset(args.dataset)
        if not dataset:
            print(f"ERROR: Dataset '{args.dataset}' not found")
            return 1
        datasets = [dataset]
    else:
        datasets = load_all_manifests()

    print("\nDataset Licenses")
    print("=" * 80)

    for ds in datasets:
        license_info = ds.manifest.get("license", {})
        print(f"\n{ds.id}")
        print(f"  License: {license_info.get('name', 'Unknown')} ({license_info.get('id', '?')})")
        if url := license_info.get("url"):
            print(f"  URL: {url}")
        if notes := license_info.get("notes"):
            print(f"  Notes: {notes}")

        source = ds.manifest.get("source", {})
        if citation := source.get("citation"):
            print(f"  Citation: {citation}")

    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    """Validate manifest schemas."""
    print("Validating manifests against schema...")
    print(f"Schema: {SCHEMA_PATH}")
    print()

    valid, errors = validate_manifests()

    print()
    print(f"Results: {valid} valid, {errors} errors")

    return 0 if errors == 0 else 1


def cmd_status(args: argparse.Namespace) -> int:
    """Show overall status of benchmark infrastructure."""
    datasets = load_all_manifests()

    smoke_datasets = [ds for ds in datasets if ds.is_smoke]
    full_datasets = [ds for ds in datasets if not ds.is_smoke]
    available = [ds for ds in datasets if ds.is_available]

    print("\nBenchmark Infrastructure Status")
    print("=" * 60)
    print(f"Cache directory: {get_cache_dir()}")
    print(f"Manifest directory: {MANIFEST_DIR}")
    print()
    print(f"Total datasets: {len(datasets)}")
    print(f"  Smoke datasets: {len(smoke_datasets)}")
    print(f"  Full datasets: {len(full_datasets)}")
    print(f"  Available: {len(available)}")
    print()

    # By track
    tracks = {}
    for ds in datasets:
        if ds.track not in tracks:
            tracks[ds.track] = {"total": 0, "available": 0, "smoke": 0}
        tracks[ds.track]["total"] += 1
        if ds.is_available:
            tracks[ds.track]["available"] += 1
        if ds.is_smoke:
            tracks[ds.track]["smoke"] += 1

    print("By Track:")
    for track, counts in sorted(tracks.items()):
        print(
            f"  {track}: {counts['available']}/{counts['total']} available ({counts['smoke']} smoke)"
        )

    return 0


# ============================================================================
# Main
# ============================================================================


def main() -> int:
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Fetch and manage benchmark datasets using manifest infrastructure",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    # list command
    list_parser = subparsers.add_parser("list", help="List available datasets")
    list_parser.add_argument("--smoke-only", action="store_true", help="Show only smoke datasets")
    list_parser.add_argument("--track", type=str, help="Filter by track")

    # fetch command
    fetch_parser = subparsers.add_parser("fetch", help="Fetch datasets")
    fetch_parser.add_argument("--dataset", type=str, help="Specific dataset ID to fetch")
    fetch_parser.add_argument("--smoke", action="store_true", help="Fetch all smoke datasets")
    fetch_parser.add_argument("--track", type=str, help="Fetch all datasets for a track")
    fetch_parser.add_argument("--force", action="store_true", help="Force re-download")

    # verify command
    verify_parser = subparsers.add_parser("verify", help="Verify dataset integrity")
    verify_parser.add_argument("--dataset", type=str, help="Specific dataset to verify")

    # license command
    license_parser = subparsers.add_parser("license", help="Show license information")
    license_parser.add_argument("--dataset", type=str, help="Specific dataset")

    # validate command
    subparsers.add_parser("validate", help="Validate manifest schemas")

    # status command
    subparsers.add_parser("status", help="Show infrastructure status")

    args = parser.parse_args()

    if args.command == "list":
        return cmd_list(args)
    elif args.command == "fetch":
        return cmd_fetch(args)
    elif args.command == "verify":
        return cmd_verify(args)
    elif args.command == "license":
        return cmd_license(args)
    elif args.command == "validate":
        return cmd_validate(args)
    elif args.command == "status":
        return cmd_status(args)
    else:
        parser.print_help()
        return 1


if __name__ == "__main__":
    sys.exit(main())
