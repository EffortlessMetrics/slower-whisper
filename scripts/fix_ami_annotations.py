#!/usr/bin/env python3
"""Fix AMI annotation files to use correct field names.

This script converts annotation files that use non-standard field names
(like 'reference_summary', 'reference_transcript') to the standard names
expected by the evaluation infrastructure ('summary', 'transcript').

Usage:
    # Fix all annotations in the AMI directory
    python scripts/fix_ami_annotations.py

    # Fix specific directory
    python scripts/fix_ami_annotations.py --annotations-dir /path/to/annotations

    # Dry run (show what would be changed without modifying files)
    python scripts/fix_ami_annotations.py --dry-run
"""

import argparse
import json
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from transcription._file_io import atomic_text
from transcription.benchmark.recordings import read_ami_annotation


def fix_annotation_file(path: Path, dry_run: bool = False) -> dict:
    """Rename only documented legacy keys and keep all other annotation data."""
    data, fixes = read_ami_annotation(path)
    if fixes and not dry_run:
        with atomic_text(path) as stream:
            json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
    return {"changed": bool(fixes), "fixes": fixes, "removed": []}


def main():
    parser = argparse.ArgumentParser(
        description="Fix AMI annotation field names to match evaluation expectations",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--annotations-dir",
        type=Path,
        help="Path to annotations directory (default: auto-detect from benchmarks cache)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be changed without modifying files",
    )

    args = parser.parse_args()

    # Determine annotations directory
    if args.annotations_dir:
        annotations_dir = args.annotations_dir
    else:
        # Auto-detect from benchmarks cache
        try:
            from transcription.benchmarks import get_benchmarks_root

            benchmarks_root = get_benchmarks_root()
            annotations_dir = benchmarks_root / "ami" / "annotations"
        except ImportError:
            print("Error: Could not auto-detect annotations directory.")
            print("Please specify --annotations-dir explicitly.")
            return 1

    if not annotations_dir.exists():
        print(f"Error: Annotations directory not found: {annotations_dir}")
        return 1

    print(f"Scanning annotations in: {annotations_dir}")
    if args.dry_run:
        print("DRY RUN MODE - no files will be modified\n")

    # Process all JSON files
    json_files = list(annotations_dir.glob("*.json"))
    if not json_files:
        print("No JSON files found.")
        return 0

    total_changed = 0
    failed = False
    for json_file in sorted(json_files):
        try:
            result = fix_annotation_file(json_file, dry_run=args.dry_run)
        except (ValueError, OSError) as exc:
            print(f"Could not convert {json_file.name} ({exc})", file=sys.stderr)
            failed = True
            continue

        if result["changed"]:
            total_changed += 1
            status = "WOULD FIX" if args.dry_run else "FIXED"
            print(f"{status}: {json_file.name}")
            for fix in result["fixes"]:
                print(f"  - {fix}")
            for removal in result["removed"]:
                print(f"  - Removed: {removal}")
        else:
            print(f"OK: {json_file.name}")

    print()
    if args.dry_run:
        print(f"Summary: {total_changed}/{len(json_files)} files would be modified")
        print("Run without --dry-run to apply changes.")
    else:
        print(f"Summary: {total_changed}/{len(json_files)} files modified")

    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
