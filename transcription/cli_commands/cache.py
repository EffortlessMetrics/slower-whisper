"""Inspection and explicit removal of local caches."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from ..color_utils import Colors
from .shared import format_size, get_cache_size

CACHE_NAMES = ("whisper", "emotion", "diarization", "hf", "torch", "samples", "enrichment")


def _clear_measurements(root: Path) -> None:
    from ..cache import ENRICHMENT_DATABASE

    if root.is_symlink():
        raise ValueError("Refusing to clear a linked enrichment directory")
    # This directory may predate the optional cache. Leave unrelated files alone.
    for suffix in ("", "-shm", "-wal", "-journal"):
        (root / (ENRICHMENT_DATABASE + suffix)).unlink(missing_ok=True)
    if not any(root.iterdir()):
        root.rmdir()


def handle_cache_command(args: argparse.Namespace) -> int:
    from ..cache import CachePaths
    from ..samples import get_samples_cache_dir

    paths = CachePaths.from_env()
    locations = {
        "hf": ("HF_HOME", paths.hf_home),
        "torch": ("TORCH_HOME", paths.torch_home),
        "whisper": ("Whisper", paths.whisper_root),
        "emotion": ("Emotion", paths.emotion_root),
        "diarization": ("Diarization", paths.diarization_root),
        "samples": ("Samples", get_samples_cache_dir()),
        "enrichment": ("Enrichment", paths.enrichment_root),
    }
    if args.show:
        print("slower-whisper cache locations:")
        print(f"  Root:         {paths.root}")
        total = 0
        for label, path in locations.values():
            size = get_cache_size(path)
            total += size
            print(f"  {label + ':':<14}{path} ({format_size(size)})")
        print(f"\n  Total:        {format_size(total)}")
        return 0

    targets = CACHE_NAMES if args.clear == "all" else (args.clear,)
    if not args.force:
        if not sys.stdin.isatty():
            print(
                f"Error: Cache clear requires --force in non-interactive mode.\n"
                f"Run with: slower-whisper cache --clear {args.clear} --force",
                file=sys.stderr,
            )
            return 1
        size = sum(get_cache_size(locations[key][1]) for key in targets)
        warning = Colors.red("This cannot be undone.")
        confirm = input(f"Clear {args.clear} cache ({format_size(size)})? {warning} [y/N] ")
        if confirm.lower() not in ("y", "yes"):
            print("Aborted.")
            return 0

    for key in targets:
        name, target = locations[key]
        if target.exists():
            if key == "enrichment":
                _clear_measurements(target)
            else:
                shutil.rmtree(target)
            print(f"Cleared {name} cache: {target}")
        if key != "enrichment":
            target.mkdir(parents=True, exist_ok=True)
    return 0
