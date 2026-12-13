"""Inspection and explicit removal of local caches."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from ..color_utils import Colors
from .shared import confirm_action, format_size, get_cache_size

CACHE_NAMES = ("whisper", "emotion", "diarization", "hf", "torch", "samples", "enrichment")


def build_cache_parser(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    p_cache = subparsers.add_parser(
        "cache",
        help="Inspect or clear model and enrichment caches.",
    )

    cache_group = p_cache.add_mutually_exclusive_group(required=True)
    cache_group.add_argument(
        "--show",
        action="store_true",
        help="Show cache locations and sizes.",
    )
    cache_group.add_argument(
        "--clear",
        choices=("all", *CACHE_NAMES),
        help="Clear selected cache.",
    )
    p_cache.add_argument(
        "--force",
        "-f",
        "-y",
        action="store_true",
        help="Skip confirmation prompt when clearing cache (aliases: -f, -y).",
    )


def _measurement_paths(root: Path) -> tuple[Path, ...]:
    from ..cache import ENRICHMENT_DATABASE

    suffixes = ("", "-shm", "-wal", "-journal")
    return tuple(root / (ENRICHMENT_DATABASE + suffix) for suffix in suffixes)


def _has_contents(key: str, root: Path) -> bool:
    if key == "enrichment":
        return any(path.exists() for path in _measurement_paths(root))
    # Even a zero-byte file is a real entry. Never authorize removal by size.
    return root.is_dir() and any(root.iterdir())


def _cache_size(key: str, root: Path) -> int:
    if key != "enrichment":
        return get_cache_size(root)
    total = 0
    for path in _measurement_paths(root):
        try:
            if path.is_file():
                total += path.stat().st_size
        except FileNotFoundError:
            # SQLite can remove a side file between inspection and stat.
            continue
    return total


def _clear_measurements(root: Path) -> None:
    if root.is_symlink():
        raise ValueError("Refusing to clear a linked enrichment directory")
    # This directory may predate the optional cache. Leave unrelated files alone.
    for path in _measurement_paths(root):
        path.unlink(missing_ok=True)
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
        for key, (label, path) in locations.items():
            size = _cache_size(key, path)
            total += size
            print(f"  {label + ':':<14}{path} ({format_size(size)})")
        print(f"\n  Total:        {format_size(total)}")
        return 0

    targets = CACHE_NAMES if args.clear == "all" else (args.clear,)
    if not args.force:

        def question() -> str | None:
            if not any(_has_contents(key, locations[key][1]) for key in targets):
                print("Nothing to clear. The selected caches are already empty.")
                return None
            size = sum(_cache_size(key, locations[key][1]) for key in targets)
            warning = Colors.red("This cannot be undone.")
            return f"Clear {args.clear} cache ({format_size(size)})? {warning}"

        status = confirm_action(
            question,
            unattended=(
                "Error: Cache clear requires --force in non-interactive mode.\n"
                f"Run with: slower-whisper cache --clear {args.clear} --force"
            ),
        )
        if status is not None:
            return status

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
