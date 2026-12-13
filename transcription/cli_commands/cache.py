"""Inspection and explicit removal of local caches."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from ..color_utils import Colors
from ..exceptions import ConfigurationError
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
        help="Clear managed downloads or measurements. Shared locations stay in place.",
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
            if not path.is_symlink() and path.is_file():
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


def _locations() -> tuple[Path, dict[str, tuple[str, Path]], set[str]]:
    """Use the same ownership rules for display, confirmation and clearing."""
    from ..cache import CachePaths, hub_cache_path
    from ..samples import get_samples_cache_dir

    paths = CachePaths.from_env()
    locations = {
        "hf": ("HF_HOME", hub_cache_path(paths)),
        "torch": ("TORCH_HOME", paths.torch_home / "hub"),
        "whisper": ("Whisper", paths.whisper_root),
        "emotion": ("Emotion", paths.emotion_root),
        "diarization": ("Diarization", paths.diarization_root),
        "samples": ("Samples", get_samples_cache_dir()),
        "enrichment": ("Enrichment", paths.enrichment_root),
    }
    # HF_HOME and TORCH_HOME can contain configuration and unrelated files.
    # Only their download directories under the application's root are ours.
    expected = {key: paths.root / key for key in locations}
    for key in ("hf", "torch"):
        expected[key] /= "hub"
    shared = set()
    for key, (_, path) in locations.items():
        if (
            path.absolute() != expected[key].absolute()
            or path.is_symlink()
            or (key in ("hf", "torch") and path.parent.is_symlink())
        ):
            shared.add(key)

    # An override may put a separate collection inside another managed cache.
    # Clearing the containing directory would remove the collection too.
    protected = [locations[key][1].resolve() for key in shared]
    if paths.hf_home.absolute() != (paths.root / "hf").absolute():
        protected.append(paths.hf_home.resolve())
    for key, (_, target) in locations.items():
        if any(path.is_relative_to(target.resolve()) for path in protected):
            shared.add(key)
    return paths.root, locations, shared


def handle_cache_command(args: argparse.Namespace) -> int:
    root, locations, shared = _locations()
    if args.show:
        print("slower-whisper cache locations:")
        print(f"  Root:         {root}")
        total = 0
        for key, (label, path) in locations.items():
            if key in shared:
                print(f"  {label + ':':<14}{path} (shared, excluded)")
                continue
            size = _cache_size(key, path)
            total += size
            print(f"  {label + ':':<14}{path} ({format_size(size)})")
        print(f"\n  Total:        {format_size(total)}")
        return 0

    if args.clear in shared:
        raise ConfigurationError(f"Cannot clear shared cache path: {locations[args.clear][1]}")
    if args.clear == "all":
        for key in sorted(shared):
            print(f"Skipping shared cache path: {locations[key][1]}", file=sys.stderr)
        targets = tuple(key for key in CACHE_NAMES if key not in shared)
    else:
        targets = (args.clear,)
    if not args.force:

        def question() -> str | None:
            if not any(_has_contents(key, locations[key][1]) for key in targets):
                print("Nothing to clear. The selected caches are already empty.")
                return None
            size = sum(_cache_size(key, locations[key][1]) for key in targets)
            warning = Colors.red("This cannot be undone.")
            return f"Clear {args.clear} cache under {root} ({format_size(size)})? {warning}"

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
