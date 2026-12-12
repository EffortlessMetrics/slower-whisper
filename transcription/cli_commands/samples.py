"""Parser and handlers for sample files and generated tone fixtures."""

from __future__ import annotations

import argparse
import shlex
import sys
from pathlib import Path

from ..color_utils import Colors
from ..exceptions import SampleExistsError
from .shared import confirm_action


def build_samples_parser(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    p_samples = subparsers.add_parser(
        "samples",
        help="Manage sample datasets for testing and evaluation.",
    )

    samples_subparsers = p_samples.add_subparsers(dest="samples_action", required=True)

    # samples list
    samples_subparsers.add_parser(
        "list",
        help="List available sample datasets.",
    )

    # samples download
    p_samples_download = samples_subparsers.add_parser(
        "download",
        help="Check the cache or show how to obtain a sample dataset.",
    )
    p_samples_download.add_argument(
        "dataset",
        help="Dataset name to check (e.g., 'mini_diarization').",
    )
    p_samples_download.add_argument(
        "--force",
        action="store_true",
        help="Ignore the cache and show download instructions for manual datasets.",
    )

    # samples copy
    p_samples_copy = samples_subparsers.add_parser(
        "copy",
        help="Copy sample dataset to project's raw_audio directory.",
    )
    p_samples_copy.add_argument(
        "dataset",
        help="Dataset name to copy (e.g., 'mini_diarization').",
    )
    p_samples_copy.add_argument(
        "--root",
        type=Path,
        default=Path.cwd(),
        help="Project root directory (default: current directory).",
    )
    p_samples_copy.add_argument(
        "--force",
        "-f",
        action="store_true",
        help="Overwrite existing files without confirmation.",
    )

    # samples generate
    p_samples_generate = samples_subparsers.add_parser(
        "generate",
        help="Generate alternating test tones in a mono WAV file.",
    )
    p_samples_generate.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output directory (default: ./raw_audio/).",
    )
    p_samples_generate.add_argument(
        "--speakers",
        type=int,
        default=2,
        choices=[2, 3, 4],
        help="Number of distinct tones, each repeated twice (default: 2).",
    )
    p_samples_generate.add_argument(
        "--force",
        "-f",
        action="store_true",
        help="Replace the generated WAV without confirmation.",
    )


def _write_samples(args: argparse.Namespace, overwrite: bool) -> list[Path]:
    from ..samples import copy_sample_to_project, generate_synthetic_tones

    if args.samples_action == "copy":
        return copy_sample_to_project(args.dataset, args.root / "raw_audio", overwrite=overwrite)

    directory = args.output or (Path.cwd() / "raw_audio")
    path = directory / f"synthetic_{args.speakers}speaker.wav"
    generate_synthetic_tones(path, args.speakers, overwrite=overwrite)
    return [path]


def _confirm(conflicts: list[Path]) -> int | None:
    def question() -> str:
        print(Colors.red("The following files will be overwritten:"))
        for file in conflicts:
            print(f"  {file}")
        return Colors.red("Overwrite? This cannot be undone.")

    return confirm_action(
        question,
        unattended=f"Error: {len(conflicts)} existing file(s). Use --force to overwrite.",
    )


def _copy_or_generate(args: argparse.Namespace) -> int:
    try:
        files = _write_samples(args, args.force)
    except SampleExistsError as exc:
        status = _confirm(exc.existing_files)
        if status is not None:
            return status
        files = _write_samples(args, True)

    if args.samples_action == "generate":
        print(f"Wrote {args.speakers} alternating tones to {files[0]}")
        print("This WAV contains test tones only. It has no spoken words.")
        if files[0].parent.resolve().name != "raw_audio":
            print("Project commands read audio from the raw_audio directory under --root.")
    else:
        print(f"Copied {len(files)} files to {args.root / 'raw_audio'}:")
        for file in files:
            print(f"  {file.name}")
        print("\nReady to transcribe with:")
        print(f"  slower-whisper transcribe --root {shlex.quote(str(args.root.resolve()))}")
    return 0


def handle_samples_command(args: argparse.Namespace) -> int:
    """Keep the dataset module off the main help path."""
    from .. import samples

    try:
        if args.samples_action == "list":
            print("Available sample datasets:\n")
            for name, metadata in samples.list_sample_datasets().items():
                print(f"  {name}")
                print(f"    Description: {metadata['description']}")
                print(f"    Source:      {metadata['source_url']}")
                print(f"    License:     {metadata['license']}")
                print(f"    Test files:  {metadata['test_files']}")
                print()
            return 0

        if args.samples_action == "download":
            samples.download_sample_dataset(args.dataset, force_download=args.force)
            print("\nTest files ready:")
            for file in samples.get_sample_test_files(args.dataset):
                print(f"  {file}")
            print("\nCopy these files into your current project with:")
            print(f"  slower-whisper samples copy {shlex.quote(args.dataset)}")
            return 0

        if args.samples_action in ("copy", "generate"):
            return _copy_or_generate(args)
        raise ValueError(f"Unknown samples action: {args.samples_action}")
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
