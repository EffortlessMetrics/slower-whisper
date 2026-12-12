"""Model-free dataset inventory, selection and preview shared by CLI and evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..benchmarks import (
    EvalSample,
    benchmark_fixtures,
    get_benchmarks_root,
    iter_ami_meetings,
    iter_callhome,
    iter_commonvoice,
    iter_iemocap_clips,
    iter_libricss,
    iter_librispeech,
    iter_smoke,
)
from .manifests import LIBRISPEECH_SPLITS, dataset_alias, load_manifest, manifest_location
from .recordings import ami_root


@dataclass(frozen=True)
class Dataset:
    name: str
    tasks: tuple[str, ...]
    description: str
    setup_doc: str = "docs/BENCHMARKS.md"
    splits: tuple[str, ...] = ("test",)


_DATASETS = (
    Dataset("smoke", ("asr", "streaming"), "Synthetic English speech", splits=("smoke",)),
    Dataset(
        "librispeech",
        ("asr", "streaming"),
        "LibriSpeech evaluation recordings",
        "docs/LIBRISPEECH_SETUP.md",
        LIBRISPEECH_SPLITS,
    ),
    Dataset("commonvoice_en_smoke", ("asr",), "Local English clip selection", splits=("smoke",)),
    Dataset("diarization-smoke", ("diarization",), "Synthetic speech and RTTM", splits=("smoke",)),
    Dataset("smoke_tones", ("diarization",), "Synthetic tones and RTTM", splits=("smoke",)),
    Dataset(
        "emotion-smoke", ("emotion",), "Synthetic tones with fixture labels", splits=("smoke",)
    ),
    Dataset(
        "semantic-smoke",
        ("semantic",),
        "Scripted conversations with semantic labels",
        "docs/SEMANTIC_BENCHMARK.md",
        ("smoke",),
    ),
    Dataset(
        "ami",
        ("diarization", "streaming", "semantic"),
        "AMI meetings",
        "docs/AMI_SETUP.md",
        ("test", "dev", "train"),
    ),
    Dataset(
        "callhome", ("diarization",), "CALLHOME English conversations", "docs/CALLHOME_SETUP.md"
    ),
    Dataset("libricss", ("diarization",), "LibriCSS overlapping speech", "docs/LIBRICSS_SETUP.md"),
    Dataset("iemocap", ("emotion",), "IEMOCAP dialogues", "docs/IEMOCAP_SETUP.md"),
)


def supported_datasets(track: str) -> list[str]:
    """Canonical short names used by both the CLI and direct runner construction."""
    return [dataset_alias(track, info.name) for info in _DATASETS if track in info.tasks]


def _location(track: str, dataset: str) -> Path:
    root = get_benchmarks_root()
    if dataset in {"smoke", "smoke_tones"}:
        family = "asr" if track == "streaming" else track
        return benchmark_fixtures() / "datasets" / family / dataset
    if dataset == "ami":
        return ami_root(root, annotated=track == "semantic")
    if dataset == "commonvoice_en_smoke":
        manifest = manifest_location(track, dataset, "smoke")
        if manifest and manifest.is_file():
            try:
                if load_manifest(manifest).get("samples"):
                    return manifest.parent
            except (ValueError, TypeError, KeyError, OSError):
                # Availability will report the invalid selection. Keep the catalog readable.
                pass
    if dataset == "callhome":
        return root / "diarization" / "callhome-english"
    if dataset == "librispeech":
        return root / "librispeech" / "LibriSpeech"
    return root / dataset


def _validate(samples: list[EvalSample], track: str, *, allow_missing: bool = False) -> None:
    ids = set()
    for sample in samples:
        if not sample.id or sample.id in ids:
            raise ValueError(f"Invalid or duplicate sample {sample.id!r}")
        ids.add(sample.id)
        if not allow_missing and not _staged(sample, track):
            raise ValueError(f"Missing or empty audio for {sample.id}")
        if track == "diarization" and not sample.reference_speakers:
            raise ValueError(f"Missing speaker references for {sample.id}")
        if track == "asr" and not (sample.reference_transcript or "").strip():
            raise ValueError(f"Missing transcript for {sample.id}")
        if track == "semantic" and not (
            (sample.reference_summary or "").strip() and (sample.reference_transcript or "").strip()
        ):
            raise ValueError(f"Missing transcript or summary for {sample.id}")
        if track == "emotion" and not sample.reference_emotions:
            raise ValueError(f"Missing emotion label for {sample.id}")


def _staged(sample: EvalSample, track: str) -> bool:
    if track == "semantic" and sample.conversation is not None:
        # Both documents have already been verified and decoded.
        return True
    audio = sample.require_audio()
    return audio.is_file() and audio.stat().st_size > 0


def selected_samples(
    track: str,
    dataset: str,
    split: str,
    limit: int | None = None,
    *,
    preview_missing: bool = False,
) -> list[EvalSample]:
    """Choose references before loading any model. A limit never skips missing files."""
    if dataset not in supported_datasets(track):
        raise ValueError(f"Dataset '{dataset}' not supported for track '{track}'")
    if dataset == "iemocap" and split != "test":
        raise ValueError("IEMOCAP uses the test selection defined in the manifest")
    if limit is not None and limit < 0:
        raise ValueError("Sample limit cannot be negative")
    if limit == 0:
        return []
    # Smoke and Common Voice readers validate their manifests as they load the rows.
    if dataset not in {"smoke", "smoke_tones", "commonvoice_en_smoke"}:
        path = manifest_location(track, dataset, split)
        if path and path.is_file():
            load_manifest(path)
    if dataset in {"smoke", "smoke_tones"}:
        samples = list(iter_smoke(track, dataset, limit))
    elif dataset == "commonvoice_en_smoke":
        samples = list(
            iter_commonvoice(subset="en_smoke", limit=limit, validate_only=preview_missing)
        )
    elif dataset == "librispeech":
        samples = list(iter_librispeech(split=split, limit=limit))
    elif dataset == "ami":
        samples = list(
            iter_ami_meetings(
                split, limit, require_summary=track == "semantic", audio_only=track == "streaming"
            )
        )
    elif dataset == "callhome":
        samples = list(iter_callhome(split, limit))
    elif dataset == "libricss":
        samples = list(iter_libricss(split, limit))
    elif dataset == "iemocap":
        samples = list(iter_iemocap_clips(limit=limit))
    else:
        raise ValueError(f"Unknown dataset {dataset!r}")
    if not samples:
        raise ValueError(f"No matching recordings and references for {dataset}/{split}")
    _validate(samples, track, allow_missing=preview_missing and dataset == "commonvoice_en_smoke")
    return samples


def _available(info: Dataset, track: str, path: Path) -> bool:
    """Check the default selection without traversing an entire external corpus for a listing."""
    if not path.is_dir():
        return False
    name = dataset_alias(track, info.name)
    if name == "librispeech":
        for split in info.splits:
            try:
                if (path / split).is_dir() and selected_samples(track, name, split, 1):
                    return True
            except (ValueError, TypeError, KeyError, OSError):
                continue
        return False
    try:
        limit = None if info.splits == ("smoke",) else 1
        return bool(selected_samples(track, name, info.splits[0], limit))
    except (ValueError, TypeError, KeyError, OSError):
        return False


def list_datasets() -> dict[str, dict[str, Any]]:
    datasets = {}
    for info in _DATASETS:
        track = info.tasks[0]
        path = _location(track, dataset_alias(track, info.name))
        if info.name == "ami":
            # The semantic task uses an independent directory and different references.
            available = [
                task for task in info.tasks if _available(info, task, _location(task, "ami"))
            ]
            if available:
                path = _location(available[0], "ami")
        else:
            available = list(info.tasks) if _available(info, track, path) else []
        datasets[info.name] = {
            "available": bool(available),
            "available_tasks": available,
            "path": str(path),
            "description": info.description,
            "setup_doc": info.setup_doc,
            "tasks": list(info.tasks),
            "splits": list(info.splits),
        }
    return datasets


def preview(track: str, dataset: str, split: str, limit: int | None) -> None:
    if limit is not None and limit < 0:
        raise ValueError("Sample limit cannot be negative")
    print(f"Split: {split}")
    manifest = manifest_location(track, dataset, split)
    path = _location(track, dataset)
    if dataset == "librispeech":
        path /= split
    if manifest and manifest.is_file():
        data = load_manifest(manifest)
        print(f"✓ Manifest found: {manifest}")
        print(f"✓ Schema version: {data['schema_version']}")
        source = data.get("sample_source", {}).get("file")
        note = f" (from {source})" if source else ""
        print(f"✓ Samples defined: {data['meta']['sample_count']}{note}")
    elif path.is_dir():
        print(f"Local selection at {path}. No versioned manifest for this split.")
    else:
        raise FileNotFoundError(f"No manifest or staged data for {dataset}/{split}")

    if dataset == "commonvoice_en_smoke" or path.exists():
        samples = selected_samples(track, dataset, split, limit, preview_missing=True)
        for sample in samples[:5]:
            print(f"  {sample.id}")
        count = sum(_staged(sample, track) for sample in samples)
        text_only = track == "semantic" and dataset == "smoke"
        kind = "Transcripts" if text_only else "Audio files"
        print(f"{'✓' if count == len(samples) else '⚠'} {kind} staged: {count}/{len(samples)}")
        if text_only:
            print(f"Selected transcript and label pairs: {count}")
        elif track == "streaming" and dataset == "ami":
            print(f"Selected recordings: {count}")
        else:
            print(f"Selected audio and reference pairs: {count}")
        if count == len(samples):
            return
    else:
        print("⚠ Audio files staged: 0")
    if dataset == "librispeech":
        print(
            f"To stage audio: python scripts/setup_benchmark_datasets.py setup librispeech-{split}"
        )
    else:
        doc = next((i.setup_doc for i in _DATASETS if i.name == dataset), "docs/BENCHMARKS.md")
        print(f"To stage audio: see {doc} ({path})")
