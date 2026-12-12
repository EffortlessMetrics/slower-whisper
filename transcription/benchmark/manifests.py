"""Resolve versioned benchmark manifests without guessing a corpus from the caller's cwd."""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from .recordings import ami_root

# Directory name, public CLI name and manifest ID differ for a few historical datasets.
SMOKE_IDS = {
    ("asr", "smoke"): "asr-smoke",
    ("diarization", "smoke"): "diarization-smoke",
    ("diarization", "smoke_tones"): "diarization-smoke-tones",
    ("emotion", "smoke"): "emotion-smoke",
    ("semantic", "smoke"): "semantic-smoke",
}
EXTERNAL_IDS = {"ami": "ami-headset", "callhome": "callhome-english"}
LIBRISPEECH_SPLITS = ("test-clean", "test-other", "dev-clean", "dev-other")


def dataset_alias(track: str, name: str) -> str:
    """Permit manifest IDs on the same tracks as their existing short names."""
    if name == EXTERNAL_IDS["ami"]:
        from ..benchmarks import get_benchmarks_root

        root = get_benchmarks_root()
        if track == "semantic" or ami_root(root) == root / "ami":
            raise ValueError(
                "ami-headset requires the headset layout. Use ami for annotated meetings."
            )
    family = "asr" if track == "streaming" else track
    for (kind, dataset), identifier in SMOKE_IDS.items():
        if family == kind and name == identifier:
            return dataset
    for dataset, identifier in EXTERNAL_IDS.items():
        if name == identifier:
            return dataset
    return name


def manifest_location(track: str, dataset: str, split: str) -> Path | None:
    """Return only a manifest applicable to this selection, even for a local subset."""
    from ..benchmarks import benchmark_fixtures, get_benchmarks_root

    family = "asr" if track == "streaming" else track
    name = dataset
    if dataset == "librispeech":
        if split not in LIBRISPEECH_SPLITS:
            return None
        name = f"librispeech-{split}"
    elif dataset == "ami":
        corpora = get_benchmarks_root()
        if track == "semantic" or split != "test" or ami_root(corpora) == corpora / "ami":
            return None
        family, name = "diarization", EXTERNAL_IDS[dataset]
    elif dataset in {"iemocap", "callhome", "libricss"}:
        if split != "test":
            return None
        name = EXTERNAL_IDS.get(dataset, dataset)
    elif (family, dataset) not in SMOKE_IDS and dataset != "commonvoice_en_smoke":
        return None
    return benchmark_fixtures() / "datasets" / family / name / "manifest.json"


@lru_cache(maxsize=4)
def schema_validator(text: str) -> Any:
    """Compile each schema once, including when the fixture tree changes in place."""
    from jsonschema import Draft202012Validator

    schema = json.loads(text)
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def load_manifest(path: Path) -> dict[str, Any]:
    """Validate portable metadata and, when staged, the versioned JSON Schema."""
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    family = path.parent.parent.name
    folder = path.parent.name
    expected = SMOKE_IDS.get((family, folder), folder)
    if (
        not isinstance(data, dict)
        or type(data["schema_version"]) is not int
        or data["schema_version"] != 1
        or data["id"] != expected
        or data["track"] != family
        or not isinstance(data.get("meta"), dict)
        or type(data["meta"]["sample_count"]) is not int
        or data["meta"]["sample_count"] <= 0
    ):
        raise ValueError(f"Inconsistent manifest for {family}/{folder}")
    schema = path.parents[3] / "manifest_schema.json"
    if schema.is_file():
        import jsonschema

        try:
            schema_validator(schema.read_text(encoding="utf-8")).validate(data)
        except (jsonschema.SchemaError, jsonschema.ValidationError) as exc:
            raise ValueError(f"Invalid manifest for {expected} ({exc.message})") from exc

    if (family, folder) in SMOKE_IDS or folder == "commonvoice_en_smoke":
        if data["split"] != "smoke":
            raise ValueError(f"Wrong split for {expected}")
        if data.get("samples") or (family, folder) in SMOKE_IDS:
            ids = [sample["id"] for sample in data["samples"]]
            if (
                not all(ids)
                or len(set(ids)) != len(ids)
                or len(ids) != data["meta"]["sample_count"]
            ):
                raise ValueError(f"Invalid sample selection in {expected}")
    elif folder.startswith("librispeech-"):
        split = folder.removeprefix("librispeech-")
        if (
            data["download"]["extraction_path"] != f"LibriSpeech/{split}"
            or data["split"] != split.split("-")[0]
        ):
            raise ValueError("Manifest does not describe the selected split")
    elif data["split"] != "test":
        raise ValueError(f"Wrong split for {expected}")
    if expected == "ami-headset":
        ids = data["test_meetings"]
        if (
            not isinstance(ids, list)
            or len(set(ids)) != len(ids)
            or len(ids) != data["meta"]["sample_count"]
            or not all(isinstance(key, str) and key.strip() for key in ids)
        ):
            raise ValueError("Invalid AMI meeting selection")
    return data


def verified_file(path: Path, expected: str | None) -> Path:
    """A missing digest or an altered file cannot substitute for a committed fixture."""
    with path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    if not expected or digest != expected:
        raise ValueError(f"SHA-256 mismatch for {path.name}")
    return path.resolve()
