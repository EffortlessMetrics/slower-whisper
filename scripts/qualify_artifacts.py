"""Record and verify the two immutable distribution inputs to installed acceptance."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import tarfile
import tomllib
import zipfile
from email.parser import BytesParser
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING or __package__:
    from .release_version import artifact_version, locked_project
else:
    from release_version import artifact_version, locked_project

ROOT = Path(__file__).resolve().parents[1]
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
PACKAGES = ("transcription/", "slower_whisper/")
REQUIRED = {
    "transcription/llm_provider.py",
    "transcription/integrations/langchain_loader.py",
    "transcription/integrations/llamaindex_reader.py",
    "transcription/schemas/transcript-v2.schema.json",
    "transcription/schemas/stream_event.schema.json",
    "transcription/schemas/receipt-v1.schema.json",
    "transcription/schemas/benchmark-result-v1.schema.json",
    "transcription/schemas/README.md",
    "transcription/_build_info.py",
    "transcription/py.typed",
    "slower_whisper/py.typed",
    "slower_whisper/model.py",
}
EXCLUDED = (
    "transcription/historian/",
    "transcription/schemas/pr-dossier-v2.schema.json",
    "integrations/",
    "scripts/",
    "benchmarks/",
    "examples/",
    "tests/",
    ".github/",
    "k8s/",
    "config/",
)


def literal_includes(manifest: str) -> set[str]:
    """Require each explicit include. Leave glob and recursive selection to setuptools."""
    paths: set[str] = set()
    for line in manifest.splitlines():
        fields = line.partition("#")[0].split()
        if fields and fields[0] == "include":
            paths.update(name for name in fields[1:] if not any(c in name for c in "*?["))
    return paths


SDIST_INPUTS = literal_includes((ROOT / "MANIFEST.in").read_text(encoding="utf-8"))


def digest(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def staged_packages(root: Path) -> dict[str, bytes]:
    """Snapshot the runtime files after stamping the build and before packaging."""
    files = {}
    for package in PACKAGES:
        for path in (root / package).rglob("*"):
            relative = path.relative_to(root)
            if "__pycache__" in relative.parts or path.suffix in (".pyc", ".pyo"):
                continue
            name = relative.as_posix()
            if not name.startswith(EXCLUDED) and path.is_file():
                files[name] = path.read_bytes()
    return files


def _files(path: Path) -> dict[str, bytes]:
    if path.suffix == ".whl":
        with zipfile.ZipFile(path) as wheel:
            return {name: wheel.read(name) for name in wheel.namelist() if not name.endswith("/")}
    with tarfile.open(path) as sdist:
        files = {}
        for item in sdist:
            if item.isfile():
                stream = sdist.extractfile(item)
                if stream is None:
                    raise ValueError(f"Cannot read {item.name}")
                files[item.name.split("/", 1)[1]] = stream.read()
        return files


def inventory(
    files: dict[str, bytes], *, wheel: bool, commit: str, build_id: str
) -> dict[str, bytes]:
    """Compare the complete installed payload including data files, excluding packaging metadata."""
    forbidden = {name for name in files if name.startswith(EXCLUDED)}
    missing = REQUIRED.difference(files)
    if not wheel:
        missing.update(SDIST_INPUTS.difference(files))
    if missing or forbidden:
        raise ValueError(f"Missing {sorted(missing)}. Repository-only files {sorted(forbidden)}")
    if wheel:
        (metadata,) = [data for name, data in files.items() if name.endswith(".dist-info/METADATA")]
    else:
        metadata = files["PKG-INFO"]
    package = BytesParser().parsebytes(metadata, headersonly=True)
    name = PROJECT["name"]
    version = artifact_version(PROJECT["version"], build_id)
    if (package["Name"], package["Version"]) != (name, version):
        raise ValueError("Distribution name or version differs from the intended package")
    if not wheel:
        project = tomllib.loads(files["pyproject.toml"].decode()).get("project", {})
        if (project.get("name"), project.get("version")) != (name, version):
            raise ValueError("Unpacked pyproject.toml differs from the intended package")
        locked_project(tomllib.loads(files["uv.lock"].decode()), name, version)
    description = package.get_payload()
    if not isinstance(description, str) or not description.strip():
        raise ValueError("Missing distribution description")
    if set(package.get_all("Provides-Extra", [])) != set(PROJECT["optional-dependencies"]):
        raise ValueError("Optional dependency profiles differ from pyproject.toml")

    identity = ast.parse(files["transcription/_build_info.py"])
    fields = {
        node.target.id: ast.literal_eval(node.value)
        for node in identity.body
        if isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and node.value is not None
    }
    if fields.get("SOURCE_COMMIT") != commit[:12] or fields.get("BUILD_ID") != build_id:
        raise ValueError("Embedded build identity does not match the requested build")
    return {name: content for name, content in files.items() if name.startswith(PACKAGES)}


def _compare(left: dict[str, bytes], right: dict[str, bytes], reason: str) -> None:
    changed = [name for name in left.keys() | right.keys() if left.get(name) != right.get(name)]
    if changed:
        raise ValueError(f"{reason} {sorted(changed)}")


def receipt(
    directory: Path, commit: str, build_id: str, *, staged: dict[str, bytes] | None = None
) -> dict:
    (wheel,) = directory.glob("*.whl")
    (sdist,) = directory.glob("*.tar.gz")
    installed = inventory(_files(wheel), wheel=True, commit=commit, build_id=build_id)
    source = inventory(_files(sdist), wheel=False, commit=commit, build_id=build_id)
    _compare(installed, source, "Wheel and sdist disagree on")
    if staged is not None:
        _compare(installed, staged, "Distributions differ from staged packages on")
    return {
        "commit": commit,
        "build_id": build_id,
        "version": artifact_version(PROJECT["version"], build_id),
        "artifacts": {path.name: digest(path) for path in (wheel, sdist)},
    }


def record(
    directory: Path, commit: str, build_id: str, *, staged: dict[str, bytes] | None = None
) -> str:
    """Only issue a manifest for the prepared source, even if both archives omit a file."""
    manifest = directory / "input-receipt.json"
    if staged is None:
        staged = staged_packages(ROOT)
    document = receipt(directory, commit, build_id, staged=staged)
    manifest.write_text(json.dumps(document, sort_keys=True, indent=2) + "\n")
    return digest(manifest)


def verify(directory: Path, expected_sha256: str, commit: str) -> dict:
    """Require an independent hash from the build job before trusting any manifest fields."""
    manifest = directory / "input-receipt.json"
    if digest(manifest) != expected_sha256:
        raise ValueError("Input manifest digest mismatch")
    document = json.loads(manifest.read_bytes())
    if not isinstance(document, dict):
        raise ValueError("Expected an input manifest object")
    if document["commit"] != commit:
        raise ValueError("Input manifest belongs to a different commit")
    for name, expected in document["artifacts"].items():
        if name != Path(name).name or digest(directory / name) != expected:
            raise ValueError(f"Distribution digest mismatch for {name}")
    if receipt(directory, commit, document["build_id"]) != document:
        raise ValueError("Unexpected distribution inputs")
    return document


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist", type=Path, default=Path("dist"))
    parser.add_argument("--commit", required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--record", metavar="BUILD_ID")
    action.add_argument("--verify", metavar="SHA256")
    args = parser.parse_args()
    if args.record:
        print(record(args.dist, args.commit, args.record))
    else:
        print(json.dumps(verify(args.dist, args.verify, args.commit), indent=2))


if __name__ == "__main__":
    main()
