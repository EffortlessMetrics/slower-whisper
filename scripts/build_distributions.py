"""Produce one immutable wheel/sdist pair from the checked-out Git revision."""

from __future__ import annotations

import argparse
import json
import subprocess
import tarfile
import tempfile
from pathlib import Path

if __package__:
    from .qualify_artifacts import PROJECT, ROOT, record, staged_packages, verify
    from .release_version import build_identity, prepare_metadata
    from .write_build_info import write_build_info
else:
    from qualify_artifacts import PROJECT, ROOT, record, staged_packages, verify
    from release_version import build_identity, prepare_metadata
    from write_build_info import write_build_info


def checkout_commit() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def build(dist: Path, commit: str, build_id: str) -> str:
    """Return the manifest digest. Source and target must be unambiguous before building."""
    if checkout_commit() != commit:
        raise ValueError("Build commit differs from checkout")
    if dist.exists() and any(p.name != ".gitignore" for p in dist.iterdir()):
        raise ValueError(f"Build output must be empty: {dist}")
    dist = dist.resolve()
    with tempfile.TemporaryDirectory(prefix="candidate-") as directory:
        work = Path(directory)
        archive = work / "source.tar"
        subprocess.run(
            ["git", "archive", "--format=tar", "-o", archive, commit], cwd=ROOT, check=True
        )
        src = work / "source"
        with tarfile.open(archive) as tar:
            tar.extractall(src, filter="data")
        version = prepare_metadata(src / "pyproject.toml", PROJECT["version"], build_id)
        write_build_info(
            src / "transcription/_build_info.py", source_commit=commit, build_id=build_id
        )
        staged = staged_packages(src)
        subprocess.run(
            ["uv", "build", "--python", "3.12", "--out-dir", dist],
            cwd=src,
            check=True,
            timeout=300,
        )
    sha = record(dist, commit, build_id, staged=staged)
    document = verify(dist, sha, commit)
    expected = f"slower_whisper-{version}"
    if set(document["artifacts"]) != {f"{expected}-py3-none-any.whl", f"{expected}.tar.gz"}:
        raise ValueError("Unexpected release filenames")
    return sha


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist", type=Path, default=ROOT / "dist")
    parser.add_argument("--commit", required=True)
    parser.add_argument(
        "--channel", choices=["qualification", "candidate", "release"], required=True
    )
    parser.add_argument("--ref", required=True)
    parser.add_argument("--run-id", type=int, required=True)
    parser.add_argument("--attempt", type=int, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    build_id = build_identity(PROJECT["version"], args.channel, args.ref, args.run_id, args.attempt)
    sha = build(args.dist, args.commit, build_id)
    document = verify(args.dist, sha, args.commit)
    print(json.dumps(document, sort_keys=True, indent=2))
    if args.output:
        with args.output.open("a", encoding="utf-8") as stream:
            print(f"manifest-sha256={sha}", file=stream)
            print(f"artifact-name={build_id}", file=stream)
            print(f"package-version={document['version']}", file=stream)


if __name__ == "__main__":
    main()
