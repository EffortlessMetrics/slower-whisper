"""Compare accepted distribution bytes with the public package index before and after upload."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

if __package__:
    from .qualify_artifacts import digest, verify
else:
    from qualify_artifacts import digest, verify

INDEXES = {
    "pypi": ("pypi.org", "files.pythonhosted.org"),
    "testpypi": ("test.pypi.org", "test-files.pythonhosted.org"),
}


def _fetch(url: str, *, timeout: int, limit: int | None = None) -> bytes:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            return response.read() if limit is None else response.read(limit)
    except urllib.error.HTTPError as exc:
        # urlopen raises before the response context manager can take ownership.
        exc.close()
        raise


def metadata(index: str, version: str) -> dict | None:
    host, _ = INDEXES[index]
    url = f"https://{host}/pypi/slower-whisper/{version}/json"
    try:
        public = json.loads(_fetch(url, timeout=30))
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return None
        raise
    info = public["info"]
    if info["name"].replace("_", "-").lower() != "slower-whisper" or info["version"] != version:
        raise ValueError("Unexpected public project or version")
    return public


def files(index: str, document: dict, public: dict) -> dict[str, str]:
    """Require exact agreement. A partial set is only acceptable during propagation."""
    expected = document["artifacts"]
    urls = {}
    for entry in public["urls"]:
        name = entry["filename"]
        if name not in expected or name in urls or entry.get("yanked"):
            raise ValueError(f"Unexpected, duplicate or yanked distribution: {name}")
        if entry["digests"]["sha256"] != expected[name]:
            raise ValueError(f"Public digest mismatch for {name}")
        url = entry["url"]
        parsed = urlsplit(url)
        if parsed.scheme != "https" or parsed.netloc != INDEXES[index][1]:
            raise ValueError("Unexpected distribution origin")
        urls[name] = url
    return urls


def check_available(index: str, document: dict) -> bool:
    """Return true for a new version. Only allow retries of an already identical pair."""
    public = metadata(index, document["version"])
    if public is None:
        return True
    urls = files(index, document, public)
    if urls.keys() != document["artifacts"].keys():
        raise ValueError(f"Incomplete existing {index} version requires operator recovery")
    return False


def stage(dist: Path, output: Path, document: dict) -> None:
    """The publisher's directory contains only the verified wheel and source archive."""
    output.mkdir(parents=True, exist_ok=False)
    for name, sha in document["artifacts"].items():
        destination = output / name
        shutil.copyfile(dist / name, destination)
        if digest(destination) != sha:
            raise ValueError(f"Staging digest mismatch for {name}")


def download(
    index: str, document: dict, dist: Path, output: Path, sha: str, *, timeout: float = 240
) -> dict:
    """Allow bounded propagation, then install from the public file URLs without rebuilding."""
    deadline = time.monotonic() + timeout
    while True:
        public = metadata(index, document["version"])
        urls = files(index, document, public) if public is not None else {}
        if urls.keys() == document["artifacts"].keys():
            break
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Missing public distributions on {index}")
        time.sleep(5)

    output.mkdir(parents=True, exist_ok=False)
    for name, url in urls.items():
        expected_size = (dist / name).stat().st_size
        content = _fetch(url, timeout=60, limit=expected_size + 1)
        if (
            len(content) != expected_size
            or hashlib.sha256(content).hexdigest() != document["artifacts"][name]
        ):
            raise ValueError(f"Downloaded distribution differs from accepted bytes: {name}")
        (output / name).write_bytes(content)
    shutil.copyfile(dist / "input-receipt.json", output / "input-receipt.json")
    result = verify(output, sha, document["commit"])
    return dict(result, index=index, public_urls=urls, manifest_sha256=sha)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=["stage", "verify-public"])
    parser.add_argument("--index", choices=tuple(INDEXES), required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--dist", type=Path, default=Path("dist"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--github-output", type=Path)
    args = parser.parse_args()
    document = verify(args.dist, args.sha256, args.commit)
    if document["version"] != args.version:
        raise ValueError("Publication version differs from the accepted candidate")
    final = document["build_id"].startswith(f"release-{args.version}-")
    if not final and (args.index == "pypi" or not document["build_id"].startswith("candidate-")):
        raise ValueError(
            "Only accepted release builds can go to PyPI, and only release or RC builds to TestPyPI"
        )
    if args.operation == "stage":
        if final and args.index == "testpypi":
            # Check the final destination before rehearsing the identical files.
            check_available("pypi", document)
        upload = check_available(args.index, document)
        if upload:
            stage(args.dist, args.output, document)
        if args.github_output:
            with args.github_output.open("a", encoding="utf-8") as stream:
                print(f"upload={str(upload).lower()}", file=stream)
        print(f"Upload required for {args.index}: {upload}")
    else:
        receipt = download(args.index, document, args.dist, args.output, args.sha256)
        text = json.dumps(receipt, sort_keys=True, indent=2) + "\n"
        (args.output / "public-receipt.json").write_text(text)
        print(text)


if __name__ == "__main__":
    main()
