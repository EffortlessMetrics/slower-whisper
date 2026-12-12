"""Create or recover one final release, verifying the draft before publication."""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

if __package__:
    from .qualify_artifacts import digest, verify
else:
    from qualify_artifacts import digest, verify


def _gh(*args: str) -> str:
    return subprocess.check_output(["gh", *args], text=True, timeout=120).strip()


def _check_tag(tag: str, commit: str) -> None:
    ref = f"repos/{{owner}}/{{repo}}/commits/refs%2Ftags%2F{tag}"
    if _gh("api", ref, "--jq", ".sha") != commit:
        raise ValueError("Release tag no longer points to the accepted commit")


def _download(tag: str, assets: dict[str, str], *, allow_draft: bool) -> dict:
    fields = "url,tagName,assets,isDraft,isPrerelease,publishedAt"
    info = json.loads(_gh("release", "view", tag, "--json", fields))
    if info["tagName"] != tag or info["isPrerelease"] or not isinstance(info["isDraft"], bool):
        raise ValueError("Unexpected release identity")
    if info["isDraft"] and not allow_draft:
        raise ValueError("Release is still a draft")
    if not info["isDraft"] and not info["publishedAt"]:
        raise ValueError("Release has no publication timestamp")
    if sorted(a["name"] for a in info["assets"]) != sorted(assets):
        raise ValueError("Unexpected or incomplete release assets")
    with tempfile.TemporaryDirectory() as directory:
        _gh("release", "download", tag, "--dir", directory)
        if {path.name: digest(path) for path in Path(directory).iterdir()} != assets:
            raise ValueError("Downloaded release differs from accepted assets")
    return info


def publish(dist: Path, tag: str, sha: str, commit: str) -> dict:
    document = verify(dist, sha, commit)
    version = document["version"]
    if tag != f"v{version}" or not document["build_id"].startswith(f"release-{version}-"):
        raise ValueError("Expected a matching final tag and release build")
    assets = {
        **document["artifacts"],
        "input-receipt.json": sha,
        "images.json": digest(dist / "images.json"),
    }
    sums = "".join(f"{assets[name]}  {name}\n" for name in sorted(assets))
    if (dist / "SHA256SUMS").read_bytes() != sums.encode():
        raise ValueError("Release checksums differ from accepted assets")
    assets["SHA256SUMS"] = digest(dist / "SHA256SUMS")

    _check_tag(tag, commit)
    # An API error must not be interpreted as a missing release. The authenticated
    # list includes drafts, including one left between asset upload and publish.
    tags = _gh(
        "api", "--paginate", "repos/{owner}/{repo}/releases?per_page=100", "--jq", ".[].tag_name"
    ).splitlines()
    if tags.count(tag) > 1:
        raise ValueError("Multiple releases for the same tag require operator recovery")
    if tag not in tags:
        _gh(
            "release",
            "create",
            tag,
            "--draft",
            "--verify-tag",
            "--generate-notes",
            *(str(dist / name) for name in assets),
        )

    info = _download(tag, assets, allow_draft=True)
    if info["isDraft"]:
        _check_tag(tag, commit)
        _gh("release", "edit", tag, "--draft=false")
        info = _download(tag, assets, allow_draft=False)
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist", type=Path, default=Path("dist"))
    parser.add_argument("--tag", required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--commit", required=True)
    args = parser.parse_args()
    print(json.dumps(publish(args.dist, args.tag, args.sha256, args.commit), indent=2))


if __name__ == "__main__":
    main()
