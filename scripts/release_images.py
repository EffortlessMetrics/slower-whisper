"""Verify image receipts before tagging and assemble the final distribution checksums."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

if __package__:
    from .accept_containers import IMAGES, validate_result
    from .qualify_artifacts import digest, verify
else:
    from accept_containers import IMAGES, validate_result
    from qualify_artifacts import digest, verify

OCI_DIGEST = re.compile(r"sha256:[a-f0-9]{64}")


def check_image(
    variant: str, receipt: dict, manifest: dict, sha: str, *, repository: str | None = None
) -> str:
    validate_result(variant, manifest, receipt)
    (wheel_sha,) = (value for name, value in manifest["artifacts"].items() if name.endswith(".whl"))
    expected = {
        "variant": variant,
        "commit": manifest["commit"],
        "manifest_sha256": sha,
        "wheel_sha256": wheel_sha,
    }
    if any(receipt.get(key) != value for key, value in expected.items()):
        raise ValueError(f"{variant} does not describe the accepted release")
    if not OCI_DIGEST.fullmatch(receipt["image_id"]):
        raise ValueError(f"Invalid image ID for {variant}")
    if repository is not None:
        if receipt["repository"] != repository or not OCI_DIGEST.fullmatch(
            receipt["registry_digest"]
        ):
            raise ValueError(f"Unexpected registry identity for {variant}")
    return receipt["image_id"]


def assemble(dist: Path, images: Path, manifest: dict, sha: str, repository: str) -> None:
    receipts = {}
    for variant in IMAGES:
        receipt = json.loads((images / f"{variant}.json").read_bytes())
        check_image(variant, receipt, manifest, sha, repository=repository)
        receipts[variant] = receipt
    (dist / "images.json").write_text(json.dumps(receipts, sort_keys=True, indent=2) + "\n")
    assets = [*manifest["artifacts"], "input-receipt.json", "images.json"]
    (dist / "SHA256SUMS").write_text(
        "".join(f"{digest(dist / name)}  {name}\n" for name in sorted(assets))
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist", type=Path, default=Path("dist"))
    parser.add_argument("--images", type=Path, default=Path("images"))
    parser.add_argument("--commit", required=True)
    parser.add_argument("--sha256", required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--image", choices=tuple(IMAGES))
    action.add_argument("--assemble", metavar="REPOSITORY")
    args = parser.parse_args()
    manifest = verify(args.dist, args.sha256, args.commit)
    if args.image:
        receipt = json.loads((args.images / f"{args.image}.json").read_bytes())
        print(check_image(args.image, receipt, manifest, args.sha256))
    else:
        assemble(args.dist, args.images, manifest, args.sha256, args.assemble)


if __name__ == "__main__":
    main()
