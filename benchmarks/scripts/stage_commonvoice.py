#!/usr/bin/env python3
"""
Common Voice smoke slice staging script.

Verify a local selection with the standard library. The example clip IDs are
placeholders. Downloading requires provider paths selected from a version
of Common Voice you are authorized to use and the optional datasets library.

Usage:
    python benchmarks/scripts/stage_commonvoice.py
    python benchmarks/scripts/stage_commonvoice.py --verify
    python benchmarks/scripts/stage_commonvoice.py --output-dir /path/to/cache
    python benchmarks/scripts/stage_commonvoice.py --generate-selection

License compliance:
    - Common Voice audio is CC0 1.0 (public domain)
    - Do NOT attempt to identify speakers
    - Do NOT redistribute the dataset
    - See: https://commonvoice.mozilla.org/terms

Note:
    Make this file executable with: chmod +x benchmarks/scripts/stage_commonvoice.py
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.benchmark_corpus import fixture_root, get_cache_dir

logger = logging.getLogger(__name__)

# Pinned Common Voice version for reproducibility
CV_VERSION = "17.0"
CV_DATASET = "mozilla-foundation/common_voice_17_0"
CV_CONFIG = "en"
CV_SPLIT = "test"

DATASET = "commonvoice_en_smoke"

# Deterministic seed for clip selection
SELECTION_SEED = "slower-whisper-commonvoice-en-smoke-v1"

# Text feature regex patterns
TEXT_FEATURES = {
    "digits": re.compile(r"\d"),
    "apostrophe": re.compile(r"['']"),
    "dash": re.compile(r"[-–—]"),
    "abbrev": re.compile(r"\b[A-Za-z]\.[A-Za-z]\.|(?:\bDr\.|\bMr\.|\bMs\.|\bSt\.)"),
    "quotes": re.compile(r'[""\"()]'),
    "comma": re.compile(r","),
}

# Accent bucket mapping (lowercase patterns)
ACCENT_BUCKETS = {
    "us": ["us", "united states", "american", "canada", "canadian"],
    "uk": ["uk", "united kingdom", "england", "welsh", "british"],
    "india": ["india", "indian"],
    "au_nz": ["australia", "australian", "new zealand", "nz", "kiwi"],
    "ireland": ["ireland", "irish"],
    "scotland": ["scotland", "scottish"],
    "south_africa": ["south africa", "southafrica", "sa english"],
}

# Selection slots: (bucket, required_feature, count)
# Total: 15 clips
SELECTION_SLOTS = [
    ("us", "digits", 1),
    ("us", "apostrophe", 1),
    ("us", "dash", 1),
    ("uk", "quotes", 1),
    ("uk", "comma", 1),
    ("uk", "abbrev", 1),
    ("india", "digits", 1),
    ("india", "comma", 1),
    ("au_nz", "apostrophe", 1),
    ("au_nz", "dash", 1),
    ("ireland", "comma", 1),
    ("scotland", "apostrophe", 1),
    ("south_africa", "digits", 1),
    ("other", "any", 1),  # Unspecified/Other - hard mode candidate 1
    ("other", "any", 1),  # Unspecified/Other - hard mode candidate 2
]


def get_manifest_file() -> Path:
    return fixture_root() / "datasets" / "asr" / DATASET / "manifest.json"


def get_selection_file() -> Path:
    path = get_manifest_file()
    manifest = json.loads(path.read_text(encoding="utf-8"))
    return path.parent / manifest["sample_source"]["file"]


def load_selection() -> list[dict]:
    with get_selection_file().open(encoding="utf-8", newline="") as stream:
        clips = list(csv.DictReader(stream))
    names = set()
    for row in clips:
        key = _clip_id(row)
        reference = row.get("expected_transcript") or row.get("sentence")
        if not key or key in names or not reference or not reference.strip():
            raise ValueError("Missing or duplicate clip identifier or missing reference")
        names.add(key)
    manifest = json.loads(get_manifest_file().read_text(encoding="utf-8"))
    if not clips or len(clips) != manifest["meta"]["sample_count"]:
        raise ValueError("Selection length does not match the manifest")
    return clips


def _clip_id(row: dict) -> str:
    path = (row.get("path") or "").strip()
    name = Path(path).stem if path else (row.get("clip_id") or "").strip()
    if Path(name).name != name:
        raise ValueError("Invalid clip name")
    return name


def compute_sha256(filepath: Path) -> str:
    """Compute SHA256 hash of a file."""
    sha256 = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def compute_selection_hash(seed: str, path: str) -> str:
    """Compute deterministic hash for selection ordering."""
    return hashlib.sha256(f"{seed}{path}".encode()).hexdigest()


def detect_text_features(text: str) -> set[str]:
    """Detect which text features are present in a string."""
    features = set()
    for name, pattern in TEXT_FEATURES.items():
        if pattern.search(text):
            features.add(name)
    return features


def classify_accent(accent_str: str | None) -> str:
    """
    Classify an accent string into a bucket.

    Returns bucket name or "other" if no match.

    Uses word-boundary matching to avoid false positives like
    'Australia' matching 'us'.
    """
    if not accent_str:
        return "other"

    accent_lower = accent_str.lower().strip()
    if not accent_lower:
        return "other"

    # Check buckets in a specific order to avoid false matches
    # (e.g., "australia" contains "us" but should match au_nz)
    # Longer/more specific patterns should be checked first
    bucket_order = ["au_nz", "south_africa", "uk", "us", "india", "ireland", "scotland"]

    for bucket in bucket_order:
        patterns = ACCENT_BUCKETS[bucket]
        for pattern in patterns:
            # Use word boundary matching for short patterns to avoid
            # false matches like "us" in "Australia"
            if len(pattern) <= 3:
                # For short patterns, require word boundaries
                word_pattern = re.compile(r"\b" + re.escape(pattern) + r"\b", re.IGNORECASE)
                if word_pattern.search(accent_lower):
                    return bucket
            else:
                # For longer patterns, substring match is fine
                if pattern in accent_lower:
                    return bucket

    return "other"


def count_words(text: str) -> int:
    """Count words in a text string."""
    return len(text.split())


def is_valid_candidate(example: dict[str, Any]) -> tuple[bool, dict[str, Any] | None]:
    """
    Check if an example meets the selection criteria.

    Args:
        example: HuggingFace dataset example

    Returns:
        Tuple of (is_valid, clip_info_dict or None)
    """
    sentence = example.get("sentence", "")
    if not sentence:
        return False, None

    # Word count check: 5-25 words
    word_count = count_words(sentence)
    if not (5 <= word_count <= 25):
        return False, None

    # Duration check: 3-12 seconds
    audio = example.get("audio", {})
    audio_array = audio.get("array")
    sample_rate = audio.get("sampling_rate", 48000)

    if audio_array is None:
        return False, None

    duration_s = len(audio_array) / sample_rate
    if not (3.0 <= duration_s <= 12.0):
        return False, None

    # Vote quality check: up_votes >= 2, down_votes == 0
    up_votes = example.get("up_votes", 0)
    down_votes = example.get("down_votes", 0)

    # Some entries may not have vote data, be lenient
    if up_votes is not None and down_votes is not None:
        if down_votes > 0:
            return False, None
        if up_votes < 2:
            return False, None

    path = example.get("path", "")
    client_id = example.get("client_id", "")
    accent = example.get("accent", "")

    clip_info = {
        "path": path,
        "client_id": client_id,
        "accent": accent,
        "sentence": sentence,
        "up_votes": up_votes if up_votes is not None else 0,
        "down_votes": down_votes if down_votes is not None else 0,
        "duration_s": round(duration_s, 2),
        "word_count": word_count,
        "text_features": detect_text_features(sentence),
        "accent_bucket": classify_accent(accent),
    }

    return True, clip_info


def generate_selection() -> list[dict[str, Any]]:
    """
    Generate deterministic clip selection from Common Voice.

    Loads the dataset, filters candidates, and selects clips
    deterministically based on accent buckets and text features.

    Returns:
        List of selected clip info dicts
    """
    try:
        from datasets import load_dataset
    except ImportError:
        logger.error("datasets library not installed. Run: pip install datasets")
        sys.exit(1)

    logger.info(f"Loading Common Voice {CV_VERSION} ({CV_CONFIG}) from Hugging Face...")
    logger.info(
        "Note: This requires accepting terms at "
        "https://huggingface.co/datasets/mozilla-foundation/common_voice_17_0"
    )

    try:
        ds = load_dataset(CV_DATASET, CV_CONFIG, split=CV_SPLIT, trust_remote_code=True)
    except Exception as e:
        logger.error(f"Failed to load dataset: {e}")
        logger.error("Make sure you have accepted the terms and are logged in:")
        logger.error("  huggingface-cli login")
        sys.exit(1)

    logger.info(f"Dataset loaded with {len(ds)} examples")

    # First pass: collect all valid candidates
    logger.info("Filtering candidates...")
    candidates: list[dict[str, Any]] = []

    for i, example in enumerate(ds):
        if i % 10000 == 0:
            logger.debug(f"Processing example {i}...")

        is_valid, clip_info = is_valid_candidate(example)
        if is_valid and clip_info:
            candidates.append(clip_info)

    logger.info(f"Found {len(candidates)} valid candidates")

    # Group candidates by accent bucket
    by_bucket: dict[str, list[dict[str, Any]]] = {bucket: [] for bucket in ACCENT_BUCKETS}
    by_bucket["other"] = []

    for clip in candidates:
        bucket = clip["accent_bucket"]
        by_bucket[bucket].append(clip)

    for bucket, clips in by_bucket.items():
        logger.info(f"  {bucket}: {len(clips)} candidates")

    # Sort each bucket by deterministic hash
    for bucket in by_bucket:
        by_bucket[bucket].sort(key=lambda c: compute_selection_hash(SELECTION_SEED, c["path"]))

    # Select clips for each slot
    selected: list[dict[str, Any]] = []
    used_client_ids: set[str] = set()

    for slot_idx, (bucket, required_feature, count) in enumerate(SELECTION_SLOTS):
        bucket_candidates = by_bucket.get(bucket, [])

        for _ in range(count):
            found = False
            for clip in bucket_candidates:
                # Skip if speaker already used
                if clip["client_id"] in used_client_ids:
                    continue

                # Check feature requirement
                if required_feature != "any":
                    if required_feature not in clip["text_features"]:
                        continue

                # Found a match
                clip_with_slot = {
                    "slot_bucket": bucket,
                    "slot_feature": required_feature,
                    **clip,
                }
                selected.append(clip_with_slot)
                used_client_ids.add(clip["client_id"])
                bucket_candidates.remove(clip)
                found = True
                logger.info(
                    f"Slot {slot_idx + 1} ({bucket}/{required_feature}): selected {clip['path']}"
                )
                break

            if not found:
                logger.warning(
                    f"Slot {slot_idx + 1} ({bucket}/{required_feature}): "
                    f"no matching candidate found"
                )

    logger.info(f"Selected {len(selected)} clips")
    return selected


def write_selection_csv(clips: list[dict[str, Any]], output_path: Path) -> None:
    """
    Write selection to CSV file.

    Args:
        clips: List of selected clip info dicts
        output_path: Path to write CSV
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "slot_bucket",
        "slot_feature",
        "path",
        "accent",
        "sentence",
        "up_votes",
        "down_votes",
        "duration_s",
    ]

    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for clip in clips:
            writer.writerow(clip)

    logger.info(f"Wrote selection to {output_path}")


def stage_clips(output_dir: Path, verify: bool = False) -> dict:
    """
    Stage Common Voice clips to local cache.

    Args:
        output_dir: Directory to save audio files
        verify: If True, only verify existing files without downloading

    Returns:
        Dict with staging results including any errors
    """
    selection = load_selection()
    results: dict[str, list] = {"staged": [], "verified": [], "errors": [], "skipped": []}
    metadata = json.loads(get_manifest_file().read_text(encoding="utf-8"))
    hashes = metadata["sample_source"].get("audio_sha256")

    if verify:
        for clip in selection:
            key = _clip_id(clip)
            audio = output_dir / f"{key}.wav"
            if not audio.is_file():
                original = clip.get("path") or f"{key}.mp3"
                audio = output_dir / Path(original).name
            if not audio.is_file() or not audio.stat().st_size:
                results["errors"].append({"clip_id": key, "error": "missing_or_empty_file"})
                continue
            digest = compute_sha256(audio)
            if hashes is not None and digest != hashes.get(key):
                results["errors"].append({"clip_id": key, "error": "hash_mismatch"})
                continue
            results["verified"].append({"clip_id": key, "sha256": digest})
        return results

    if any(not row.get("path") for row in selection):
        raise ValueError(
            "Example clip IDs are local placeholders. Use --verify for local audio or "
            "supply a selection with licensed provider paths before downloading."
        )
    from datasets import load_dataset

    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Loading Common Voice {CV_VERSION} ({CV_CONFIG}) from Hugging Face...")
    logger.info(
        "Note: This requires accepting terms at "
        "https://huggingface.co/datasets/mozilla-foundation/common_voice_17_0"
    )

    try:
        # Load dataset (this will prompt for auth if needed)
        ds = load_dataset(CV_DATASET, CV_CONFIG, split=CV_SPLIT, trust_remote_code=True)
    except Exception as e:
        logger.error(f"Failed to load dataset: {e}")
        logger.error("Make sure you have accepted the terms and are logged in:")
        logger.error("  huggingface-cli login")
        sys.exit(1)

    # Create index by path for quick lookup
    # Support both old clip_id and new path column
    clip_paths = set()
    for clip in selection:
        clip_path = clip["path"]
        if clip_path:
            # Store both full path and just the filename for matching
            clip_paths.add(clip_path)
            clip_paths.add(Path(clip_path).name)

    logger.info(f"Searching for {len(selection)} selected clips...")

    found_count = 0
    for example in ds:
        path = example.get("path", "")
        clip_name = Path(path).name if path else ""

        # Match by full path or just filename
        if path in clip_paths or clip_name in clip_paths:
            # Save audio
            audio = example.get("audio", {})
            audio_array = audio.get("array")
            sample_rate = audio.get("sampling_rate", 48000)

            if audio_array is not None:
                # Save as WAV for consistency
                output_path = output_dir / (Path(clip_name).stem + ".wav")

                try:
                    import soundfile as sf

                    with tempfile.TemporaryDirectory(dir=output_dir) as temp:
                        staged = Path(temp) / output_path.name
                        sf.write(staged, audio_array, sample_rate)
                        sha256 = compute_sha256(staged)
                        if hashes is not None and hashes.get(output_path.stem) != sha256:
                            raise ValueError("Staged clip hash mismatch")
                        staged.replace(output_path)
                    results["staged"].append(
                        {
                            "clip_id": clip_name,
                            "path": path,
                            "output_path": str(output_path),
                            "sha256": sha256,
                            "sample_rate": sample_rate,
                        }
                    )
                    found_count += 1
                    logger.info(f"Staged: {clip_name} -> {output_path}")
                except Exception as e:
                    results["errors"].append({"clip_id": clip_name, "error": str(e)})

            if found_count >= len(selection):
                break

    # Report any clips not found
    found_paths = {r.get("path", r.get("clip_id", "")) for r in results["staged"]}
    found_names = {Path(p).name for p in found_paths if p}

    for clip in selection:
        clip_path = clip["path"]
        clip_name = Path(clip_path).name if clip_path else ""

        if clip_path not in found_paths and clip_name not in found_names:
            if clip_name not in [e["clip_id"] for e in results["errors"]]:
                results["skipped"].append({"clip_id": clip_name, "reason": "not_found_in_dataset"})

    return results


def update_manifest_with_hashes(results: dict) -> None:
    """Record only portable hashes, after all selected local files pass validation."""
    manifest_file = get_manifest_file()
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    hashes = {_clip_id(clip): clip["sha256"] for clip in results["staged"] + results["verified"]}
    if (
        results["errors"]
        or results["skipped"]
        or set(hashes) != {_clip_id(row) for row in load_selection()}
    ):
        raise ValueError("Refusing to replace a complete selection with a partial one")
    manifest["sample_source"]["audio_sha256"] = hashes
    with tempfile.TemporaryDirectory(dir=manifest_file.parent) as temp:
        replacement = Path(temp) / manifest_file.name
        replacement.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        replacement.replace(manifest_file)


def main() -> int:
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Stage Common Voice smoke slice for ASR benchmarking"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=get_cache_dir() / DATASET,
        help="Directory for the selected recordings in the benchmark cache",
    )
    parser.add_argument(
        "--verify", action="store_true", help="Only verify existing files, don't download"
    )
    parser.add_argument(
        "--update-manifest",
        action="store_true",
        help="Update manifest.json with SHA256 hashes after staging",
    )
    parser.add_argument(
        "--generate-selection",
        action="store_true",
        help="Generate deterministic clip selection from Common Voice metadata",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable verbose logging")

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s: %(message)s"
    )

    # Generate selection mode
    if args.generate_selection:
        logger.info("Common Voice Clip Selection Generator")
        logger.info(f"  Version: {CV_VERSION}")
        logger.info(f"  Seed: {SELECTION_SEED}")

        clips = generate_selection()
        output_path = get_selection_file()
        write_selection_csv(clips, output_path)

        # Print summary
        print("\n" + "=" * 60)
        print("SELECTION SUMMARY")
        print("=" * 60)
        print(f"Total clips: {len(clips)}")
        print(f"Output file: {output_path}")
        print("\nBy accent bucket:")
        bucket_counts: dict[str, int] = {}
        for clip in clips:
            bucket = clip["slot_bucket"]
            bucket_counts[bucket] = bucket_counts.get(bucket, 0) + 1
        for bucket, count in sorted(bucket_counts.items()):
            print(f"  {bucket}: {count}")

        return 0

    # Staging mode
    logger.info("Common Voice Smoke Slice Staging")
    logger.info(f"  Version: {CV_VERSION}")
    logger.info(f"  Output: {args.output_dir}")
    logger.info(f"  Mode: {'verify' if args.verify else 'download'}")

    try:
        results = stage_clips(args.output_dir, verify=args.verify)
        if args.update_manifest and not (results["errors"] or results["skipped"]):
            update_manifest_with_hashes(results)
    except (OSError, KeyError, TypeError, ValueError, ImportError) as exc:
        logger.error("Cannot stage the selection. %s", exc)
        return 1

    # Print summary
    print("\n" + "=" * 60)
    print("STAGING SUMMARY")
    print("=" * 60)
    print(f"Staged:   {len(results['staged'])}")
    print(f"Verified: {len(results['verified'])}")
    print(f"Errors:   {len(results['errors'])}")
    print(f"Skipped:  {len(results['skipped'])}")

    if results["errors"]:
        print("\nErrors:")
        for err in results["errors"]:
            print(f"  - {err['clip_id']}: {err['error']}")

    if results["skipped"]:
        print("\nSkipped:")
        for skip in results["skipped"]:
            print(f"  - {skip['clip_id']}: {skip['reason']}")

    if results["errors"] or results["skipped"]:
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
