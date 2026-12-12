"""Benchmark dataset management for evaluation and quality measurement.

This module provides infrastructure for working with public benchmark datasets
like AMI Meeting Corpus, IEMOCAP, LibriCSS, etc. for evaluating:
- Speaker diarization quality (DER)
- Emotion recognition accuracy
- LLM-based task quality (summaries, action items, QA)

Datasets are expected to be manually staged under:
    $SLOWER_WHISPER_CACHE_ROOT/benchmarks (default: ~/.cache/slower-whisper/benchmarks)

Each dataset should be placed in its own subdirectory with a documented structure.
See docs/AMI_SETUP.md, docs/IEMOCAP_SETUP.md, docs/LIBRICSS_SETUP.md for setup instructions.

Environment variables respected:
- SLOWER_WHISPER_CACHE_ROOT: Root cache directory
- SLOWER_WHISPER_BENCHMARKS: Override benchmarks cache location
"""

from __future__ import annotations

import csv
import json
import logging
import os
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from transcription.cache import CachePaths

from .benchmark.recordings import (
    AUDIO_SUFFIXES,
    ami_root,
    dialogue_labels,
    read_rttm,
    recordings,
    validate_turns,
)

logger = logging.getLogger(__name__)


@dataclass
class EvalSample:
    """A single evaluation sample from a benchmark dataset.

    Attributes:
        dataset: Dataset name (e.g., "ami", "iemocap", "libricss")
        id: Unique sample identifier within the dataset
        audio_path: Path to audio file
        reference_transcript: Ground truth transcript text (optional)
        reference_summary: Ground truth summary (optional)
        reference_speakers: Ground truth speaker diarization (optional)
            Format: list of dicts with keys: speaker_id, start, end
        reference_emotions: Ground truth emotion labels (optional)
            Format: list of emotion labels per segment
        metadata: Additional dataset-specific metadata
    """

    dataset: str
    id: str
    audio_path: Path
    reference_transcript: str | None = None
    reference_summary: str | None = None
    reference_speakers: list[dict[str, Any]] | None = None
    reference_emotions: list[str] | None = None
    metadata: dict[str, Any] | None = None


def benchmark_fixtures() -> Path:
    """Versioned manifests and fixtures can be staged separately from external corpora."""
    override = os.environ.get("SLOWER_WHISPER_BENCHMARK_FIXTURES")
    return Path(override).expanduser() if override else Path(__file__).parent.parent / "benchmarks"


def get_benchmarks_root() -> Path:
    """Get the benchmarks cache directory.

    Returns:
        Path to benchmarks cache directory

    Example:
        >>> root = get_benchmarks_root()
        >>> ami_dir = root / "ami"
    """
    # Respect SLOWER_WHISPER_BENCHMARKS if set, otherwise use cache root
    if benchmarks_override := os.environ.get("SLOWER_WHISPER_BENCHMARKS"):
        return Path(benchmarks_override).expanduser()

    paths = CachePaths.from_env()
    return paths.benchmarks_root


def iter_ami_meetings(
    split: str = "test",
    limit: int | None = None,
    require_summary: bool = False,
) -> Iterable[EvalSample]:
    """Read headset WAV/RTTM pairs or a local selection with JSON annotations.

    The semantic track reads the legacy annotated layout even if both are present.
    See docs/AMI_SETUP.md for the split and filename conventions.
    """
    root = ami_root(get_benchmarks_root(), annotated=require_summary)
    count = 0
    if limit is not None and limit < 0:
        raise ValueError("Sample limit cannot be negative")
    if limit == 0:
        return
    for meeting_id, audio in recordings(root, split, None if require_summary else limit):
        annotation = root / "annotations" / f"{meeting_id}.json"
        data = json.loads(annotation.read_text(encoding="utf-8")) if annotation.is_file() else {}
        if not isinstance(data, dict):
            raise ValueError(f"Invalid AMI annotations for {meeting_id}")
        if require_summary and not data.get("summary"):
            continue
        rttm = root / "rttm" / f"{meeting_id}.rttm"
        speakers = None
        if not require_summary:
            if rttm.is_file():
                speakers = read_rttm(rttm, meeting_id)
            elif data.get("speakers"):
                speakers = validate_turns(data["speakers"], meeting_id)
        yield EvalSample(
            dataset="ami",
            id=meeting_id,
            audio_path=audio,
            reference_transcript=data.get("transcript"),
            reference_summary=data.get("summary"),
            reference_speakers=speakers,
            metadata=data.get("metadata", {}),
        )
        count += 1
        if count == limit:
            return


def iter_iemocap_clips(
    session: str | None = None,
    limit: int | None = None,
) -> Iterable[EvalSample]:
    """Iterate over IEMOCAP emotion recognition samples.

    IEMOCAP should be manually staged under benchmarks_root/iemocap/ following
    the structure documented in docs/IEMOCAP_SETUP.md.

    Expected structure:
        benchmarks_root/iemocap/
            Session1/
                sentences/wav/...
                dialog/EmoEvaluation/...
            Session2/
            ...

    Args:
        session: Specific session to load ("Session1" through "Session5", or None for all)
        limit: Maximum number of samples to return (None = all)

    Yields:
        EvalSample objects with IEMOCAP clip data

    Raises:
        FileNotFoundError: If IEMOCAP directory not found

    Example:
        >>> for sample in iter_iemocap_clips(session="Session1", limit=10):
        ...     print(f"Clip {sample.id}: {sample.reference_emotions}")
    """
    root = get_benchmarks_root() / "iemocap"
    if not root.exists():
        raise FileNotFoundError(
            f"IEMOCAP dataset not found at {root}.\n"
            f"Please see docs/IEMOCAP_SETUP.md for setup instructions."
        )

    sessions = [session] if session else [f"Session{i}" for i in range(1, 6)]
    count = 0

    for sess in sessions:
        sess_dir = root / sess
        if not sess_dir.exists():
            continue

        wav_dir = sess_dir / "sentences" / "wav"
        eval_dir = sess_dir / "dialog" / "EmoEvaluation"

        if not wav_dir.exists():
            continue

        # Scan WAV files and match to emotion annotations
        last_dialog = None
        labels: dict[str, str] = {}
        for wav_file in sorted(wav_dir.rglob("*.wav")):
            if count == limit:
                return
            clip_id = wav_file.stem
            dialog_id = clip_id.rsplit("_", 1)[0]
            if dialog_id != last_dialog:
                labels = dialogue_labels(eval_dir / f"{dialog_id}.txt")
                last_dialog = dialog_id
            if labels.get(clip_id) == "xxx":
                # An explicit lack of annotator consensus is not a class.
                continue
            yield EvalSample(
                dataset="iemocap",
                id=clip_id,
                audio_path=wav_file,
                reference_emotions=[labels[clip_id]] if clip_id in labels else None,
                metadata={"session": sess, "dialog_id": dialog_id},
            )
            count += 1


def _librispeech_chapter(directory: Path) -> dict[str, str]:
    """Validate the selected chapter before yielding any of its recordings."""
    prefix = f"{directory.parent.name}-{directory.name}"
    references = directory / f"{prefix}.trans.txt"
    if not references.is_file():
        raise ValueError(f"Missing LibriSpeech references for {prefix}")
    utterances: dict[str, str] = {}
    for number, row in enumerate(references.read_text(encoding="utf-8").splitlines(), 1):
        fields = row.split(maxsplit=1)
        if (
            len(fields) != 2
            or not re.fullmatch(rf"{re.escape(prefix)}-[0-9]+", fields[0])
            or fields[0] in utterances
        ):
            raise ValueError(f"Invalid or duplicate reference at {references.name} line {number}")
        utterances[fields[0]] = fields[1].strip()
    if not utterances or utterances.keys() != {
        path.stem for path in directory.glob("*.flac") if path.is_file()
    }:
        raise ValueError(f"Unpaired LibriSpeech audio or references for {prefix}")
    return utterances


def iter_librispeech(
    split: str = "dev-clean",
    limit: int | None = None,
) -> Iterable[EvalSample]:
    """Iterate over LibriSpeech ASR evaluation samples.

    LibriSpeech is a large corpus of read English speech (1000 hours) derived from
    LibriVox audiobooks. It's the gold standard for evaluating ASR accuracy (WER).

    The dataset should be manually downloaded and staged under:
        benchmarks_root/librispeech/LibriSpeech/<split>/

    Download instructions:
        LibriSpeech is available from OpenSLR (www.openslr.org/12):

        # Recommended subsets for evaluation (sorted by size):
        # dev-clean (337 MB): Clean dev set, 5.4 hours
        wget https://www.openslr.org/resources/12/dev-clean.tar.gz

        # test-clean (346 MB): Clean test set, 5.4 hours
        wget https://www.openslr.org/resources/12/test-clean.tar.gz

        # dev-other (314 MB): Challenging dev set, 5.3 hours
        wget https://www.openslr.org/resources/12/dev-other.tar.gz

        # test-other (328 MB): Challenging test set, 5.1 hours
        wget https://www.openslr.org/resources/12/test-other.tar.gz

        # Extract to benchmarks directory:
        tar -xzf dev-clean.tar.gz -C ~/.cache/slower-whisper/benchmarks/librispeech/

        This creates the expected structure:
            benchmarks_root/librispeech/LibriSpeech/dev-clean/...

        For WER evaluation, dev-clean and test-clean are recommended (high quality audio).
        For robustness testing, use dev-other and test-other (noisy conditions).

    Expected directory structure:
        benchmarks_root/librispeech/
            LibriSpeech/
                dev-clean/
                    <speaker_id>/
                        <chapter_id>/
                            <speaker_id>-<chapter_id>.trans.txt
                            <speaker_id>-<chapter_id>-<utterance_id>.flac
                            ...

    Args:
        split: Dataset split to load. Options:
            - "dev-clean": Development set, clean speech (default)
            - "test-clean": Test set, clean speech
            - "dev-other": Development set, challenging conditions
            - "test-other": Test set, challenging conditions
            - "train-clean-100": Training subset, 100h clean (for reference)
            - "train-clean-360": Training subset, 360h clean
            - "train-other-500": Training subset, 500h other
        limit: Maximum number of samples to return (None = all)

    Yields:
        EvalSample objects with:
            - dataset="librispeech"
            - id="{speaker_id}-{chapter_id}-{utterance_id}"
            - audio_path: Path to .flac file
            - reference_transcript: Ground truth text
            - metadata: {"split": split, "speaker_id": ..., "chapter_id": ...}

    Raises:
        FileNotFoundError: If LibriSpeech split directory not found

    Example:
        >>> # Evaluate first 10 dev-clean samples
        >>> for sample in iter_librispeech(split="dev-clean", limit=10):
        ...     print(f"{sample.id}: {sample.reference_transcript[:50]}...")

        >>> # Evaluate all test-clean samples
        >>> for sample in iter_librispeech(split="test-clean"):
        ...     wer = evaluate_wer(sample.audio_path, sample.reference_transcript)
    """
    root = get_benchmarks_root() / "librispeech" / "LibriSpeech" / split
    if not root.exists():
        raise FileNotFoundError(
            f"LibriSpeech split '{split}' not found at {root}.\n"
            f"Please download from OpenSLR and extract:\n"
            f"  wget https://www.openslr.org/resources/12/{split}.tar.gz\n"
            f"  tar -xzf {split}.tar.gz -C {get_benchmarks_root()}/librispeech/\n\n"
            f"See docstring of iter_librispeech() for complete setup instructions."
        )

    if limit is not None and limit < 0:
        raise ValueError("Sample limit cannot be negative")
    if limit == 0:
        return
    count = 0
    for speaker in sorted(root.iterdir()):
        if not speaker.is_dir() or not speaker.name.isdigit():
            continue
        for chapter in sorted(speaker.iterdir()):
            if not chapter.is_dir() or not chapter.name.isdigit():
                continue
            for utterance, text in _librispeech_chapter(chapter).items():
                yield EvalSample(
                    dataset="librispeech",
                    id=utterance,
                    audio_path=chapter / f"{utterance}.flac",
                    reference_transcript=text,
                    metadata={
                        "split": split,
                        "speaker_id": speaker.name,
                        "chapter_id": chapter.name,
                    },
                )
                count += 1
                if count == limit:
                    return


def iter_commonvoice(
    subset: str = "en_smoke",
    limit: int | None = None,
    validate_only: bool = False,
) -> Iterable[EvalSample]:
    """Iterate over Common Voice dataset samples from a manifest file.

    This function reads samples from a JSON manifest file located at:
        benchmarks/datasets/asr/commonvoice_{subset}/manifest.json

    The manifest should follow the standard benchmark manifest schema with
    a "samples" array containing sample definitions. If the samples array
    is empty and sample_source.method is "selection_file", samples are
    loaded from the referenced selection CSV file instead.

    Args:
        subset: Common Voice subset identifier (e.g., "en_smoke")
        limit: Maximum number of samples to return (None = all)
        validate_only: When True, skip audio file existence checks (for dry-run mode)

    Yields:
        EvalSample objects with:
            - dataset="commonvoice"
            - id=sample["id"]
            - audio_path: Resolved path to audio file
            - reference_transcript: Ground truth text
            - metadata: Additional sample metadata

    Raises:
        FileNotFoundError: If manifest file not found

    Example:
        >>> for sample in iter_commonvoice(subset="en_smoke", limit=5):
        ...     print(f"{sample.id}: {sample.reference_transcript[:50]}...")
    """
    # Manifest is in the project benchmarks directory, not the cache
    # Look relative to this module's location
    manifest_path = (
        benchmark_fixtures() / "datasets" / "asr" / f"commonvoice_{subset}" / "manifest.json"
    )

    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Common Voice manifest not found at {manifest_path}.\n"
            f"Please ensure the manifest file exists for subset '{subset}'."
        )

    with open(manifest_path, encoding="utf-8") as f:
        manifest = json.load(f)

    samples = manifest.get("samples", [])

    # Check for selection_file sample_source when samples is empty
    sample_source = manifest.get("sample_source", {})
    if sample_source.get("method") == "selection_file" and not samples:
        # Load samples from selection.csv
        selection_filename = sample_source.get("file", "selection.csv")
        selection_path = manifest_path.parent / selection_filename

        if not selection_path.exists():
            raise FileNotFoundError(
                f"Selection file not found at {selection_path}.\n"
                f"The manifest references sample_source.file='{selection_filename}' "
                f"but the file does not exist."
            )

        yield from _iter_commonvoice_from_selection(
            manifest_path=manifest_path,
            selection_path=selection_path,
            subset=subset,
            manifest=manifest,
            limit=limit,
            validate_only=validate_only,
        )
        return

    if not samples:
        logger.warning(f"No samples found in Common Voice manifest: {manifest_path}")
        return

    count = 0
    for sample in samples:
        if limit is not None and count >= limit:
            return

        sample_id = sample.get("id")
        audio_rel = sample.get("audio")
        reference = sample.get("reference_transcript")

        if not sample_id or not audio_rel or not reference:
            raise ValueError("Missing Common Voice identifier, audio or transcript")
        audio_path = (manifest_path.parent / audio_rel).resolve()
        if not validate_only and not audio_path.is_file():
            raise FileNotFoundError(f"Missing Common Voice audio for {sample_id}")

        yield EvalSample(
            dataset="commonvoice",
            id=sample_id,
            audio_path=audio_path,
            reference_transcript=reference,
            metadata={
                "subset": subset,
                "language": sample.get("language", "en"),
                "duration_s": sample.get("duration_s"),
                "source": sample.get("source"),
                "profile": sample.get("profile"),
            },
        )
        count += 1


def _iter_commonvoice_from_selection(
    manifest_path: Path,
    selection_path: Path,
    subset: str,
    manifest: dict[str, Any],
    limit: int | None = None,
    validate_only: bool = False,
) -> Iterable[EvalSample]:
    """Load Common Voice samples from a selection CSV file.

    The selection CSV is expected to have columns (supports two formats):

    New format (from --generate-selection):
        - path: Audio file path/name from Common Voice (e.g., "common_voice_en_12345.mp3")
        - sentence: Reference transcript text
        - accent: Speaker accent (optional)
        - duration_s: Audio duration in seconds (optional)
        - slot_bucket: Selection bucket (optional)
        - slot_feature: Selection feature (optional)

    Old format (legacy):
        - clip_id: Sample identifier
        - expected_transcript: Reference transcript text

    Audio files are looked up in the cache directory:
        ~/.cache/slower-whisper/benchmarks/commonvoice_{subset}/

    Args:
        manifest_path: Path to the manifest.json file
        selection_path: Path to the selection.csv file
        subset: Common Voice subset identifier
        manifest: Parsed manifest dictionary
        limit: Maximum number of samples to return
        validate_only: When True, skip audio file existence checks

    Yields:
        EvalSample objects
    """
    # Audio files are staged to cache directory
    cache_root = get_benchmarks_root()
    audio_dir = cache_root / f"commonvoice_{subset}"

    # Get audio format from manifest for file extension
    audio_format = manifest.get("audio_format", {})
    audio_encoding = audio_format.get("encoding", "mp3")

    count = 0
    with open(selection_path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if limit is not None and count >= limit:
                return

            # Support both new format (path) and old format (clip_id)
            clip_path = row.get("path", "").strip()
            clip_id = row.get("clip_id", "").strip()

            if clip_path:
                # New format: extract filename from path, remove extension for ID
                clip_filename = Path(clip_path).name
                clip_id = Path(clip_filename).stem  # Remove .mp3 extension
            elif not clip_id:
                raise ValueError(f"Missing Common Voice identifier on line {reader.line_num}")

            # Reference transcript can be in 'expected_transcript' or 'sentence'
            reference = row.get("expected_transcript") or row.get("sentence", "")
            reference = reference.strip() if reference else None

            # Build audio path
            # Staged audio is converted to WAV, so try .wav first, then original format
            if clip_path:
                # New format: use the original filename but try .wav extension first
                audio_filename_wav = Path(clip_path).stem + ".wav"
                audio_filename_orig = Path(clip_path).name
            else:
                # Old format: build from clip_id
                audio_filename_wav = f"{clip_id}.wav"
                audio_filename_orig = f"{clip_id}.{audio_encoding}"

            # Try WAV first (staging converts to WAV), then original format
            audio_path = audio_dir / audio_filename_wav
            if not audio_path.exists():
                audio_path = audio_dir / audio_filename_orig

            if not reference:
                raise ValueError(f"Missing Common Voice transcript for {clip_id}")
            if not validate_only and not audio_path.is_file():
                raise FileNotFoundError(f"Missing Common Voice audio for {clip_id}")

            hashes = manifest.get("sample_source", {}).get("audio_sha256")
            if hashes is not None and audio_path.is_file():
                from .benchmark.manifests import verified_file

                verified_file(audio_path, hashes.get(clip_id))
            duration_s = None
            if duration_str := row.get("duration_s", "").strip():
                try:
                    duration_s = float(duration_str)
                except ValueError:
                    pass

            yield EvalSample(
                dataset="commonvoice",
                id=clip_id,
                audio_path=audio_path,
                reference_transcript=reference,
                metadata={
                    "subset": subset,
                    "language": manifest.get("meta", {}).get("language", "en"),
                    "duration_s": duration_s,
                    "accent": row.get("accent", "").strip() or None,
                    "notes": row.get("notes", "").strip() or None,
                    "slot_bucket": row.get("slot_bucket", "").strip() or None,
                    "slot_feature": row.get("slot_feature", "").strip() or None,
                    "source": "selection_file",
                },
            )
            count += 1


def iter_smoke(
    track: str, dataset: str = "smoke", limit: int | None = None
) -> Iterable[EvalSample]:
    """Read the exact selected files and verify their digests before any inference."""
    from .benchmark.manifests import load_manifest, manifest_location, verified_file

    path = manifest_location(track, dataset, "smoke")
    if path is None:
        raise ValueError(f"No smoke manifest for {track}/{dataset}")
    manifest = load_manifest(path)
    family = manifest["track"]
    if limit is not None and limit < 0:
        raise ValueError("Sample limit cannot be negative")
    for item in manifest["samples"][:limit]:
        key = item["id"]
        audio = verified_file(
            path.parent / item["audio"], item.get("sha256") or item.get("audio_sha256")
        )
        speakers = None
        emotions = None
        if family == "diarization":
            rttm = verified_file(path.parent / item["reference_rttm"], item["rttm_sha256"])
            speakers = read_rttm(rttm, key)
        elif family == "emotion":
            emotions = [item["emotion_label"]]
        elif not item.get("reference_transcript"):
            raise ValueError(f"Missing transcript for {key}")
        yield EvalSample(
            dataset="smoke" if family == "asr" else manifest["id"],
            id=key,
            audio_path=audio,
            reference_transcript=item.get("reference_transcript"),
            reference_speakers=speakers,
            reference_emotions=emotions,
            metadata={
                name: item.get(name)
                for name in (
                    "language",
                    "duration_s",
                    "source",
                    "profile",
                    "notes",
                    "expected_speaker_count",
                )
            },
        )


def iter_smoke_asr(limit: int | None = None) -> Iterable[EvalSample]:
    """Iterate over speech transcription fixtures in manifest order."""
    return iter_smoke("asr", limit=limit)


def iter_smoke_diarization(limit: int | None = None) -> Iterable[EvalSample]:
    """Iterate over speech-based diarization smoke samples."""
    return iter_smoke("diarization", limit=limit)


def iter_smoke_diarization_tones(limit: int | None = None) -> Iterable[EvalSample]:
    """Iterate over legacy tone-based diarization smoke samples."""
    return iter_smoke("diarization", "smoke_tones", limit)


def _iter_recordings(
    dataset: str, root: Path, split: str, limit: int | None
) -> Iterable[EvalSample]:
    suffixes = AUDIO_SUFFIXES if dataset == "libricss" else (".wav",)
    for key, audio in recordings(root, split, limit, suffixes=suffixes):
        metadata: dict[str, Any] = {"split": split}
        if dataset == "callhome":
            metadata["expected_speaker_count"] = 2
        yield EvalSample(
            dataset=dataset,
            id=key,
            audio_path=audio,
            reference_speakers=read_rttm(root / "rttm" / f"{key}.rttm", key),
            metadata=metadata,
        )


def iter_callhome(split: str = "test", limit: int | None = None) -> Iterable[EvalSample]:
    """Read locally licensed CALLHOME English recordings and per-call RTTM files."""
    root = get_benchmarks_root() / "diarization" / "callhome-english"
    return _iter_recordings("callhome", root, split, limit)


def iter_libricss(split: str = "test", limit: int | None = None) -> Iterable[EvalSample]:
    """Read prepared LibriCSS recordings and per-recording RTTM files."""
    return _iter_recordings("libricss", get_benchmarks_root() / "libricss", split, limit)


def list_available_benchmarks() -> dict[str, dict[str, Any]]:
    """Report staging status separately from availability of the manifest itself."""
    from .benchmark.inventory import list_datasets

    return list_datasets()
