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

import logging
import os
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from transcription.cache import CachePaths

from .benchmark.recordings import (
    AUDIO_SUFFIXES,
    EmotionReference,
    ami_root,
    dialogue_references,
    read_ami_annotation,
    read_rttm,
    recordings,
    validate_turns,
)

if TYPE_CHECKING:
    from .benchmark.conversations import Conversation

logger = logging.getLogger(__name__)


@dataclass
class EvalSample:
    """A single evaluation sample from a benchmark dataset.

    Attributes:
        dataset: Dataset name (e.g., "ami", "iemocap", "libricss")
        id: Unique sample identifier within the dataset
        audio_path: Path to audio file, absent for transcript-only selections
        reference_transcript: Ground truth transcript text (optional)
        reference_summary: Ground truth summary (optional)
        reference_speakers: Ground truth speaker diarization (optional)
            Format: list of dicts with keys: speaker_id, start, end
        reference_emotions: Ground truth emotion labels (optional)
            Format: list of emotion labels per segment
        metadata: Additional dataset-specific metadata
        conversation: Verified transcript and paired semantic labels, if staged together
    """

    dataset: str
    id: str
    audio_path: Path | None
    reference_transcript: str | None = None
    reference_summary: str | None = None
    reference_speakers: list[dict[str, Any]] | None = None
    reference_emotions: list[str] | None = None
    metadata: dict[str, Any] | None = None
    conversation: Conversation | None = None

    def require_audio(self) -> Path:
        """Audio tracks must never silently treat a transcript as a recording."""
        if self.audio_path is None:
            raise ValueError(f"Missing audio for {self.id}")
        return self.audio_path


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
    *,
    audio_only: bool = False,
) -> Iterable[EvalSample]:
    """Read headset WAV/RTTM pairs or a local selection with JSON annotations.

    The semantic track reads the legacy annotated layout even if both are present.
    See docs/AMI_SETUP.md for the split and filename conventions.
    """
    if audio_only and require_summary:
        raise ValueError("Summary evaluation requires annotations")
    root = ami_root(get_benchmarks_root(), annotated=require_summary)
    if limit == 0:
        return
    for meeting_id, audio in recordings(root, split, limit):
        if audio_only:
            yield EvalSample(dataset="ami", id=meeting_id, audio_path=audio)
            continue
        annotation = root / "annotations" / f"{meeting_id}.json"
        data = read_ami_annotation(annotation)[0] if annotation.is_file() else {}
        if require_summary and not (data.get("summary") or "").strip():
            raise ValueError(f"Missing reference summary for {meeting_id}")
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
        labels: dict[str, EmotionReference] = {}
        for wav_file in sorted(wav_dir.rglob("*.wav")):
            if count == limit:
                return
            clip_id = wav_file.stem
            dialog_id = clip_id.rsplit("_", 1)[0]
            if dialog_id != last_dialog:
                labels = dialogue_references(eval_dir / f"{dialog_id}.txt")
                last_dialog = dialog_id
            reference = labels.get(clip_id)
            if reference and reference.label == "xxx":
                # An explicit lack of annotator consensus is not a class.
                continue
            yield EvalSample(
                dataset="iemocap",
                id=clip_id,
                audio_path=wav_file,
                reference_emotions=[reference.label] if reference else None,
                metadata={
                    "session": sess,
                    "dialog_id": dialog_id,
                    "ratings": reference.ratings if reference else None,
                },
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
    from .benchmark.common_voice import read_selection

    dataset = f"commonvoice_{subset}"
    path = benchmark_fixtures() / "datasets" / "asr" / dataset / "manifest.json"
    yield from read_selection(path, get_benchmarks_root() / dataset, subset, limit, validate_only)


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
        if family == "semantic":
            from .benchmark.conversations import read_conversation

            yield read_conversation(path.parent, item)
            continue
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
