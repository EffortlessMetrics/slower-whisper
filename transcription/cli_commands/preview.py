"""Read-only batch previews. No normalization, device discovery, inference or writes."""

from __future__ import annotations

import json
import math
import struct
import subprocess
import wave
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from .. import _batch_plan, audio_io, writers
from ..config import EnrichmentConfig, Paths, TranscriptionConfig
from ..exceptions import ConfigurationError


@dataclass(frozen=True, slots=True)
class _Entry:
    source: Path
    action: str
    audio: Path | None = None
    error: str | None = None


def _duration(path: Path) -> float | None:
    """Use the WAV header first. Other local formats need only an ffprobe metadata query."""
    try:
        with wave.open(str(path), "rb") as audio:
            return audio.getnframes() / audio.getframerate()
    except (OSError, EOFError, wave.Error, struct.error, ZeroDivisionError):
        pass

    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-protocol_whitelist",
                "file",
                "-select_streams",
                "a:0",
                "-show_entries",
                "stream=duration:format=duration",
                "-of",
                "json",
                "-i",
                str(path.absolute()),
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=10,
            check=True,
        )
        info = json.loads(result.stdout)
        streams = info.get("streams") if isinstance(info, dict) else None
        if not isinstance(streams, list) or not streams:
            return None
        for record in (streams[0], info.get("format", {})):
            try:
                seconds = float(record["duration"])
            except (KeyError, TypeError, ValueError):
                continue
            if math.isfinite(seconds) and seconds >= 0:
                return seconds
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    return None


def _transcription(paths: Paths, config: TranscriptionConfig) -> Iterator[_Entry]:
    raw = _batch_plan.raw_sources_by_stem(paths)
    raw_base = paths.raw_dir.resolve()
    norm_base = paths.norm_dir.resolve()
    targets = {paths.norm_dir / f"{source.stem}.wav": source for source in raw.values()}
    for wav in _batch_plan.normalized_inputs(paths, targets):
        source = targets.get(wav, wav)
        normalize = source != wav and audio_io.needs_normalization(source, wav)
        if normalize:
            try:
                audio_io.check_conversion_paths(source, wav, raw_base, norm_base)
            except (OSError, ValueError) as exc:
                yield _Entry(source, "error", error=str(exc))
                continue
        actions = ["normalize"] if normalize else []
        existing = paths.json_dir / f"{wav.stem}.json"
        if config.skip_existing_json and existing.exists():
            try:
                transcript = writers.load_transcript_from_json(existing)
                diarize, chunk = _batch_plan.resume_actions(transcript, config)
            except Exception as exc:
                yield _Entry(source, "error", error=f"Cannot reuse {existing.name} ({exc})")
                continue
            if diarize:
                actions.append("diarize")
            if chunk:
                actions.append("chunk")
        else:
            actions.append("transcribe")
        yield _Entry(source, " + ".join(actions) or "skip", source if normalize else wav)


def _enrichment(
    paths: Paths, config: EnrichmentConfig, selected: Path | None = None
) -> Iterator[_Entry]:
    for path in _batch_plan.enrichment_inputs(paths, selected):
        wav = paths.norm_dir / f"{path.stem}.wav"
        try:
            action = _batch_plan.enrichment_action(writers.load_transcript_from_json(path), config)
        except Exception as exc:
            yield _Entry(path, "error", error=f"Cannot load transcript ({exc})")
            continue
        if action == "enrich" and not wav.is_file():
            yield _Entry(path, "error", error=f"Missing audio {wav.name}")
            continue
        audio = wav if _batch_plan.audio_requested(config) and wav.is_file() else None
        yield _Entry(path, action, audio)


def preview(
    root: Path, config: TranscriptionConfig | EnrichmentConfig, *, enrich_file: Path | None = None
) -> int:
    """Report estimated recording length, never an unmeasured processing time."""
    if root.exists() and not root.is_dir():
        raise ConfigurationError(f"Project root is not a directory: {root}")
    paths = Paths(root)
    if isinstance(config, TranscriptionConfig):
        entries = _transcription(paths, config)
    else:
        entries = _enrichment(paths, config, enrich_file)
    print(f"Dry run for {root} (no files written)")
    planned = skipped = failed = unknown = 0
    total = 0.0
    for item in entries:
        label = f"[{item.action}] {item.source.relative_to(root)}"
        if item.error is not None:
            failed += 1
            print(f"{label} — {item.error}")
        elif item.action == "skip":
            skipped += 1
            print(label)
        elif item.audio is None:
            planned += 1
            print(f"{label} — transcript only")
        else:
            planned += 1
            seconds = _duration(item.audio)
            if seconds is None:
                unknown += 1
                print(f"{label} — duration unknown")
            else:
                total += seconds
                print(f"{label} — {seconds:.2f} s")

    print(f"Planned: {planned}  Skipped: {skipped}  Failed: {failed}")
    suffix = f" (+ {unknown} unknown)" if unknown else ""
    print(f"Total estimated audio duration: {total:.2f} s{suffix}")
    return int(failed > 0)
