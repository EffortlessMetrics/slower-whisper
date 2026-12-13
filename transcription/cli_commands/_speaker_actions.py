"""Speaker command implementations. Loaded only after choosing a speaker operation."""

from __future__ import annotations

import json
import sys
from typing import Any

from .._file_io import atomic_text
from .._json_io import loads_finite
from .._segment_ids import SegmentIdError
from .._speaker_db import PurgePendingError, RegistryFormatError
from .._speaker_samples import SampleError
from ..speaker_identity import (
    SpeakerEmbedder,
    SpeakerRegistry,
    apply_identity_mapping,
    map_diarization_to_identity,
)
from ..speaker_registry import tied_leaders, validate_profile, validate_threshold
from .shared import confirm_action


def _registration_metadata(name: str, raw: str | None) -> dict[str, Any] | None:
    metadata = None
    if raw is not None:
        message = "Supply --metadata as a JSON object of descriptive scalar fields."
        try:
            metadata = loads_finite(raw)
        except (ValueError, RecursionError) as exc:
            raise SampleError(message) from exc
        if not isinstance(metadata, dict):
            raise SampleError(message)
    validate_profile(name, metadata)
    return metadata


def handle_speakers_command(args: Any) -> int:
    """Keep diagnostics useful without printing user-supplied vectors or model errors."""
    try:
        action = args.speakers_action
        if action in ("evaluate", "verify-evaluation"):
            from .voice_evaluation import handle_evaluation

            return handle_evaluation(args)
        metadata = (
            _registration_metadata(args.name, args.metadata) if action == "register" else None
        )
        if (
            action in {"migrate", "finish-purge"}
            and not SpeakerRegistry.resolve_path(args.registry).is_file()
        ):
            raise RegistryFormatError("This operation requires an existing speaker database.")
        with SpeakerRegistry(
            args.registry, purge_history_vectors=action == "migrate" and args.purge_history_vectors
        ) as registry:
            if action == "migrate":
                print(
                    "Registry schema 2 ready. Legacy templates require re-enrollment for matching."
                )
                return 0
            if action == "finish-purge":
                registry.finish_purge()
                print("Database cleanup completed.")
                return 0
            if action == "export":
                data = registry.export_speaker(args.speaker_id)
                if not data["history"] and not data["profile"]:
                    print("No retained records for this profile.", file=sys.stderr)
                    return 1
                print(json.dumps(data, indent=2))
                return 0
            if action in ("list", "delete", "stats"):
                return {"list": _handle_list, "delete": _handle_delete, "stats": _handle_stats}[
                    action
                ](registry, args)
            if action in ("register", "apply", "match"):
                return _handle_audio(registry, args, metadata)
            print("Unknown speakers action.", file=sys.stderr)
    except (PurgePendingError, RegistryFormatError, SampleError, SegmentIdError) as exc:
        print(str(exc), file=sys.stderr)
    except ImportError:
        print(
            "Install soundfile and either speechbrain or resemblyzer for speaker audio.",
            file=sys.stderr,
        )
    except FileNotFoundError:
        print("Check the supplied audio, transcript and registry paths.", file=sys.stderr)
    except (KeyboardInterrupt, EOFError):
        print("Cancelled.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(
            f"Speaker operation failed ({type(exc).__name__}). Check inputs, model availability and database access.",
            file=sys.stderr,
        )
    return 1


def _handle_audio(registry: SpeakerRegistry, args: Any, metadata: dict[str, Any] | None) -> int:
    from ..device import resolve_device
    from ..writers import load_transcript_from_json

    action = args.speakers_action
    if action in ("apply", "match"):
        validate_threshold(args.threshold)
    if action == "match" and args.top_k < 1:
        raise SampleError("Supply a positive --top-k.")
    if not (args.audio if action == "apply" else args.audio_file).is_file():
        raise FileNotFoundError
    resolved = resolve_device(args.device, backend="torch", allow_fallback=False)
    embedder = SpeakerEmbedder(backend=args.backend, device=resolved.device)
    print(f"Speaker model {embedder.backend} on {resolved.device}", file=sys.stderr)
    if action == "apply":
        return _handle_apply(registry, args, embedder)
    if action == "register":
        print("Enroll only with consent. The local voice template is unencrypted.", file=sys.stderr)
        transcript = load_transcript_from_json(args.transcript) if args.transcript else None
        embedding = embedder.extract_enrollment(
            args.audio_file, args.start, args.end, transcript=transcript
        )
        key = registry.register_speaker(args.name, embedding, metadata)
        print(f"Registered speaker '{args.name}' with ID: {key}")
        return 0
    query = embedder.extract_embedding(args.audio_file, args.start, args.end)
    results = registry.rank_speakers(query, limit=max(2, args.top_k))
    if not results:
        print("No enrolled speakers in this embedding space.")
        return 0
    print(f"{'Rank':<6} {'Name':<20} {'Similarity':<12} Status")
    tied = tied_leaders(results)
    for i, match in enumerate(results[: args.top_k], 1):
        status = "-"
        if match.similarity == results[0].similarity and match.similarity >= args.threshold:
            status = "AMBIGUOUS" if tied else "MATCH"
        print(f"{i:<6} {match.speaker.name:<20} {match.similarity:.4f}       {status}")
    return 0


def _handle_apply(registry: SpeakerRegistry, args: Any, embedder: SpeakerEmbedder) -> int:
    from ..writers import transcript_from_dict

    # Edit only the intended JSON fields. Loading and reserializing the whole transcript
    # through the typed model would drop unknown extension fields and change provenance.
    data = json.loads(args.transcript.read_text(encoding="utf-8"))
    transcript = transcript_from_dict(data)
    mapping = map_diarization_to_identity(
        transcript, registry, embedder, args.audio, args.threshold
    )
    if mapping.failed_speakers:
        print("Audio matching failed. No transcript written.", file=sys.stderr)
        return 1
    if not mapping.speaker_id_map:
        print("No compatible match. No transcript written.")
        return 0
    apply_identity_mapping(transcript, mapping)
    data["annotations"] = transcript.annotations
    if transcript.speakers is not None:
        data["speakers"] = transcript.speakers
    output = args.output or args.transcript
    if output.resolve() in (registry.path.resolve(), args.audio.resolve()):
        raise SampleError("Choose a separate transcript output path.")
    with atomic_text(output) as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
    print(f"Mapped {len(mapping.speaker_id_map)} speakers. Wrote {output}.")
    return 0


def _handle_list(registry: SpeakerRegistry, args: Any) -> int:
    """Handle the list subcommand."""
    speakers = registry.list_speakers()

    if args.format == "json":
        print(json.dumps([s.to_dict() for s in speakers], indent=2))
    else:
        if not speakers:
            print("No speakers registered.")
            return 0

        print(f"{'ID':<36} {'Name':<20} {'Samples':<8} {'Created':<20}")
        print("-" * 84)

        for speaker in speakers:
            created = speaker.created_at.strftime("%Y-%m-%d %H:%M") if speaker.created_at else "N/A"
            print(f"{speaker.id:<36} {speaker.name:<20} {speaker.sample_count:<8} {created:<20}")

    return 0


def _handle_delete(registry: SpeakerRegistry, args: Any) -> int:
    """Handle the delete subcommand."""
    # Check if speaker exists
    speaker = registry.get_speaker(args.speaker_id)
    if speaker is None:
        print(f"Speaker not found: {args.speaker_id}", file=sys.stderr)
        return 1

    # Confirm deletion
    if not args.force:
        status = confirm_action(
            f"Delete speaker '{speaker.name}' ({speaker.id})? This cannot be undone.",
            unattended="Error: Delete requires --force in non-interactive mode.",
        )
        if status is not None:
            return status

    # Delete speaker
    if not registry.delete_speaker(args.speaker_id):
        print("Speaker no longer registered.", file=sys.stderr)
        return 1
    print(f"Deleted speaker '{speaker.name}' ({speaker.id})")

    return 0


def _handle_stats(registry: SpeakerRegistry, args: Any) -> int:
    """Handle the stats subcommand."""
    stats = registry.stats()

    if args.format == "json":
        print(json.dumps(stats, indent=2))
    else:
        print("Speaker Registry Statistics")
        print("=" * 40)
        print(f"Total speakers:       {stats['speaker_count']:,}")
        print(f"Total samples:        {stats['total_samples']:,}")
        print(f"Legacy profiles:      {stats['unverified_legacy_profiles']:,}")
        print(f"Database size:        {stats['database_size_bytes'] / 1024:.1f} KB")
        if stats["oldest_registration"]:
            print(f"Oldest registration:  {stats['oldest_registration'][:16]}")
        if stats["newest_update"]:
            print(f"Latest update:        {stats['newest_update'][:16]}")

    return 0
