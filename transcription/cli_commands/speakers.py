"""Parse speaker options without loading the registry or numerical backend."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def build_speakers_parser(subparsers: Any) -> None:
    parser = subparsers.add_parser(
        "speakers",
        help="Manage experimental speaker identities in a local, unencrypted registry.",
    )
    actions = parser.add_subparsers(dest="speakers_action", required=True)
    evaluate = actions.add_parser(
        "evaluate", help="Measure a consented or synthetic open-set corpus without a registry."
    )
    evaluate.add_argument("manifest", type=Path)
    evaluate.add_argument("--backend", choices=["speechbrain", "resemblyzer"], required=True)
    evaluate.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cpu")
    evaluate.add_argument(
        "--max-unknown-far",
        type=float,
        required=True,
        help="Maximum empirical unknown acceptance rate on development probes, in [0, 1).",
    )
    evaluate.add_argument("--output", type=Path, required=True, help="New private JSON report.")
    verify = actions.add_parser(
        "verify-evaluation", help="Reproduce a saved speaker evaluation from its aggregate counts."
    )
    verify.add_argument("report", type=Path)

    def command(name: str, description: str, *, audio: bool = False) -> Any:
        action = actions.add_parser(name, help=description, description=description)
        action.add_argument(
            "--registry",
            type=Path,
            help="Private database path (default ~/.slower-whisper/speaker_registry.db).",
        )
        if audio:
            action.add_argument(
                "--backend", choices=["auto", "speechbrain", "resemblyzer"], default="auto"
            )
            action.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
        return action

    register = command(
        "register",
        "Enroll an authorized, single-speaker sample. Stores a reusable, unencrypted voice template.",
        audio=True,
    )
    register.add_argument("name")
    register.add_argument("--from-clip", type=Path, required=True, dest="audio_file")
    register.add_argument("--metadata", help="Optional JSON object of descriptive scalar fields.")
    register.add_argument(
        "--transcript",
        type=Path,
        help="Screen the chosen interval against matching diarization JSON.",
    )
    match = command("match", "Show similar profiles from the same embedding space.", audio=True)
    match.add_argument("audio_file", type=Path)
    match.add_argument("--top-k", type=int, default=3)
    for sample in (register, match):
        sample.add_argument("--start", type=float, help="Start time in seconds.")
        sample.add_argument("--end", type=float, help="End time in seconds.")

    apply = command(
        "apply",
        "Annotate a diarized transcript while retaining recording-local speaker IDs.",
        audio=True,
    )
    apply.add_argument("transcript", type=Path)
    apply.add_argument(
        "--audio", type=Path, required=True, help="Audio corresponding to the transcript."
    )
    apply.add_argument(
        "--output",
        type=Path,
        help="Write to this file instead of replacing the input after a successful match.",
    )
    for query in (match, apply):
        query.add_argument(
            "--threshold",
            type=float,
            default=0.7,
            help="Minimum cosine similarity in [0,1]. The default 0.7 is uncalibrated.",
        )

    for name, help_text in (
        ("list", "List profiles without templates."),
        ("stats", "Show registry statistics."),
    ):
        command(name, help_text).add_argument(
            "--format", choices=["table", "json"], default="table"
        )
    command(
        "export", "Write profile metadata and audit events as JSON without templates."
    ).add_argument("speaker_id")
    delete = command("delete", "Purge a registered profile and its template.")
    delete.add_argument("speaker_id")
    delete.add_argument("--force", "-f", action="store_true", help="Skip confirmation.")
    migrate = command("migrate", "Migrate a v1 registry. Permanently discard historical templates.")
    migrate.add_argument("--purge-history-vectors", action="store_true", required=True)
    command("finish-purge", "Retry database cleanup once competing readers close.")


def handle_speakers_command(args: Any) -> int:
    from ._speaker_actions import handle_speakers_command as handle

    return handle(args)
