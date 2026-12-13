"""Exercise a local review workflow from the installed console outside the checkout."""

from __future__ import annotations

import json
import shlex
import subprocess
from pathlib import Path

# These are fixed test inputs. Never execute commands read from documentation.
SOURCE = "whisper_json/selected_recording.json"
STEPS = {
    "validate": f"validate {SOURCE}",
    "ingest": f"store ingest {SOURCE} --store private/review.db --tags review",
    "stats": "store stats --store private/review.db --format json",
    "query": "store query --store private/review.db --tag review --format json",
    "export": "store export --store private/review.db --output private/entries.jsonl",
    "outcomes": f"outcomes extract {SOURCE} --json -o private/outcomes.json",
    "redact": f"privacy export {SOURCE} --mode redacted -o review/copy.json",
    "check": "validate review/copy.json",
    "bundle": "rag review/copy.json --strategy by_time --time-window 30 -o review/chunks.json",
}


def check_recording_workflow(executable: Path, project: Path, env: dict[str, str]) -> None:
    source = project / SOURCE
    before = source.read_bytes()
    transcript = json.loads(before)
    segments = transcript["segments"]
    text = {str(segment["id"]): segment["text"] for segment in segments}
    offline = dict(env, HF_HUB_OFFLINE="1")
    answers = {}
    for name, arguments in STEPS.items():
        result = subprocess.run(
            [executable, *shlex.split(arguments)],
            check=True,
            cwd=project,
            env=offline,
            stdout=subprocess.PIPE,
            timeout=90,
        )
        if name in {"stats", "query"}:
            answers[name] = json.loads(result.stdout)

    private = project / "private"
    review = project / "review"
    with (private / "entries.jsonl").open(encoding="utf-8") as stream:
        exported = [json.loads(line) for line in stream]
    stats = answers["stats"]
    if (
        stats["transcript_count"] != 1
        or stats["segment_count"] != len(segments)
        or not exported
        or [entry["text"] for entry in exported] != list(text.values())
        or exported[:10] != answers["query"]
        or any(entry["tags"] != ["review"] for entry in exported)
    ):
        raise RuntimeError("Stored, retrieved and exported entries disagree")

    outcomes = json.loads((private / "outcomes.json").read_bytes())
    if outcomes["backend"] != "baseline":
        raise RuntimeError("The local workflow selected a model provider")
    for outcome in outcomes["outcomes"]:
        citations = outcome["citations"]
        if not citations or any(c["quote"] not in text[c["segment_id"]] for c in citations):
            raise RuntimeError("Outcome citation disagrees with the selected recording")

    copy = json.loads((review / "copy.json").read_bytes())
    report = json.loads((review / "copy.redaction_report.json").read_bytes())
    redacted = {s["id"]: s["text"].strip() for s in copy["segments"]}
    bundle = json.loads((review / "chunks.json").read_bytes())
    ids = []
    for chunk in bundle["chunks"]:
        selected = chunk["metadata"]["segment_ids"]
        if chunk["text"] != " ".join(redacted[key] for key in selected):
            raise RuntimeError("Retrieval text differs from the redacted copy")
        ids.extend(selected)
    if (
        list(map(str, ids)) != list(text)
        or report["entities_found"] != report["entities_redacted"]
        or copy["file"] != "redacted.wav"
        or bundle["metadata"]["source_file"] != copy["file"]
        or source.read_bytes() != before
    ):
        raise RuntimeError("Review outputs changed the source or lost recording context")
    print(f"Installed review workflow verified {len(STEPS)} commands and {len(ids)} segments")
