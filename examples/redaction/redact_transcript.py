"""Make a separate, best-effort transcript copy for local review.

python examples/redaction/redact_transcript.py transcript.json --output review/copy.json
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import replace
from pathlib import Path

from transcription import Transcript, load_transcript, save_transcript
from transcription._file_io import require_distinct_output
from transcription.exceptions import ConfigurationError, SlowerWhisperError
from transcription.privacy import PIIDetector, Redactor

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(r"\b(?:\+?\d{1,2}[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?){2}\d{4}\b")
CARD_RE = re.compile(r"\b\d(?:[ -]?\d){11,15}\b")


def redact_text(text: str) -> str:
    """Keep this example's additional patterns and original placeholders."""
    text = EMAIL_RE.sub("[EMAIL]", text)
    text = PHONE_RE.sub("[PHONE]", text)
    return CARD_RE.sub("[CARD]", text)


def redact_transcript(transcript: Transcript) -> Transcript:
    """Use the library's field selection so words and annotations cannot restore text."""
    segments = [replace(seg, text=redact_text(seg.text)) for seg in transcript.segments]
    result = Redactor(mode="placeholder").redact_transcript(
        replace(transcript, segments=segments), PIIDetector(use_spacy=False)
    )
    return result.transcript


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare a transcript copy for manual review.")
    parser.add_argument("transcript", type=Path, help="Path to transcript JSON.")
    parser.add_argument(
        "--output",
        type=Path,
        help="Separate output path (default: <input>.redacted.json)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output = args.output or args.transcript.with_suffix(".redacted.json")
    try:
        require_distinct_output(args.transcript, output)
        redacted = redact_transcript(load_transcript(args.transcript))
        save_transcript(redacted, output)
    except ConfigurationError:
        print("Choose an output file different from the input.", file=sys.stderr)
        return 1
    except (SlowerWhisperError, OSError, ValueError, TypeError):
        print(
            "Check the transcript and the output path. A copy could not be saved.", file=sys.stderr
        )
        return 1
    print("[done] Wrote a copy. Review the entire file before sharing it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
