#!/usr/bin/env python3
"""Send a rendered transcript to Anthropic with the installed summary helper.

Install slower-whisper[semantic-anthropic] and configure ANTHROPIC_API_KEY.
Run this only with permission to share the transcript. Provider charges may apply.
"""

from transcription.cli_commands.summarize_with_diarization import (
    analyze_conversation,
    main,
)

__all__ = ["analyze_conversation", "main"]

if __name__ == "__main__":
    raise SystemExit(main())
