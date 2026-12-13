"""Request the outcome schema directly, independently of semantic tag extraction."""

from __future__ import annotations

import json
import math
from typing import TYPE_CHECKING, Any

from .exceptions import OutcomeExtractionError

if TYPE_CHECKING:
    from .models import Segment
    from .semantic_adapter import SemanticAdapter

# Prompt for LLM-based outcome extraction
LLM_OUTCOME_EXTRACTION_SYSTEM_PROMPT = """\
You are an expert at extracting structured outcomes from meeting transcripts.
Your task is to identify decisions, action items, risks, commitments, and questions.

CRITICAL: Every outcome MUST include a citation with the exact quote from the transcript.

Output a JSON object with this structure:
{
  "outcomes": [
    {
      "outcome_type": "decision|action_item|risk|commitment|question",
      "summary": "Clear summary of the outcome",
      "segment_id": "ID of the source segment",
      "quote": "EXACT quote from the transcript supporting this outcome",
      "confidence": 0.0-1.0,
      "metadata": {}
    }
  ]
}

Extraction rules:
- decision: Explicit choices made ("we decided", "going with", "agreed to")
- action_item: Tasks to be done ("I will", "you need to", "action item:")
- risk: Potential problems ("risk is", "might fail", "concerned about")
- commitment: Promises with timelines ("I commit to", "by tomorrow", "deadline")
- question: Unresolved questions (ends with ?, open questions)

Rules:
- Return ONLY valid JSON, no markdown or explanation
- Every outcome MUST have a quote from the source segment
- The quote MUST be the exact text from the transcript
- If no outcomes found, return {"outcomes": []}
"""

LLM_OUTCOME_EXTRACTION_USER_TEMPLATE = """Analyze this transcript and extract all outcomes.

SEGMENTS:
{segments}

Extract outcomes with citations. Return JSON."""


def _format_segments(segments: list[Segment]) -> str:
    """Format segments for LLM prompt.

    Args:
        segments: List of segments to format.

    Returns:
        Formatted string for LLM prompt.
    """
    lines = []
    for segment in segments:
        speaker = ""
        speaker_meta = getattr(segment, "speaker", None)
        if isinstance(speaker_meta, dict):
            speaker = speaker_meta.get("id", "")
        elif isinstance(speaker_meta, str):
            speaker = speaker_meta

        line = f"[{segment.id}] ({segment.start:.1f}s-{segment.end:.1f}s)"
        if speaker:
            line += f" {speaker}:"
        line += f" {segment.text}"
        lines.append(line)
    return "\n".join(lines)


def _response_text(adapter: SemanticAdapter, segments: list[Segment]) -> str:
    from .semantic_adapter import ChunkContext, CloudLLMSemanticAdapter, LocalLLMSemanticAdapter

    system = LLM_OUTCOME_EXTRACTION_SYSTEM_PROMPT
    user = LLM_OUTCOME_EXTRACTION_USER_TEMPLATE.format(segments=_format_segments(segments))
    if isinstance(adapter, (CloudLLMSemanticAdapter, LocalLLMSemanticAdapter)):
        return adapter.complete_prompt(system, user)

    # Preserve the original extension point for third-party semantic adapters.
    context = ChunkContext(
        start=segments[0].start,
        end=segments[-1].end,
        segment_ids=[seg.id for seg in segments],
    )
    annotation = adapter.annotate_chunk(f"{system}\n\n{user}", context)
    raw = annotation.raw_model_output or {}
    if "error" in raw:
        raise OutcomeExtractionError("The outcome provider returned an error")
    value = raw.get("response")
    return value if isinstance(value, str) else ""


def _finite_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Nonfinite number in outcome response")
    return number


def request_outcomes(adapter: SemanticAdapter, segments: list[Segment]) -> list[dict[str, Any]]:
    """Return validated rows or fail the entire request, including partial batches."""
    try:
        text = _response_text(adapter, segments)
    except OutcomeExtractionError:
        raise
    except ImportError as exc:
        raise OutcomeExtractionError("Install the selected semantic provider extra") from exc
    except Exception as exc:
        raise OutcomeExtractionError(f"Outcome provider failed ({type(exc).__name__})") from exc
    if not isinstance(text, str) or not text.strip():
        raise OutcomeExtractionError("The outcome provider returned no response")

    text = text.strip()
    if text.startswith("```") and text.endswith("```"):
        text = text[3:-3].removeprefix("json").strip()
    try:
        data = json.loads(text, parse_constant=_finite_float, parse_float=_finite_float)
    except ValueError as exc:
        raise OutcomeExtractionError("Expected valid JSON from the outcome provider") from exc
    if not isinstance(data, dict) or not isinstance(data.get("outcomes"), list):
        raise OutcomeExtractionError("Expected a JSON object with an outcomes list")
    rows: list[dict[str, Any]] = data["outcomes"]
    if any(not isinstance(row, dict) for row in rows):
        raise OutcomeExtractionError("Each outcome must be a JSON object")
    return rows
