"""Validate complete model replies before exposing any extracted items."""

from __future__ import annotations

from typing import Any

from ._json_io import loads_finite

# Valid risk types for validation
VALID_RISK_TYPES = frozenset(
    {
        "escalation",
        "churn_risk",
        "compliance",
        "sentiment_negative",
        "legal",
        "pricing_objection",
        "competitor_mention",
        "customer_frustration",
        "agent_error",
        "other",
    }
)

# Valid severity levels for validation
VALID_SEVERITIES = frozenset({"low", "medium", "high", "critical"})

# Valid priority levels for validation
VALID_PRIORITIES = frozenset({"low", "medium", "high"})


class SemanticResponseError(ValueError):
    """A reply could not be interpreted as the requested semantic annotation."""


def _payload(response: str, fields: set[str]) -> dict[str, Any]:
    if not isinstance(response, str):
        raise SemanticResponseError("Expected text from the semantic provider")
    text = response.strip()
    if text.startswith("```") and text.endswith("```"):
        text = text[3:-3].removeprefix("json").strip()
    try:
        data = loads_finite(text)
    except (ValueError, RecursionError) as exc:
        raise SemanticResponseError("Expected one finite JSON object") from exc
    if not isinstance(data, dict) or fields.isdisjoint(data):
        raise SemanticResponseError("Missing the requested semantic fields")
    return data


def _array(data: dict[str, Any], field: str, *, nullable: bool = False) -> list[Any]:
    values = data.get(field, [])
    if nullable and values is None:
        return []
    if not isinstance(values, list):
        raise SemanticResponseError(f"Expected an array for {field}")
    return values


def _objects(data: dict[str, Any], field: str, *, nullable: bool = False) -> list[dict[str, Any]]:
    values = _array(data, field, nullable=nullable)
    if any(not isinstance(row, dict) for row in values):
        raise SemanticResponseError(f"Expected objects in {field}")
    return values


def _text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SemanticResponseError(f"Expected nonempty text for {field}")
    return value


def _optional(row: dict[str, Any], field: str) -> str | None:
    value = row.get(field)
    return None if value is None else _text(value, field)


def _excerpt(item: dict[str, Any], field: str, limit: int) -> str:
    value = item.get(field)
    if value is None:
        return ""
    if not isinstance(value, str):
        raise SemanticResponseError(f"Expected text for {field}")
    return value[:limit]


def _confidence(item: dict[str, Any], default: float, *, clamp: bool = False) -> float:
    value = item.get("confidence", default)
    if type(value) not in (float, int):
        raise SemanticResponseError("Expected a number for confidence")
    if not clamp and not 0 <= value <= 1:
        raise SemanticResponseError("Expected confidence between zero and one")
    return float(max(0, min(1, value)))


def cloud_response(response: str, segment_ids: list[int]) -> dict[str, Any]:
    """Allow nulls for uncertain fields, as specified by the cloud prompt."""
    data = _payload(response, {"topics", "intent", "sentiment", "action_items", "risk_tags"})
    sentiment = data.get("sentiment")
    if sentiment not in (None, "positive", "negative", "neutral"):
        raise SemanticResponseError("Unrecognized sentiment")
    return {
        "topics": [_text(t, "topic") for t in _array(data, "topics", nullable=True)],
        "intent": _optional(data, "intent"),
        "sentiment": sentiment,
        "action_items": [
            {
                "text": _text(item.get("text"), "action text"),
                "speaker_id": _optional(item, "speaker_id"),
                "segment_ids": segment_ids,
                "confidence": _confidence(item, 0.8),
            }
            for item in _objects(data, "action_items", nullable=True)
        ],
        "risk_tags": [_text(r, "risk tag") for r in _array(data, "risk_tags", nullable=True)],
    }


def local_response(response: str, mode: str) -> dict[str, Any]:
    """Normalize local labels, bounded evidence and confidence as a single unit."""
    fields = {"topics", "risks", "actions"} if mode == "combined" else {mode}
    data = _payload(response, fields)
    topics = [
        {
            "label": _text(item.get("label"), "topic label").lower().replace(" ", "_"),
            "confidence": _confidence(item, 0.5, clamp=True),
            "evidence": _excerpt(item, "evidence", 100),
        }
        for item in _objects(data, "topics")
    ]
    risks = []
    for risk in _objects(data, "risks"):
        kind = _text(risk.get("type"), "risk type").lower()
        severity = (_optional(risk, "severity") or "medium").lower()
        risks.append(
            {
                "type": kind if kind in VALID_RISK_TYPES else "other",
                "severity": severity if severity in VALID_SEVERITIES else "medium",
                "confidence": _confidence(risk, 0.5, clamp=True),
                "evidence": _excerpt(risk, "evidence", 100),
            }
        )
    actions = []
    for action in _objects(data, "actions"):
        priority = (_optional(action, "priority") or "").lower()
        actions.append(
            {
                "description": _text(action.get("description"), "action description"),
                "assignee": _optional(action, "assignee"),
                "due": _optional(action, "due"),
                "priority": priority if priority in VALID_PRIORITIES else None,
                "verbatim": _excerpt(action, "verbatim", 200),
                "confidence": _confidence(action, 0.8, clamp=True),
            }
        )
    return {"topics": topics, "risks": risks, "actions": actions}
