"""Metrics endpoint for the API service."""

from fastapi import APIRouter, Request
from fastapi.responses import PlainTextResponse

from .service_stream_sessions import registry_for
from .telemetry import get_metrics

router = APIRouter()


@router.get(
    "/metrics",
    summary="Prometheus metrics",
    description="HTTP request totals and latency, HTTP errors and attached WebSocket sessions.",
    tags=["System"],
    response_class=PlainTextResponse,
)
async def prometheus_metrics(request: Request) -> PlainTextResponse:
    """Expose one snapshot in Prometheus text format."""
    attached = registry_for(request).attached_count
    metrics = get_metrics().to_prometheus_format(active_sessions=attached)
    return PlainTextResponse(metrics, media_type="text/plain; version=0.0.4; charset=utf-8")
