"""Exercise Prometheus exposition through the same service that handles real sessions."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from test_public_streaming_real_asr import receive_json_bounded
from test_streaming_reconnect import application, detached, resume

from transcription.telemetry import PrometheusMetrics, get_metrics, reset_metrics


@pytest.fixture
def client():
    reset_metrics()
    try:
        with TestClient(application()) as session:
            yield session
    finally:
        reset_metrics()


def test_scrape_returns_raw_text_with_exact_cumulative_buckets(client):
    for latency in (0, 50, 75, 500, 60_001):
        get_metrics().record_request("/transcribe", 200, latency)
    response = client.get("/metrics")
    assert response.status_code == 200
    assert response.headers["content-type"] == "text/plain; version=0.0.4; charset=utf-8"
    assert response.content.startswith(b"# HELP slower_whisper_requests_total ")
    assert response.content.endswith(b"\n")
    assert response.content == client.get("/metrics").content
    assert b"/metrics" not in response.content
    lines = [line for line in response.text.splitlines() if not line.startswith("#")]
    assert len(lines) == len(set(lines))
    prefix = "slower_whisper_request_latency_ms"
    fields = 'endpoint="/transcribe"'
    buckets = [line for line in lines if line.startswith(f"{prefix}_bucket")]
    bounds = (*get_metrics().latency_buckets, "+Inf")
    expected = (2, 3, 3, 4, 4, 4, 4, 4, 4, 4, 5)
    for bucket, le, n in zip(buckets, bounds, expected, strict=True):
        assert bucket == f'{prefix}_bucket{{{fields},le="{le}"}} {n}'
    assert f"{prefix}_count{{{fields}}} 5" in lines
    assert f"{prefix}_sum{{{fields}}} 60626" in lines


def test_formatter_escapes_labels_and_preserves_standalone_session_count():
    metrics = PrometheusMetrics()
    raw = 'one_two\n"three"\\four'
    label = 'one_two\\n\\"three\\"\\\\four'
    metrics.record_request(raw, 500, 1.5)
    metrics.record_error(raw)
    metrics.session_started()
    text = metrics.to_prometheus_format()
    assert f'endpoint="{label}",status="500"' in text
    assert f'endpoint="{label}",le="+Inf"' in text
    assert f'type="{label}"' in text
    assert "slower_whisper_active_sessions 1\n" in text
    assert raw not in text


def test_request_series_use_route_templates_and_one_unmatched_bucket(client):
    assert client.get("/health/live").status_code == 200
    for index in range(32):
        assert client.get(f"/stream/sessions/private-{index}").status_code == 404
        assert client.get(f"/no-route/private-{index}").status_code == 404
    assert get_metrics().request_count == {
        "/health/live_200": 1,
        "/stream/sessions/{session_id}_404": 32,
        "unmatched_404": 32,
    }
    text = client.get("/metrics").text
    assert "private-" not in text
    assert 'slower_whisper_errors_total{type="http_404"} 64\n' in text


def test_unhandled_errors_reach_both_the_outer_handler_and_the_scrape():
    app = application()

    @app.get("/failed/{item}")
    async def fail(item: str):
        raise RuntimeError("temporary failure")

    reset_metrics()
    try:
        with TestClient(app, raise_server_exceptions=False) as session:
            assert session.get("/failed/first").status_code == 500
            assert session.get("/failed/second").status_code == 500
            text = session.get("/metrics").text
            assert 'endpoint="/failed/{item}",status="500"} 2\n' in text
            assert 'slower_whisper_errors_total{type="http_500"} 2\n' in text
    finally:
        reset_metrics()


def test_only_attached_sessions_count_across_disconnect_and_resume(client):
    def active(count):
        assert f"slower_whisper_active_sessions {count}\n" in client.get("/metrics").text

    session = client.post("/stream/sessions").json()
    sid = session["session_id"]
    token = session["attach_token"]
    active(0)
    for _ in range(2):
        with client.websocket_connect("/stream") as socket:
            socket.send_json(resume(sid, token))
            started = receive_json_bounded(socket)
            assert started["type"] == "SESSION_STARTED"
            token = started["payload"]["attach_token"]
            active(1)
        detached(client, sid, token)
        active(0)


def test_openapi_advertises_the_served_formats_and_describes_each_group(client):
    schema = client.get("/openapi.json").json()
    paths = schema["paths"]
    metrics = paths["/metrics"]["get"]["responses"]["200"]
    assert set(metrics["content"]) == {"text/plain"}
    sse = paths["/transcribe/stream"]["post"]
    assert sse["deprecated"] and "text/event-stream" in sse["responses"]["200"]["content"]
    groups = {tag["name"]: tag["description"] for tag in schema["tags"]}
    assert all(groups.values())
    assert set(groups) == {"Transcription", "Enrichment", "Streaming", "System"}
    used = {tag for path in paths.values() for op in path.values() for tag in op["tags"]}
    assert used == set(groups)
