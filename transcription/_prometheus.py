"""Small, dependency-free Prometheus collector for the service process."""

from __future__ import annotations

from dataclasses import dataclass, field


def _label(value: str) -> str:
    """Escape label values for text exposition 0.0.4."""
    return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


@dataclass
class PrometheusMetrics:
    """Prometheus-compatible metrics for service mode.

    Tracks request counts, latency histograms, and error counts
    in a format suitable for /metrics endpoint.
    """

    # Request counters by endpoint and status
    request_count: dict[str, int] = field(default_factory=dict)

    # Latency sums and counts for calculating averages
    latency_sum_ms: dict[str, float] = field(default_factory=dict)
    latency_count: dict[str, int] = field(default_factory=dict)

    # Latency histogram buckets (in ms)
    latency_buckets: tuple[float, ...] = (50, 100, 250, 500, 1000, 2500, 5000, 10000, 30000, 60000)
    latency_histogram: dict[str, dict[float, int]] = field(default_factory=dict)

    # Active sessions counter
    active_sessions: int = 0

    # Error counter by type
    error_count: dict[str, int] = field(default_factory=dict)

    def record_request(self, endpoint: str, status_code: int, latency_ms: float) -> None:
        """Record a request with its latency.

        Args:
            endpoint: API endpoint name
            status_code: HTTP status code
            latency_ms: Request latency in milliseconds
        """
        key = f"{endpoint}_{status_code}"

        # Increment counter
        self.request_count[key] = self.request_count.get(key, 0) + 1

        # Record latency for average
        self.latency_sum_ms[endpoint] = self.latency_sum_ms.get(endpoint, 0) + latency_ms
        self.latency_count[endpoint] = self.latency_count.get(endpoint, 0) + 1

        # Update histogram
        if endpoint not in self.latency_histogram:
            self.latency_histogram[endpoint] = dict.fromkeys(self.latency_buckets, 0)

        for bucket in self.latency_buckets:
            if latency_ms <= bucket:
                self.latency_histogram[endpoint][bucket] += 1

    def record_error(self, error_type: str) -> None:
        """Record an error by type.

        Args:
            error_type: Error type identifier
        """
        self.error_count[error_type] = self.error_count.get(error_type, 0) + 1

    def session_started(self) -> None:
        """Increment active session count."""
        self.active_sessions += 1

    def session_ended(self) -> None:
        """Decrement active session count."""
        self.active_sessions = max(0, self.active_sessions - 1)

    def to_prometheus_format(self, *, active_sessions: int | None = None) -> str:
        """Render one scrape, optionally using a live session count from the service."""
        lines = [
            "# HELP slower_whisper_requests_total Total number of requests",
            "# TYPE slower_whisper_requests_total counter",
        ]
        for key, count in self.request_count.items():
            endpoint, status = key.rsplit("_", 1)
            lines.append(
                f'slower_whisper_requests_total{{endpoint="{_label(endpoint)}",status="{status}"}} {count}'
            )

        name = "slower_whisper_request_latency_ms"
        lines.extend([f"# HELP {name} Request latency in milliseconds", f"# TYPE {name} histogram"])
        for endpoint, buckets in self.latency_histogram.items():
            label = f'endpoint="{_label(endpoint)}"'
            # record_request increments every matching upper bound. Values are
            # already cumulative. Requests above the largest bound still count.
            for bound, count in sorted(buckets.items()):
                lines.append(f'{name}_bucket{{{label},le="{bound}"}} {count}')
            total = self.latency_count[endpoint]
            lines.append(f'{name}_bucket{{{label},le="+Inf"}} {total}')
            lines.append(f"{name}_sum{{{label}}} {self.latency_sum_ms[endpoint]}")
            lines.append(f"{name}_count{{{label}}} {total}")

        current = self.active_sessions if active_sessions is None else active_sessions
        lines.extend(
            [
                "# HELP slower_whisper_active_sessions Number of active streaming sessions",
                "# TYPE slower_whisper_active_sessions gauge",
                f"slower_whisper_active_sessions {current}",
                "# HELP slower_whisper_errors_total Total number of errors",
                "# TYPE slower_whisper_errors_total counter",
            ]
        )
        for error_type, count in self.error_count.items():
            lines.append(f'slower_whisper_errors_total{{type="{_label(error_type)}"}} {count}')

        return "\n".join(lines) + "\n"
