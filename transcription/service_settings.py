"""Shared configuration constants for the API service."""

from http import HTTPStatus

# Maximum allowed file size in megabytes (configurable)
MAX_AUDIO_SIZE_MB = 500
MAX_TRANSCRIPT_SIZE_MB = 10  # JSON transcripts are typically small

# Streaming upload chunk size (1MB)
STREAMING_CHUNK_SIZE = 1024 * 1024

# Stable across Starlette versions and their renamed status aliases.
HTTP_413_TOO_LARGE: int = HTTPStatus.REQUEST_ENTITY_TOO_LARGE
HTTP_422_UNPROCESSABLE: int = HTTPStatus.UNPROCESSABLE_ENTITY
