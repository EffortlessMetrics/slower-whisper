"""LlamaIndex reader for slower-whisper transcripts."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..chunking import ChunkingConfig
from ._documents import document_parts


@dataclass
class SlowerWhisperReader:
    path: str | Path
    chunking_config: ChunkingConfig | None = None

    def _document_class(self):
        try:
            from llama_index.core import Document
        except ModuleNotFoundError as exc:
            if exc.name not in {"llama_index", "llama_index.core"}:
                raise
            raise ImportError(
                'llama-index-core is required for SlowerWhisperReader; install with `uv sync --extra integrations` or `pip install "slower-whisper[integrations]"`.'
            ) from exc
        return Document

    def load_data(self) -> list[object]:
        Document = self._document_class()
        return [
            Document(text=content, metadata=metadata)
            for content, metadata in document_parts(self.path, self.chunking_config)
        ]
