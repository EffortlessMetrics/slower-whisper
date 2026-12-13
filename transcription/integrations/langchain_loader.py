"""LangChain loader for slower-whisper transcripts.

Usage:
    loader = SlowerWhisperLoader("whisper_json/")
    docs = loader.load()
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..chunking import ChunkingConfig
from ._documents import document_parts


@dataclass
class SlowerWhisperLoader:
    path: str | Path
    chunking_config: ChunkingConfig | None = None

    def _document_class(self):
        try:
            from langchain_core.documents import Document
        except ModuleNotFoundError as exc:
            if exc.name != "langchain_core":
                raise
            raise ImportError(
                'langchain-core is required for SlowerWhisperLoader; install with `uv sync --extra integrations` or `pip install "slower-whisper[integrations]"`.'
            ) from exc
        return Document

    def load(self) -> list[object]:
        Document = self._document_class()
        return [
            Document(page_content=content, metadata=metadata)
            for content, metadata in document_parts(self.path, self.chunking_config)
        ]
