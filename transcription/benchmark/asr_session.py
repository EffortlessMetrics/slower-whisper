"""Sequential file evaluation with one engine for adjacent identical decoding settings."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from ..api import transcribe_file
from ..asr_engine import TranscriptionEngine
from ..config import AsrConfig, TranscriptionConfig
from ..models import Transcript
from ..transcription_orchestrator import _asr_config


class ASREvaluationSession:
    def __init__(self) -> None:
        self._profile: AsrConfig | None = None
        self._engine: TranscriptionEngine | None = None

    def close(self) -> None:
        engine, self._engine = self._engine, None
        self._profile = None
        close = getattr(engine, "close", None)
        if callable(close):
            close()

    def transcribe(self, audio: Path, config: TranscriptionConfig) -> Transcript:
        requested = _asr_config(config)
        if self._engine is None or self._profile != requested:
            self.close()
            # Loading may resolve a fallback and update engine.cfg in place.
            self._engine = TranscriptionEngine(replace(requested))
            self._profile = requested
        with TemporaryDirectory(prefix="asr_eval_") as folder:
            return transcribe_file(audio, root=Path(folder), config=config, _engine=self._engine)
