"""Migration-compatible subset of the faster-whisper Python API.

WhisperModel returns a list of Segment objects and TranscriptionInfo.
Use last_transcript for optional local postprocessing results. See
docs/FASTER_WHISPER_MIGRATION.md for the executable compatibility matrix.
"""

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version

from .compat import Segment, TranscriptionInfo, Word
from .model import WhisperModel

__all__ = [
    "WhisperModel",
    "Segment",
    "Word",
    "TranscriptionInfo",
]

try:
    __version__ = _pkg_version("slower-whisper")
except PackageNotFoundError:
    __version__ = "0.0.0-dev"
