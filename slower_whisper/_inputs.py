"""Prepare compatibility audio without leaking temporary recordings."""

from __future__ import annotations

import tempfile
import wave
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any


@contextmanager
def audio_path(audio: Any, sample_rate: int | None) -> Iterator[Path]:
    """Accept a path, binary stream, or one-dimensional mono sample array."""
    if sample_rate is not None and (type(sample_rate) is not int or sample_rate <= 0):
        raise ValueError("sample_rate must be a positive integer")
    is_path = isinstance(audio, str | Path)
    if (is_path or hasattr(audio, "read")) and sample_rate is not None:
        raise ValueError("sample_rate applies only to sample arrays")
    if is_path:
        yield Path(audio)
        return
    with tempfile.TemporaryDirectory(prefix="slower-whisper-input-") as root:
        path = Path(root) / "input.wav"
        if hasattr(audio, "read"):
            with path.open("wb") as output:
                while True:
                    chunk = audio.read(1024 * 1024)
                    if not isinstance(chunk, bytes | bytearray):
                        raise TypeError("File-like audio input must return bytes from read()")
                    if not chunk:
                        break
                    output.write(chunk)
        elif hasattr(audio, "__array__"):
            _write_pcm(path, audio, sample_rate or 16000)
        else:
            raise TypeError("Expected a path, binary stream or mono sample array")
        yield path


def _write_pcm(path: Path, audio: Any, sample_rate: int) -> None:
    import numpy as np

    array = np.asarray(audio)
    if array.ndim != 1:
        raise ValueError("Expected a one-dimensional mono sample array")
    if np.issubdtype(array.dtype, np.floating):
        if not np.all(np.isfinite(array)) or np.any(np.abs(array) > 1):
            raise ValueError("Floating point samples must be finite and in [-1, 1]")
        array = np.clip(np.rint(array.astype(np.float32) * 32768), -32768, 32767)
    elif array.dtype.kind != "i" or array.dtype.itemsize != 2:
        raise TypeError("Sample arrays must contain normalized floats or signed 16-bit PCM")
    samples = np.ascontiguousarray(array, dtype="<i2")
    with wave.open(str(path), "wb") as target:
        target.setnchannels(1)
        target.setsampwidth(2)
        target.setframerate(sample_rate)
        target.writeframes(memoryview(samples).cast("B"))
