"""Small local filesystem operations shared by transcript and queue writers."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import IO


@contextmanager
def atomic_text(destination: Path) -> Iterator[IO[str]]:
    """Keep the last complete file visible until the replacement is closed."""
    stream = NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=destination.parent, prefix=".slower-whisper-", delete=False
    )
    temporary = Path(stream.name)
    try:
        with stream:
            yield stream
        os.replace(temporary, destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
