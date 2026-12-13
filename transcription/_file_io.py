"""Small local filesystem operations shared by transcript and queue writers."""

from __future__ import annotations

import errno
import os
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import IO

from .exceptions import ConfigurationError


def require_distinct_output(source: Path, destination: Path) -> None:
    """Reject aliases before creating directories or processing a transcript."""
    # A missing directory in new/../input.json can appear during export.
    if destination.resolve() == source.resolve() or (
        destination.exists() and source.exists() and destination.samefile(source)
    ):
        raise ConfigurationError("Choose an export destination different from the input.")


@contextmanager
def atomic_text(destination: Path, *, newline: str | None = None) -> Iterator[IO[str]]:
    """Keep the last complete file visible until the replacement is closed."""
    stream = NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline=newline,
        dir=destination.parent,
        prefix=".slower-whisper-",
        delete=False,
    )
    temporary = Path(stream.name)
    try:
        with stream:
            yield stream
        os.replace(temporary, destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


@contextmanager
def atomic_path(destination: Path) -> Iterator[Path]:
    """Stage an output for libraries that open and close their own file."""
    with NamedTemporaryFile(
        dir=destination.parent, prefix=".slower-whisper-", delete=False
    ) as handle:
        temporary = Path(handle.name)
    try:
        yield temporary
        os.replace(temporary, destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def publish_staged(source: Path, destination: Path) -> None:
    """Replace one output atomically even when project directories are separate mounts."""
    try:
        os.replace(source, destination)
    except OSError as exc:
        if exc.errno != errno.EXDEV:
            raise
        with NamedTemporaryFile(
            dir=destination.parent, prefix=".slower-whisper-", delete=False
        ) as stream:
            temporary = Path(stream.name)
        try:
            shutil.copy2(source, temporary)
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
