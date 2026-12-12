"""Bound concurrent work without retaining one future for every file or segment."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from itertools import islice
from typing import TypeVar

_T = TypeVar("_T")
_R = TypeVar("_R")


def completed_results(fn: Callable[[_T], _R], items: Iterable[_T], *, workers: int) -> Iterator[_R]:
    """Yield results in completion order with no more than `workers` tasks in flight."""
    if workers < 1:
        raise ValueError("workers must be positive")
    if workers == 1:
        yield from map(fn, items)
        return

    source = iter(items)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        pending = {executor.submit(fn, item) for item in islice(source, workers)}
        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                yield future.result()
            pending.update(executor.submit(fn, item) for item in islice(source, len(done)))
