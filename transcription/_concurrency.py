"""Bound concurrent work without retaining one future for every file or segment."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Generator, Iterable, Iterator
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


def ordered_results(
    fn: Callable[[_T], _R], items: Iterable[_T], *, workers: int
) -> Generator[_R, None, None]:
    """Keep input order while bounding the number of unconsumed results on Python 3.12+."""
    if workers < 1:
        raise ValueError("workers must be positive")
    if workers == 1:
        yield from map(fn, items)
        return

    source = iter(items)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        pending = deque(executor.submit(fn, item) for item in islice(source, workers))
        while pending:
            yield pending.popleft().result()
            for item in islice(source, 1):
                pending.append(executor.submit(fn, item))
