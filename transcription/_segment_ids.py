"""Check the keys used for passage citations without changing their order."""

from collections.abc import Iterable


class SegmentIdError(ValueError):
    """The segment at index cannot be identified unambiguously."""

    def __init__(self, index: int, reason: str) -> None:
        self.index = index
        super().__init__(f"Invalid segment at index {index}: {reason}")


def validate_segment_ids(ids: Iterable[object]) -> None:
    """Require distinct nonnegative integer keys, including for sparse transcripts."""
    # A sequential transcript needs no per-segment storage. Record only keys
    # outside the prefix we have seen so far.
    prefix = 0
    # Use Python's salted string hashing for arbitrary-width sparse IDs.
    # Hex conversion is linear in the size of the ID.
    sparse: set[str] = set()
    for index, key in enumerate(ids):
        if type(key) is not int or key < 0:
            raise SegmentIdError(index, "expected a nonnegative integer ID")
        if key < prefix:
            raise SegmentIdError(index, "duplicate segment ID")
        if key == prefix:
            prefix += 1
            while sparse and (next_id := hex(prefix)) in sparse:
                sparse.remove(next_id)
                prefix += 1
            continue
        encoded = hex(key)
        if encoded in sparse:
            raise SegmentIdError(index, "duplicate segment ID")
        sparse.add(encoded)
