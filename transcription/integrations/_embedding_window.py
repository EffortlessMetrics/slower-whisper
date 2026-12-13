"""Keep complete source segments inside a text transformer's input window."""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

from ..chunking import _estimate_tokens

if TYPE_CHECKING:
    from ..models import Segment


def joined_text(segments: list[Segment]) -> str:
    """Use the same separators when counting, encoding and saving a passage."""
    return " ".join(segment.text.strip() for segment in segments)


def embedding_batches(
    model: Any, segments: list[Segment], estimate: int
) -> Iterator[tuple[list[Segment], int]]:
    """Refine a soft word budget for models with a tokenizer and sequence limit."""
    limit = getattr(model, "max_seq_length", None)
    encode = getattr(getattr(model, "tokenizer", None), "encode", None)
    if limit is None or not callable(encode):
        # Vocabulary encoders such as BoW have no transformer input window.
        yield segments, estimate
        return
    if type(limit) is not int or limit <= 0:
        raise ValueError("Expected a positive embedding model sequence limit")

    # SentenceTransformer.encode prepends the default prompt before the text
    # transformer strips whitespace and optionally lowercases the input.
    name = getattr(model, "default_prompt_name", None)
    prompt = model.prompts[name] if name is not None else ""
    first = model[0] if hasattr(model, "__getitem__") else model
    lower = getattr(first, "do_lower_case", False)

    pending = [segments]
    while pending:
        batch = pending.pop()
        text = joined_text(batch)
        source = (prompt + text).strip()
        try:
            count = len(
                encode(
                    source.lower() if lower else source,
                    add_special_tokens=True,
                    truncation=False,
                    verbose=False,
                )
            )
        except (ValueError, TypeError, OverflowError, RuntimeError) as exc:
            raise ValueError("Cannot count tokens for the requested embedding model") from exc
        if count <= limit:
            yield batch, estimate if batch is segments else _estimate_tokens(text)
            continue
        if len(batch) == 1:
            raise ValueError(
                f"Segment {batch[0].id} needs {count} tokens including the embedding prompt "
                f"and special tokens. The model limit is {limit}. Split the source segment "
                "or choose a model with a larger input window."
            )
        # Tokenization can change across segment boundaries. Bisect oversized
        # groups and visit the left half first to preserve source order.
        middle = len(batch) // 2
        pending.append(batch[middle:])
        pending.append(batch[:middle])
