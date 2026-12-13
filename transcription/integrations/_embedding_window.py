"""Keep complete source segments inside a text transformer's input window."""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from typing import TYPE_CHECKING, Any

from ..chunking import _estimate_tokens

if TYPE_CHECKING:
    from ..models import Segment


def joined_text(segments: list[Segment]) -> str:
    """Use the same separators when counting, encoding and saving a passage."""
    return " ".join(segment.text.strip() for segment in segments)


def _input_size(
    model: Any, first: Any, text: str, prompt: str | None, limit: int
) -> tuple[int, int]:
    """Return the untruncated size and the window actually used for this input."""
    settings = getattr(first, "processing_kwargs", None)
    preprocess = getattr(model, "preprocess", None)
    if isinstance(settings, Mapping) and callable(preprocess):
        # Newer Sentence Transformers can save a shorter limit, special-token
        # choices or a chat template. Use the same processor as encode. Override
        # length controls for this count only, leaving the saved settings intact.
        free = {"padding": False, "truncation": False, "max_length": None}
        overrides = {"text": free}
        for group in ("common", "chat_template"):
            if group in settings:
                overrides[group] = free
        full = preprocess([text], prompt=prompt, processing_kwargs=overrides)
        count = len(full["input_ids"][0])
        if settings:
            # Let the processor resolve precedence between its saved options.
            actual = preprocess([text], prompt=prompt)
            limit = min(limit, len(actual["input_ids"][0]))
        return count, limit

    # Earlier text models prepend a prompt, strip and optionally lowercase.
    source = ((prompt or "") + text).strip()
    ids = model.tokenizer.encode(
        source.lower() if getattr(first, "do_lower_case", False) else source,
        add_special_tokens=True,
        truncation=False,
        verbose=False,
    )
    return len(ids), limit


def embedding_batches(
    model: Any, segments: list[Segment], estimate: int
) -> Iterator[tuple[list[Segment], int]]:
    """Refine a soft word budget for models with a tokenizer and sequence limit."""
    limit = getattr(model, "max_seq_length", None)
    encode = getattr(getattr(model, "tokenizer", None), "encode", None)
    if limit is None or limit == math.inf or not callable(encode):
        # BoW has no sequence limit and StaticEmbedding reports positive infinity.
        yield segments, estimate
        return
    if type(limit) is not int or limit <= 0:
        raise ValueError("Expected a positive embedding model sequence limit")

    name = getattr(model, "default_prompt_name", None)
    prompt = model.prompts.get(name) if name is not None else None
    first = model[0] if hasattr(model, "__getitem__") else model

    pending = [segments]
    while pending:
        batch = pending.pop()
        text = joined_text(batch)
        try:
            count, window = _input_size(model, first, text, prompt, limit)
        except (ValueError, TypeError, OverflowError, RuntimeError, LookupError) as exc:
            raise ValueError("Cannot count tokens for the requested embedding model") from exc
        if count <= window:
            yield batch, estimate if batch is segments else _estimate_tokens(text)
            continue
        if len(batch) == 1:
            raise ValueError(
                f"Segment {batch[0].id} needs {count} tokens including the embedding prompt "
                f"and special tokens. The model limit is {window}. Split the source segment "
                "or choose a model with a larger input window."
            )
        # Tokenization can change across segment boundaries. Bisect oversized
        # groups and visit the left half first to preserve source order.
        middle = len(batch) // 2
        pending.append(batch[middle:])
        pending.append(batch[:middle])
