"""Interpret usage without inventing a token total when a provider omits it."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .llm_provider import LLMResponse


def token_counts(response: LLMResponse, estimated_input: int) -> tuple[int, int] | None:
    """Prefer the SDK's split. Preserve the previous estimate for total-only providers."""
    total = response.tokens_used
    if type(total) is not int or total < 0:
        return None
    usage = getattr(response.raw_response, "usage", None)
    for prompt, completion in (
        ("prompt_tokens", "completion_tokens"),
        ("input_tokens", "output_tokens"),
    ):
        inputs = getattr(usage, prompt, None)
        outputs = getattr(usage, completion, None)
        if (
            type(inputs) is int
            and type(outputs) is int
            and min(inputs, outputs) >= 0
            and inputs + outputs == total
        ):
            return inputs, outputs

    outputs = total - estimated_input if estimated_input <= total else total // 2
    return total - outputs, outputs
