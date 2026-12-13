"""Check what a semantic provider sees using synthetic, in-memory requests."""

import pytest

from transcription import ChunkContext, create_adapter


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
@pytest.mark.parametrize("window", [0, 1, 2, 3, 8])
def test_cloud_annotation_sends_only_the_selected_history(provider, window, monkeypatch):
    adapter = create_adapter(provider, context_window=window)
    requests = []

    async def capture(system, user):
        requests.append((system, user))
        return '{"topics": ["sample"]}', 1

    monkeypatch.setattr(adapter, "_make_request_async", capture)
    history = ["earlier-part-a", "earlier-part-b", "earlier-part-c"]
    context = ChunkContext(speaker_id="current-speaker", previous_chunks=history.copy())
    result = adapter.annotate_chunk("current-text", context)

    assert result.normalized.topics == ["sample"]
    ((system, user),) = requests
    assert "current-text" in user and "current-speaker" in user
    expected = history[max(0, len(history) - window) :]
    assert [chunk for chunk in history if chunk in system or chunk in user] == expected
    if expected:
        assert " | ".join(expected) in user
    assert context.previous_chunks == history


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
@pytest.mark.parametrize("window", [-1, 1.5, True, False, None, "0"])
def test_cloud_history_window_requires_a_nonnegative_integer(provider, window):
    with pytest.raises(ValueError, match="context_window"):
        create_adapter(provider, context_window=window)
