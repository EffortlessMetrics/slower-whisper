"""Check source attribution and prompt scope using synthetic, in-memory requests."""

import json
from types import SimpleNamespace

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


@pytest.mark.parametrize("provider", ["local", "local-llm", "openai", "anthropic"])
@pytest.mark.parametrize("ids", [[], [0], [41], [41, 83]])
def test_action_references_come_from_the_current_chunk(provider, ids, monkeypatch):
    text = "I will confirm the price."
    context = ChunkContext(segment_ids=ids.copy(), speaker_id="agent")
    adapter = create_adapter(provider)
    if provider == "local-llm":
        reply = json.dumps({"actions": [{"description": text, "assignee": "agent"}]})
        adapter._provider_available = True
        adapter._provider = SimpleNamespace(generate=lambda *a, **kw: SimpleNamespace(text=reply))
    elif provider != "local":

        async def respond(system, user):
            action = {"text": text, "speaker_id": "agent", "segment_ids": [999]}
            return json.dumps({"action_items": [action]}), 1

        monkeypatch.setattr(adapter, "_make_request_async", respond)

    result = adapter.annotate_chunk(text, context)
    (action,) = result.normalized.action_items
    assert action.speaker_id == "agent"
    context.segment_ids.append(161)
    assert action.segment_ids == ids
    if provider == "local":
        assert result.raw_model_output["actions"][0]["segment_ids"] == ids
        (match,) = result.raw_model_output["matches"]
        if len(ids) == 1:
            assert match["segment_id"] == ids[0]
        else:
            assert "segment_id" not in match

    restored = type(result).from_dict(result.to_dict())
    assert restored.normalized.action_items[0].segment_ids == ids
