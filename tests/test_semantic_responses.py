"""Check model replies at the public annotation boundary without loading a model."""

import json
from types import SimpleNamespace

import pytest

from transcription import ChunkContext, create_adapter


def annotate(provider, reply, *, mode="combined"):
    calls = []
    if provider == "local-llm":
        adapter = create_adapter(provider, extraction_mode=mode)

        def generate(prompt, system_prompt):
            calls.append(prompt)
            return SimpleNamespace(text=reply)

        adapter._provider = SimpleNamespace(generate=generate)
        adapter._provider_available = True
    else:
        adapter = create_adapter(provider)

        async def respond(system, user):
            calls.append(user)
            return reply, 1

        adapter._make_request_async = respond

    result = adapter.annotate_chunk("I will confirm the price.", ChunkContext(segment_ids=[17]))
    assert len(calls) == 1
    return result


def assert_malformed(result):
    assert result.confidence == 0.0
    assert result.raw_model_output["error_type"] == "malformed"
    assert result.raw_model_output["error"]
    assert not result.normalized.topics
    assert not result.normalized.action_items
    assert not result.normalized.risk_tags
    json.dumps(result.to_dict(), allow_nan=False)


@pytest.mark.parametrize("provider", ["local-llm", "openai", "anthropic"])
@pytest.mark.parametrize(
    "reply",
    [
        None,
        "",
        "incomplete",
        '{"topics":',
        '{"topics":[]} {"topics":[]}',
        '["topics"]',
        '{"unrecognized":[]}',
        '{"topics":"sales"}',
        '{"topics":{}}',
        '{"topics":[false]}',
        '{"topics":[],"extra":[NaN]}',
        '{"topics":[],"extra":[1e9999]}',
    ],
)
def test_invalid_reply_is_a_failure_not_a_successful_empty_annotation(provider, reply):
    assert_malformed(annotate(provider, reply))


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
@pytest.mark.parametrize(
    "fields",
    [
        {"intent": []},
        {"sentiment": "other"},
        {"risk_tags": [""]},
        {"action_items": [False]},
        {"action_items": [{"text": "   "}]},
        {"action_items": [{"text": "send", "speaker_id": 12}]},
        {"action_items": [{"text": "send", "confidence": True}]},
        {"action_items": [{"text": "send", "confidence": "nan"}]},
        {"action_items": [{"text": "send", "confidence": 1.1}]},
    ],
)
def test_cloud_drops_the_whole_annotation_on_a_bad_field(provider, fields):
    assert_malformed(annotate(provider, json.dumps({"topics": ["sales"], **fields})))


@pytest.mark.parametrize(
    "fields",
    [
        {"risks": [None]},
        {"topics": [{"label": None}]},
        {"risks": [{"type": "escalation", "evidence": 42}]},
        {"topics": [{"label": "sales", "confidence": "nan"}]},
        {"actions": [{}]},
        {"actions": [{"description": "send", "assignee": []}]},
    ],
)
def test_local_requires_well_formed_items(fields):
    assert_malformed(annotate("local-llm", json.dumps(fields)))


def test_local_requires_the_requested_section_and_reads_quoted_braces():
    assert_malformed(annotate("local-llm", '{"topics":[]}', mode="actions"))
    reply = json.dumps({"actions": [{"description": 'Review "}" in the draft.'}]})
    result = annotate("local-llm", reply, mode="actions")
    (action,) = result.normalized.action_items
    assert action.text == 'Review "}" in the draft.'
    assert action.segment_ids == [17]


@pytest.mark.parametrize("provider", ["local-llm", "openai", "anthropic"])
def test_explicit_empty_results_succeed_in_json_fences(provider):
    result = annotate(provider, '```json\n{"topics":[]}\n```')
    assert result.confidence > 0
    assert "error" not in result.raw_model_output
    assert not result.normalized.topics


def test_valid_cloud_nulls_and_local_confidence_limits_are_preserved():
    result = annotate("openai", '{"risk_tags":null,"topics":null,"action_items":null}')
    assert result.confidence > 0
    assert result.normalized.risk_tags == []
    reply = '{"topics":[{"label":"price","confidence":1.1},{"label":"cost","confidence":-2}]}'
    result = annotate("local-llm", reply)
    assert [t["confidence"] for t in result.raw_model_output["parsed"]["topics"]] == [1, 0]
