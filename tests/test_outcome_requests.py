"""Exercise outcome prompts, citation integrity and the installed command together."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from transcription import cli, semantic_adapter, writers
from transcription.local_llm_provider import MockLocalLLMProvider
from transcription.models import Segment, Transcript
from transcription.outcomes import LLMOutcomeExtractor, OutcomeExtractionError, OutcomeProcessor

SENTENCE = "We decided to ship Friday."


def transcript():
    segment = Segment(0, 0.25, 2.5, SENTENCE, speaker={"id": "spk_1"})
    return Transcript("call.wav", "en", [segment])


def response(**overrides):
    row = {
        "outcome_type": "decision",
        "summary": "Ship Friday",
        "segment_id": 0,
        "quote": "ship Friday",
        "confidence": 0.75,
        **overrides,
    }
    return json.dumps({"outcomes": [row]})


def local(text):
    adapter = semantic_adapter.LocalLLMSemanticAdapter(model="local-fixture")
    adapter._provider_available = True
    adapter._provider = MockLocalLLMProvider(default_response=text)
    return adapter


class Adapter:
    """Third-party adapters may supply the original annotation interface."""

    def __init__(self, *results):
        self.results = iter(results)
        self.contexts = []

    def annotate_chunk(self, text, context):
        assert "SEGMENTS:" in text
        self.contexts.append(context)
        value = next(self.results)
        if isinstance(value, Exception):
            raise value
        return SimpleNamespace(raw_model_output=value)


@pytest.mark.parametrize("speaker", [{"id": "spk_1"}, "spk_1"], ids=["metadata", "legacy-label"])
def test_model_response_survives_the_semantic_preview_limit(speaker):
    doc = transcript()
    doc.segments[0].speaker = speaker
    adapter = local(response(metadata={"detail": "é" * 650}))
    result = OutcomeProcessor(backend="llm", adapter=adapter).extract(doc)
    assert result.backend == "llm" and result.model == "local-fixture"
    (item,) = result.outcomes
    assert len(item.metadata["detail"]) == 650
    (citation,) = item.citations
    assert citation.to_dict() == {
        "segment_id": "0",
        "speaker_id": "spk_1",
        "start_time": 0.25,
        "end_time": 2.5,
        "quote": "ship Friday",
    }
    [(system, user)] = adapter._provider.calls
    assert '"outcomes"' in system and SENTENCE not in system
    assert "[0]" in user and "spk_1" in user and SENTENCE in user


def test_cloud_completion_runs_once_through_the_provider_with_a_running_loop():
    class Cloud(semantic_adapter.CloudLLMSemanticAdapter):
        async def _make_request_async(self, system, user):
            calls.append((system, user))
            return response(), 5

    calls = []
    adapter = Cloud(max_retries=0)

    async def invoke():
        return LLMOutcomeExtractor(adapter).extract(transcript())

    result = asyncio.run(invoke())
    assert result.outcomes[0].summary == "Ship Friday"
    [(system, user)] = calls
    assert '"outcomes"' in system and SENTENCE not in system
    assert SENTENCE in user and "SEGMENTS:" in user


def test_legacy_adapter_accepts_fenced_json_only_for_the_current_chunk():
    doc = transcript()
    doc.segments.append(Segment(8, 3.5, 5.0, "Next topic."))
    adapter = Adapter({"response": "```json\n" + response() + "\n```"}, {"response": response()})
    with pytest.raises(OutcomeExtractionError, match="chunk 2.*Unknown segment"):
        LLMOutcomeExtractor(adapter, max_segments_per_chunk=1).extract(doc)
    assert [context.segment_ids for context in adapter.contexts] == [[0], [8]]


@pytest.mark.parametrize("size", [0, -1, True, 1.5])
def test_invalid_batch_sizes(size):
    with pytest.raises(ValueError, match="positive integer"):
        LLMOutcomeExtractor(Adapter(), size)


def test_duplicate_source_ids_fail_before_a_request():
    doc = transcript()
    doc.segments.append(Segment(0, 2.5, 3.5, "Another source"))
    adapter = Adapter()
    with pytest.raises(OutcomeExtractionError, match="unique"):
        LLMOutcomeExtractor(adapter).extract(doc)
    assert not adapter.contexts
    with pytest.raises(ValueError, match="backend"):
        OutcomeProcessor(backend="typo")


def test_an_explicit_empty_response_and_empty_transcript_are_successful():
    adapter = Adapter({"response": '{"outcomes":[]}'})
    extractor = LLMOutcomeExtractor(adapter)
    assert not extractor.extract(transcript()).outcomes
    assert not extractor.extract(Transcript("empty.wav", "en", [])).outcomes
    assert len(adapter.contexts) == 1


@pytest.mark.parametrize(
    "payload",
    [
        None,
        {},
        {"error": "temporary"},
        {"response": None},
        {"response": "  "},
        {"response": "{"},
        {"response": "[]"},
        {"response": '{"topics":[]}'},
        {"response": '{"outcomes":[null]}'},
        {"response": response(outcome_type="unknown")},
        {"response": response(quote="We decided NOT to ship Friday.")},
        {"response": response(quote=None)},
        {"response": response(quote="   ")},
        {"response": response(segment_id="42")},
        {"response": response(summary="")},
        {"response": response(confidence=None)},
        {"response": response(confidence=True)},
        {"response": response(confidence=1.5)},
        {"response": response(confidence=float("nan"))},
        {"response": response(metadata=[])},
        {"response": '{"outcomes":[{"metadata":{"x":1e999}}]}'},
        TimeoutError("private provider detail"),
    ],
)
def test_provider_and_validation_errors_cannot_become_empty_reports(payload):
    with pytest.raises(OutcomeExtractionError, match="chunk 1") as error:
        LLMOutcomeExtractor(Adapter(payload)).extract(transcript())
    assert "private provider detail" not in str(error.value)


def save(root):
    path = root / "team notes.json"
    writers.write_json(transcript(), path)
    return path


def test_cli_json_pretty_filter_and_short_output_option(tmp_path, capsys):
    path = save(tmp_path)
    original = path.read_bytes()
    command = ["outcomes", "extract", str(path)]
    assert cli.main(command) == 0
    assert "Decisions" in capsys.readouterr().out
    assert cli.main([*command, "--json"]) == 0
    console = json.loads(capsys.readouterr().out)
    assert console["backend"] == "baseline"
    assert console["outcomes"][0]["citations"][0]["quote"] == SENTENCE
    target = tmp_path / "new" / "report.json"
    assert cli.main([*command, "--json", "-o", str(target)]) == 0
    assert json.loads(target.read_text(encoding="utf-8"))["outcomes"] == console["outcomes"]
    assert path.read_bytes() == original

    for kind, visible in (("risk", False), ("decision", True), ("all", True)):
        assert cli.main(["outcomes", "list", str(path), "--type", kind]) == 0
        assert ("Decisions" in capsys.readouterr().out) == visible


def test_cli_requires_explicit_model_requests(tmp_path, capsys, monkeypatch):
    command = ["outcomes", "extract", str(save(tmp_path)), "--json"]
    calls = []

    def provider(name, **options):
        calls.append((name, options))
        return local(response())

    monkeypatch.setattr(semantic_adapter, "create_adapter", provider)
    flags = ["--provider", "local-llm", "--model", "local-fixture"]
    assert cli.main([*command, *flags]) == 1
    assert "--backend llm" in capsys.readouterr().err
    with pytest.raises(SystemExit) as exc:
        cli.main(["outcomes", "list", command[2], "--backend", "llm"])
    assert exc.value.code == 2 and not calls
    capsys.readouterr()
    assert cli.main([*command, "--backend", "llm", *flags]) == 0
    assert calls == [("local-llm", {"model": "local-fixture"})]
    assert json.loads(capsys.readouterr().out)["backend"] == "llm"


def test_cli_checks_destination_before_requesting_inference(tmp_path, monkeypatch):
    path = save(tmp_path)
    alias = tmp_path / "other.json"
    alias.hardlink_to(path)
    original = path.read_bytes()

    def unexpected(*args, **kwargs):
        pytest.fail("Do not contact a provider for an invalid destination")

    monkeypatch.setattr(semantic_adapter, "create_adapter", unexpected)
    command = ["outcomes", "extract", str(path), "--backend", "llm", "--output"]
    for target in (path, alias, tmp_path, tmp_path / "new" / ".." / path.name):
        assert cli.main([*command, str(target)]) == 1
        assert path.read_bytes() == original
    assert not (tmp_path / "new").exists()


def test_unavailable_model_never_substitutes_a_baseline_report(tmp_path, capsys, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("private provider detail")

    path = save(tmp_path)
    report = tmp_path / "results.json"
    report.write_bytes(b"accepted")
    command = ["outcomes", "extract", str(path), "--backend", "llm", "-o", str(report)]
    monkeypatch.setattr(semantic_adapter, "create_adapter", fail)
    assert cli.main(command) == 1
    failure = capsys.readouterr()
    assert "semantic-openai" in failure.err and "private provider detail" not in failure.err
    assert not failure.out and report.read_bytes() == b"accepted"

    offline = semantic_adapter.LocalLLMSemanticAdapter()
    offline._provider_available = False
    monkeypatch.setattr(semantic_adapter, "create_adapter", lambda *args, **kwargs: offline)
    assert cli.main([*command, "--provider", "local-llm"]) == 1
    assert "provider extra" in capsys.readouterr().err
    assert report.read_bytes() == b"accepted"


def test_failed_later_chunk_cannot_publish_partial_results(tmp_path, monkeypatch):
    doc = Transcript("call.wav", "en", [Segment(i, i, i + 1, SENTENCE) for i in range(51)])
    path = tmp_path / "long.json"
    writers.write_json(doc, path)
    target = tmp_path / "prior.json"
    target.write_bytes(b"complete")
    adapter = Adapter({"response": response()}, TimeoutError())
    monkeypatch.setattr(semantic_adapter, "create_adapter", lambda *args: adapter)
    args = ["outcomes", "extract", str(path), "--backend", "llm", "-o", str(target)]
    assert cli.main(args) == 1
    assert [len(c.segment_ids) for c in adapter.contexts] == [50, 1]
    assert target.read_bytes() == b"complete"


def test_failed_atomic_publish_preserves_existing_output(tmp_path, monkeypatch):
    path = save(tmp_path)
    target = tmp_path / "prior.json"
    target.write_bytes(b"complete")

    def deny(source, destination):
        raise PermissionError("cannot publish")

    monkeypatch.setattr("transcription._file_io.os.replace", deny)
    assert cli.main(["outcomes", "extract", str(path), "-o", str(target)]) == 1
    assert target.read_bytes() == b"complete"
    assert not list(tmp_path.glob(".slower-whisper-*"))
