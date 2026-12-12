"""Exercise session observation, flush and retention through the installed Python API."""

from __future__ import annotations

import gc
import wave
import weakref

import pytest

from transcription import StreamConfig, StreamingEnrichmentConfig, StreamingEnrichmentSession
from transcription.post_process import PostProcessConfig, PostProcessor
from transcription.role_inference import RoleInferenceConfig, RoleInferrer
from transcription.streaming import StreamEventType


@pytest.fixture
def recording(tmp_path):
    pytest.importorskip("soundfile")
    path = tmp_path / "recording.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, 16_000, 0, "NONE", "NONE"))
        wav.writeframes(bytes(5 * 16_000 * 2))
    return path


class Observer:
    def __init__(self):
        self.turns = []
        self.roles = []
        self.topics = []
        self.segments = []

    def on_speaker_turn(self, turn):
        self.turns.append({**turn, "segment_ids": list(turn["segment_ids"])})
        turn.clear()

    def on_role_assigned(self, payload):
        self.roles.append(payload.to_dict())

    def on_topic_boundary(self, payload):
        self.topics.append(payload.to_dict())
        payload.keywords_previous.clear()

    def on_segment_finalized(self, segment):
        self.segments.append(segment.segment_id)


def chunk(start, end, speaker, text):
    return {"start": start, "end": end, "speaker_id": speaker, "text": text}


@pytest.mark.parametrize("emit_ids", [False, True])
def test_polling_and_finalization(recording, monkeypatch, emit_ids):
    inputs = [
        chunk(0.0, 0.3, "A", "Thank you for calling."),
        chunk(1.0, 1.2, "A", "How can I help?"),
        chunk(2.0, 2.4, "B", "I have a billing question."),
        chunk(3.0, 3.3, "A", "Which account?"),
    ]

    def run(poll):
        settings = PostProcessConfig(
            enabled=True,
            enable_roles=True,
            enable_topics=True,
            role_config=RoleInferenceConfig(enabled=True, min_confidence=0.0),
            role_decision_turns=100,
            role_decision_seconds=1000,
        )
        config = StreamingEnrichmentConfig(
            base_config=StreamConfig(max_gap_sec=0.1, emit_ids=emit_ids),
            post_process_config=settings,
        )
        observer = Observer()
        session = StreamingEnrichmentSession(recording, config=config, callbacks=observer)
        process = session._post_processor.process_segment
        contexts = []

        def capture(ctx, **kwargs):
            contexts.append((ctx.segment_id, kwargs["turn_duration_ms"]))
            return process(ctx, **kwargs)

        monkeypatch.setattr(session._post_processor, "process_segment", capture)
        with pytest.raises(ValueError, match="Chunk end"):
            session.ingest_chunk(chunk(1, 0, "B", "rejected"))
        events = []
        for index, item in enumerate(inputs):
            events.extend(session.ingest_chunk(item))
            if poll:
                stats = session.get_stats()
                assert stats["chunk_count"] == index + 1
                assert stats["segment_count"] == index
                assert stats["topics"] == len(session.get_topics()) == int(index == 3)
                assert stats["role_assignments"] == 0
                assert not session.get_role_assignments()
                assert not observer.topics and not observer.roles

        if poll:
            preview = session.get_topics()[0]
            preview["turn_ids"].clear()
            preview["keywords"].clear()
            assert session.get_topics()[0]["turn_ids"] == ["turn_0"]
            assert session.get_topics()[0]["keywords"]

        events.extend(session.end_of_stream())
        assert session.end_of_stream() == []
        finals = [e.segment for e in events if e.type == StreamEventType.FINAL_SEGMENT]
        ids = [f"seg-{i}" for i in range(4)] if emit_ids else list(range(4))
        expected = ids if emit_ids else [None] * 4
        assert [s.segment_id for s in finals] == observer.segments == expected
        assert [t["segment_ids"] for t in observer.turns] == [ids[:2], ids[2:3], ids[3:]]
        assert [t["speaker_id"] for t in observer.turns] == ["A", "B", "A"]
        assert [key for key, _ in contexts] == (ids if emit_ids else [f"seg_{i}" for i in ids])
        assert [ms for _, ms in contexts] == pytest.approx([300, 1200, 400, 300])
        assert len(observer.roles) == len(observer.topics) == 1
        assert observer.roles[0]["trigger"] == "finalize"
        assert observer.roles[0]["timestamp"] == observer.topics[0]["boundary_time"] == 3.3
        assert observer.topics[0]["new_topic_id"] == ""
        topics = session.get_topics()
        assert len(topics) == 1
        assert topics[0]["turn_ids"] == ["turn_0", "turn_1", "turn_2"]
        assert topics[0]["keywords"] == observer.topics[0]["keywords_previous"]
        assert topics[0]["keywords"]
        roles = session.get_role_assignments()
        assert roles == observer.roles[0]["assignments"]
        assert set(roles) == {"A", "B"}
        stats = session.get_stats()
        assert stats["chunk_count"] == stats["segment_count"] == 4
        assert stats["topics"] == 1 and stats["role_assignments"] == 2
        session.reset()
        assert session.end_of_stream() == []
        assert session.get_stats()["chunk_count"] == 0
        assert not session.get_topics() and not session.get_role_assignments()
        assert len(observer.roles) == len(observer.topics) == 1
        return stats, roles, topics, observer.turns, observer.roles, observer.topics

    assert run(True) == run(False)


def test_open_turn_releases_audio_analysis(recording, monkeypatch):
    class Analysis(dict):
        pass

    analyses = []

    def analyze(**kwargs):
        result = Analysis(features=bytes(4096))
        analyses.append(weakref.ref(result))
        return result

    monkeypatch.setattr("transcription.streaming_enrich._enrich_segment_with_extractor", analyze)
    config = StreamingEnrichmentConfig(
        base_config=StreamConfig(max_gap_sec=0.01),
        enable_prosody=True,
    )
    session = StreamingEnrichmentSession(recording, config=config)
    for i in range(100):
        session.ingest_chunk(chunk(i * 0.05, i * 0.05 + 0.02, "A", "hello"))
    gc.collect()
    assert len(analyses) == session.get_stats()["segment_count"] == 99
    assert all(ref() is None for ref in analyses)
    session.end_of_stream()


def test_role_evidence_retries_with_a_bounded_window(monkeypatch):
    attempts = []
    infer = RoleInferrer.infer_roles

    def intermittent(self, turns):
        attempts.append([t["text"] for t in turns])
        if len(attempts) <= 2:
            raise RuntimeError("unavailable")
        return infer(self, turns)

    monkeypatch.setattr(RoleInferrer, "infer_roles", intermittent)
    config = PostProcessConfig(enabled=True, enable_roles=True, role_decision_turns=2)
    processor = PostProcessor(config)
    for i in range(10):
        processor.process_turn(chunk(i, i + 0.3, "A", str(i)))
    assert attempts == [["0", "1"], ["1", "2"], ["2", "3"]]
    assert not processor._turns
    processor.get_role_assignments()["A"].evidence.append("mutated")
    assert "mutated" not in processor.get_role_assignments()["A"].evidence
    processor.finalize()
    assert len(attempts) == 3


def test_first_turn_sets_the_elapsed_time_origin_and_finalize_is_idempotent():
    decisions = []
    config = PostProcessConfig(enabled=True, enable_roles=True, role_decision_seconds=3.0)
    processor = PostProcessor(config, on_role_assigned=decisions.append)
    processor.process_turn(chunk(60, 61, "A", "hello"))
    assert not decisions and not processor.get_role_assignments()
    processor.process_turn(chunk(62, 63, "B", "hi"))
    processor.finalize()
    processor.finalize()
    assert [item.trigger for item in decisions] == ["elapsed_time"]
    assert decisions[0].timestamp == 63


def test_no_roles_no_turn_history_and_independent_snapshots():
    processor = PostProcessor(PostProcessConfig(enabled=True, enable_topics=True))
    for i in range(16):
        processor.process_turn({"id": str(i), **chunk(i, i + 0.5, "A", "billing question")})
    assert not processor._turns
    for closed in (False, True):
        if closed:
            processor.finalize()
        preview = processor.get_topics()[0]
        preview.speaker_ids.clear()
        preview.keywords.clear()
        preview.turn_ids.clear()
        topic = processor.get_topics()[0]
        assert topic.speaker_ids == ["A"]
        assert topic.keywords == ["billing", "question"]
        assert len(topic.turn_ids) == 16
