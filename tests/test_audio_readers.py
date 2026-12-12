"""Verify the read cost and ownership of real WAV handles, including failure paths."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event
from types import SimpleNamespace

import numpy as np
import pytest

from transcription import audio_enrichment as enrichment
from transcription import audio_utils
from transcription.models import Segment, Transcript

sf = pytest.importorskip("soundfile")


@pytest.fixture
def recording(tmp_path, monkeypatch):
    path = tmp_path / "stereo.wav"
    rng = np.random.default_rng(533)
    samples = rng.integers(-32768, 32768, size=(32000, 2), dtype=np.int16)
    sf.write(path, samples, 16000, subtype="PCM_16")
    handles = []

    def track(*args, **kwargs):
        reader = sf.SoundFile(*args, **kwargs)
        handles.append(reader)
        return reader

    monkeypatch.setattr(audio_utils, "sf", SimpleNamespace(SoundFile=track))
    yield path, samples[:, 0].astype(np.float32) / 32768, handles
    assert all(handle.closed for handle in handles)


def test_one_reader_for_repeated_time_and_frame_seeks(recording):
    path, expected, handles = recording
    extractor = audio_utils.AudioSegmentExtractor(path)
    starts = [(i * 13 % 30) * 1000 for i in range(100)]
    for start in starts:
        result, rate = extractor.extract_segment_by_frames(start, start + 2000)
        assert rate == 16000
        np.testing.assert_array_equal(result, expected[start : start + 2000])
    assert len(handles) == 101 and all(item.closed for item in handles)
    handles.clear()
    with extractor.reader_session():
        with pytest.raises(RuntimeError, match="already"):
            with extractor.reader_session():
                pytest.fail("nested readers")
        for i, start in enumerate(starts):
            if i % 2:
                result, rate = extractor.extract_segment(start / 16000, (start + 2000) / 16000)
            else:
                result, rate = extractor.extract_segment_by_frames(start, start + 2000)
            assert rate == 16000
            np.testing.assert_array_equal(result, expected[start : start + 2000])
        assert len(handles) == 1 and not handles[0].closed
    assert handles[0].closed
    extractor.extract_segment(0, 0.5)
    assert len(handles) == 2 and handles[-1].closed


def test_four_simultaneous_reads_keep_distinct_cursors(recording, monkeypatch):
    path, expected, handles = recording
    extractor = audio_utils.AudioSegmentExtractor(path)
    barrier = Barrier(4, timeout=10)
    read = sf.SoundFile.read

    def simultaneous(handle, *args, **kwargs):
        barrier.wait()
        return read(handle, *args, **kwargs)

    monkeypatch.setattr(sf.SoundFile, "read", simultaneous)

    def fetch(start):
        return extractor.extract_segment_by_frames(start, start + 3072)[0]

    starts = [(i * 1301) % 28000 for i in range(40)]
    with extractor.reader_session(), ThreadPoolExecutor(max_workers=4) as pool:
        for start, data in zip(starts, pool.map(fetch, starts), strict=True):
            np.testing.assert_array_equal(data, expected[start : start + 3072])
    assert len(handles) == 5  # metadata and four live readers


def test_failed_seek_drops_the_handle_and_later_reads_recover(recording, monkeypatch):
    path, expected, handles = recording
    extractor = audio_utils.AudioSegmentExtractor(path)
    with extractor.reader_session():
        extractor.extract_segment(0, 0.125)

        def broken(*args):
            raise OSError("seek failed")

        monkeypatch.setattr(handles[-1], "seek", broken)
        with pytest.raises(RuntimeError, match="seek failed"):
            extractor.extract_segment(0.5, 0.75)
        assert handles[-1].closed
        data, _ = extractor.extract_segment_by_frames(15, 88)
        np.testing.assert_array_equal(data, expected[15:88])
        assert len(handles) == 3


def test_late_return_cannot_join_another_recording_pass(recording, monkeypatch):
    path, expected, handles = recording
    extractor = audio_utils.AudioSegmentExtractor(path)
    active, release = Event(), Event()
    read = sf.SoundFile.read

    def wait_for_release(handle, *args, **kwargs):
        active.set()
        assert release.wait(10)
        return read(handle, *args, **kwargs)

    monkeypatch.setattr(sf.SoundFile, "read", wait_for_release)
    with ThreadPoolExecutor(max_workers=1) as pool:
        with extractor.reader_session():
            first = pool.submit(extractor.extract_segment_by_frames, 0, 200)
            assert active.wait(10)
        with extractor.reader_session():
            release.set()
            np.testing.assert_array_equal(first.result(timeout=10)[0], expected[:200])
            assert handles[-1].closed
            extractor.extract_segment(0.125, 0.25)
        assert len(handles) == 3


def test_enrichment_opens_only_one_reader_for_a_hundred_segments(recording):
    path, _, handles = recording
    segments = [Segment(i, i / 100, (i + 1) / 100, "a") for i in range(100)]
    result = enrichment.enrich_transcript_audio(
        Transcript(path.name, "en", segments),
        path,
        enable_prosody=False,
        enable_emotion=False,
        compute_baseline=False,
    )
    assert len(handles) == 2
    assert result.meta["audio_enrichment"]["failed_count"] == 0


def test_model_error_joins_in_flight_measurements_before_returning(recording, monkeypatch):
    path, _, handles = recording
    active, joining, finished = Event(), Event(), Event()
    read = sf.SoundFile.read
    shutdown = ThreadPoolExecutor.shutdown

    def overlap(handle, *args, **kwargs):
        if handle.tell():
            active.set()
            assert joining.wait(10)
            data = read(handle, *args, **kwargs)
            finished.set()
            return data
        assert active.wait(10)
        return read(handle, *args, **kwargs)

    def release(executor, *args, **kwargs):
        joining.set()
        return shutdown(executor, *args, **kwargs)

    def fail_model(**kwargs):
        raise RuntimeError("model unavailable")

    monkeypatch.setattr(ThreadPoolExecutor, "shutdown", release)
    monkeypatch.setattr(sf.SoundFile, "read", overlap)
    monkeypatch.setattr(enrichment, "get_emotion_recognizer", fail_model)
    segments = [Segment(i, i, i + 1, "a") for i in range(2)]
    with pytest.raises(RuntimeError, match="model unavailable"):
        enrichment.enrich_transcript_audio(
            Transcript(path.name, "en", segments),
            path,
            enable_prosody=False,
            enable_emotion=True,
            max_workers=2,
        )
    assert finished.is_set() and len(handles) == 3 and all(h.closed for h in handles)
