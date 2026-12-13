"""Local cache behavior across CLI runs, fresh transcripts and concurrent readers."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import numpy as np
import pytest

from transcription import audio_enrichment as audio
from transcription import cli, enrichment_cache, writers
from transcription._emotion_source import identify_checkpoint
from transcription.cache import CachePaths
from transcription.config import EnrichmentConfig, Paths
from transcription.exceptions import ConfigurationError
from transcription.models import Segment, Transcript

sf = pytest.importorskip("soundfile")

TEXT = "unusual meeting note for this specific recording"


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("SLOWER_WHISPER_CACHE_ROOT", str(tmp_path / "local"))
    monkeypatch.delenv("SLOWER_WHISPER_ENRICH_USE_CACHE", raising=False)
    monkeypatch.setenv("HF_HOME", str(tmp_path / "local" / "hf"))
    monkeypatch.setenv("SLOWER_WHISPER_SAMPLES", str(tmp_path / "local" / "samples"))
    monkeypatch.setenv("TORCH_HOME", str(tmp_path / "local" / "torch"))
    return CachePaths.from_env().enrichment_root / "measurements.sqlite3"


def write_audio(path, tones=(160, 220, 300), rate=16000):
    path.parent.mkdir(exist_ok=True, parents=True)
    samples = [0.1 * np.sin(np.arange(rate) * (2 * np.pi * tone / rate)) for tone in tones]
    sf.write(path, np.concatenate(samples), rate)
    return path


def transcript(path, count=3):
    return Transcript(path.name, "en", [Segment(i, i, i + 1, TEXT) for i in range(count)])


def run(path, count=3, *, use_cache=True, **kwargs):
    return audio.enrich_transcript_audio(
        transcript(path, count), path, enable_emotion=False, use_cache=use_cache, **kwargs
    )


def states(result):
    return [s.audio_state for s in result.segments]


def report(result):
    return result.meta["audio_enrichment"]["cache"]


def test_default_and_explicit_bypass_neither_read_nor_write(store, tmp_path, monkeypatch):
    path = write_audio(tmp_path / "private-name.wav")
    extract = Mock(wraps=audio.extract_prosody)
    monkeypatch.setattr(audio, "extract_prosody", extract)
    original = audio.enrich_transcript_audio(transcript(path), path, enable_emotion=False)
    assert not store.parent.exists()
    assert "cache" not in original.meta["audio_enrichment"]
    first = run(path)
    before = store.read_bytes()
    second = run(path, use_cache=False)
    assert store.read_bytes() == before
    assert extract.call_count == 9
    assert states(original) == states(first) == states(second)
    if os.name == "posix":
        assert store.stat().st_mode & 0o077 == 0
        assert store.parent.stat().st_mode & 0o077 == 0
    assert TEXT.encode() not in before and path.name.encode() not in before
    with sqlite3.connect(store) as db:
        rows = db.execute("SELECT key, payload FROM measurements").fetchall()
    db.close()
    assert len(rows) == 3
    for key, payload in rows:
        assert len(key) == 32
        assert set(json.loads(payload)) == {"prosody", "emotion"}
    assert [s.audio_state for s in first.segments] == states(run(path))
    assert extract.call_count == 9


def test_reuse_survives_rename_and_new_context_recomputes_levels(store, tmp_path, monkeypatch):
    path = write_audio(tmp_path / "call.wav")
    cold = run(path, max_workers=3)
    assert report(cold) == {"hits": 0, "misses": 3, "writes": 3, "errors": 0}
    renamed = tmp_path / "copy.wav"
    shutil.copyfile(path, renamed)
    extract = Mock(wraps=audio.extract_prosody)
    monkeypatch.setattr(audio, "extract_prosody", extract)
    warm = run(renamed, max_workers=2)
    extract.assert_not_called()
    assert states(warm) == states(cold)
    assert report(warm) == {"hits": 3, "misses": 0, "writes": 0, "errors": 0}
    # Move a segment, duplicate it and change the surrounding speaker baseline.
    write_audio(renamed, (300, 300, 380))
    new = run(renamed)
    assert report(new)["hits"] == 2 and extract.call_count == 1
    assert new.segments[0].audio_state is not new.segments[1].audio_state
    assert states(new) == states(run(renamed, use_cache=False))
    assert (
        new.meta["audio_enrichment"]["speaker_baseline"]
        != cold.meta["audio_enrichment"]["speaker_baseline"]
    )
    absolute = run(renamed, compute_baseline=False)
    assert report(absolute)["hits"] == 3
    assert states(absolute) == states(run(renamed, compute_baseline=False, use_cache=False))


def test_emotion_algorithm_change_keeps_only_unaffected_cache_entries(monkeypatch):
    from transcription._emotion_source import Checkpoint, EmotionSources

    checkpoint = Checkpoint("local", None, "example")
    acoustic = enrichment_cache._Profile(True, None)
    dim = enrichment_cache._Profile(False, EmotionSources("cpu", checkpoint, None))
    both = enrichment_cache._Profile(True, EmotionSources("cpu", checkpoint, checkpoint))
    monkeypatch.setattr(enrichment_cache, "version", lambda _: "constant")
    original = [profile.fingerprint() for profile in (acoustic, dim, both)]
    monkeypatch.setattr(enrichment_cache, "_EMOTION_VERSION", 1)
    assert acoustic.fingerprint() == original[0]
    assert dim.fingerprint() != original[1]
    assert both.fingerprint() != original[2]


def test_text_audio_backend_and_algorithm_invalidation(store, tmp_path, monkeypatch):
    path = write_audio(tmp_path / "call.wav")
    run(path)
    edited = transcript(path)
    edited.segments[1].text = "Changed the words and their count."
    enriched = audio.enrich_transcript_audio(edited, path, enable_emotion=False, use_cache=True)
    assert report(enriched)["hits"] == 2
    write_audio(path, (160, 220, 275))
    assert report(run(path))["misses"] == 1
    monkeypatch.setattr(enrichment_cache, "_CACHE_VERSION", 2**16)
    assert report(run(path))["misses"] == 3
    monkeypatch.setattr(enrichment_cache, "version", lambda _: "different release")
    assert report(run(path))["misses"] == 3
    # The rate matters even if the decoded bytes are unchanged.
    samples = np.zeros(16000, dtype="float32")
    sf.write(path, samples, 16000)
    run(path, count=1)
    sf.write(path, samples, 8000)
    item = transcript(path, 1)
    item.segments[0].end = 2
    assert (
        report(audio.enrich_transcript_audio(item, path, enable_emotion=False, use_cache=True))[
            "hits"
        ]
        == 0
    )


def test_bad_segments_are_retried_and_do_not_poison_other_rows(store, tmp_path, monkeypatch):
    path = write_audio(tmp_path / "meeting.wav")
    original = audio.extract_prosody

    def faulty(*args, **kwargs):
        if kwargs["start_time"] == 1:
            raise ValueError("temporary failure")
        return original(*args, **kwargs)

    monkeypatch.setattr(audio, "extract_prosody", faulty)
    partial = run(path, max_workers=3)
    assert report(partial)["writes"] == 2
    assert partial.meta["audio_enrichment"]["failed_count"] == 1
    monkeypatch.setattr(audio, "extract_prosody", original)
    retried = run(path)
    assert report(retried)["hits"] == 2 and report(retried)["writes"] == 1
    assert retried.meta["audio_enrichment"]["success_count"] == 3
    assert b"temporary failure" not in store.read_bytes()


@pytest.mark.parametrize("bad", [b"not json", b'{"prosody":5,"emotion":null}', None])
def test_damaged_rows_become_misses_and_are_repaired(store, tmp_path, bad):
    path = write_audio(tmp_path / "meeting.wav")
    expected = states(run(path))
    with sqlite3.connect(store) as db:
        if bad is None:
            db.execute("UPDATE measurements SET digest=X'00' WHERE id=1")
        else:
            (key,) = db.execute("SELECT key FROM measurements WHERE id=1").fetchone()
            db.execute(
                "UPDATE measurements SET payload=?,digest=? WHERE id=1",
                (bad, hashlib.sha256(key + bad).digest()),
            )
    db.close()
    repaired = run(path)
    assert states(repaired) == expected
    assert report(repaired) == {"hits": 2, "misses": 1, "writes": 1, "errors": 1}
    assert report(run(path))["hits"] == 3


def test_unavailable_storage_falls_back_to_extraction(store, tmp_path):
    path = write_audio(tmp_path / "meeting.wav")
    store.parent.mkdir(parents=True)
    store.write_bytes(b"not a database")
    result = run(path)
    assert report(result) == {"bypassed": True}
    assert states(result) == states(run(path, use_cache=False))
    assert store.read_bytes() == b"not a database"


def test_insertions_are_bounded_across_reopens(store, tmp_path, monkeypatch):
    monkeypatch.setattr(enrichment_cache, "_MAX_ENTRIES", 3)
    path = write_audio(tmp_path / "meeting.wav", (150, 210, 280, 350))
    assert report(run(path, count=4))["writes"] == 4
    with sqlite3.connect(store) as db:
        assert db.execute("SELECT COUNT(*) FROM measurements").fetchone() == (3,)
    db.close()
    assert report(run(write_audio(path, (350,)), count=1))["hits"] == 1
    assert report(run(write_audio(path, (150,)), count=1))["hits"] == 0


def test_interleaved_cache_sessions_keep_their_results(store, tmp_path):
    path = write_audio(tmp_path / "meeting.wav")
    expected = states(run(path, use_cache=False))
    with ThreadPoolExecutor(max_workers=4) as workers:
        results = list(workers.map(lambda _: run(path, max_workers=2), range(8)))
    assert all(states(result) == expected for result in results)
    assert report(run(path))["hits"] == 3


def test_config_precedence_and_type_validation(tmp_path, store, monkeypatch):
    assert not EnrichmentConfig.from_sources().use_cache
    monkeypatch.setenv("SLOWER_WHISPER_ENRICH_USE_CACHE", "true")
    assert EnrichmentConfig.from_sources().use_cache
    path = tmp_path / "settings.json"
    path.write_text('{"use_cache":false}')
    assert not EnrichmentConfig.from_sources(config_file=path).use_cache
    args = cli.build_parser().parse_args(["enrich", "--config", str(path), "--cache"])
    assert cli._config_from_enrich_args(args).use_cache
    bypass = cli.build_parser().parse_args(["enrich", "--no-cache"])
    assert not cli._config_from_enrich_args(bypass).use_cache
    with pytest.raises(ConfigurationError):
        EnrichmentConfig(use_cache="false")
    with pytest.raises(ConfigurationError):
        run(tmp_path / "nothing.wav", use_cache=1)
    path.write_text('{"use_cache":"yes"}')
    with pytest.raises(ValueError):
        EnrichmentConfig.from_file(path)
    monkeypatch.setenv("SLOWER_WHISPER_ENRICH_USE_CACHE", "maybe")
    with pytest.raises(ValueError):
        EnrichmentConfig.from_env()
    assert not store.parent.exists()


def test_cli_preview_reprocess_bypass_and_scoped_clear(store, tmp_path, capsys):
    root = tmp_path / "project"
    paths = Paths(root)
    source = write_audio(paths.norm_dir / "meeting.wav")
    paths.json_dir.mkdir(parents=True)
    target = paths.json_dir / "meeting.json"
    writers.write_json(transcript(source), target)
    command = [
        "enrich",
        "--root",
        str(root),
        "--no-enable-emotion",
        "--no-enable-speaker-analytics",
    ]
    assert cli.main([*command, "--cache", "--dry-run"]) == 0
    assert not store.parent.exists()
    assert cli.main([*command, "--cache"]) == 0
    assert report(writers.load_transcript_from_json(target))["writes"] == 3
    previous = target.read_bytes()
    assert cli.main([*command, "--cache"]) == 0
    assert target.read_bytes() == previous
    assert cli.main([*command, "--cache", "--no-skip-existing"]) == 0
    assert report(writers.load_transcript_from_json(target))["hits"] == 3
    assert cli.main([*command, "--no-cache", "--no-skip-existing"]) == 0
    assert "cache" not in writers.load_transcript_from_json(target).meta["audio_enrichment"]
    assert cli.main(["cache", "--show"]) == 0
    assert str(store.parent) in capsys.readouterr().out
    weights = CachePaths.from_env().emotion_root / "model"
    weights.parent.mkdir(parents=True, exist_ok=True)
    weights.write_bytes(b"keep")
    unrelated = store.parent / "report.txt"
    unrelated.write_text("leave in place")
    assert cli.main(["cache", "--clear", "enrichment", "--force"]) == 0
    assert not store.exists() and weights.read_bytes() == b"keep"
    assert unrelated.read_text() == "leave in place"
    unrelated.unlink()
    assert report(run(source))["hits"] == 0
    assert cli.main(["cache", "--clear", "all", "--force"]) == 0
    assert not store.parent.exists() and target.exists() and source.exists()


def test_model_pins_use_installed_hub_commit_or_resolve_config(tmp_path, monkeypatch):
    hub = pytest.importorskip("huggingface_hub")
    revision = "fe" * 20
    cached = str(tmp_path / "snapshots" / revision / "config.json")
    download = Mock(side_effect=AssertionError("cache hit contacted the Hub"))
    monkeypatch.setattr(hub, "try_to_load_from_cache", Mock(return_value=cached))
    monkeypatch.setattr(hub, "hf_hub_download", download)
    assert identify_checkpoint("publisher/model", tmp_path).revision == revision
    download.assert_not_called()
    monkeypatch.setattr(hub, "try_to_load_from_cache", Mock(return_value=None))
    fetch = Mock(return_value=cached)
    monkeypatch.setattr(hub, "hf_hub_download", fetch)
    assert identify_checkpoint("publisher/model", tmp_path).revision == revision
    fetch.assert_called_once_with("publisher/model", "config.json", cache_dir=tmp_path)
    fetch.return_value = str(tmp_path / "unversioned" / "config.json")
    with pytest.raises(ValueError, match="revision"):
        identify_checkpoint("publisher/model", tmp_path)


def test_read_failure_disables_storage_for_rest_of_transcript(store, tmp_path, monkeypatch):
    path = write_audio(tmp_path / "call.wav")
    expected = states(run(path, use_cache=False))
    db = Mock()
    db.execute.side_effect = [None, None, None, sqlite3.OperationalError("database is locked")]
    monkeypatch.setattr(enrichment_cache.sqlite3, "connect", Mock(return_value=db))
    result = run(path, max_workers=2)
    assert states(result) == expected
    assert report(result) == {"hits": 0, "misses": 3, "writes": 0, "errors": 1}
    assert db.execute.call_count == 4
    db.close.assert_called_once()


def test_missing_energy_and_oversized_measurements_are_never_reused(store, tmp_path, monkeypatch):
    path = write_audio(tmp_path / "call.wav")
    real = audio.extract_prosody

    def damaged(*args, **kwargs):
        data = real(*args, **kwargs)
        if kwargs["start_time"] == 0:
            data["energy"]["db_rms"] = None
        if kwargs["start_time"] == 1:
            data["pitch"]["contour"] = "x" * (enrichment_cache._MAX_PAYLOAD + 1)
        return data

    with monkeypatch.context() as patch:
        patch.setattr(audio, "extract_prosody", damaged)
        assert report(run(path))["writes"] == 1
    repaired = run(path)
    assert report(repaired)["hits"] == 1
    assert states(repaired) == states(run(path, use_cache=False))
