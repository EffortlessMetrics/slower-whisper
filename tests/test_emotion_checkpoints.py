"""Exercise the real Transformers loading path using small, local safetensors."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import pytest

from transcription import EnrichmentConfig, emotion, enrich_transcript
from transcription.models import Segment, Transcript

pytestmark = pytest.mark.skipif(not emotion.EMOTION_AVAILABLE, reason="requires the emotion extra")


def write_checkpoint(path: Path, *, dimensional: bool, incomplete: bool = False) -> None:
    """Build a checkpoint independently of the production classifier implementation."""
    import torch
    from safetensors.torch import save_file
    from transformers import Wav2Vec2Config, Wav2Vec2FeatureExtractor, Wav2Vec2Model

    labels = ["arousal", "dominance", "valence"] if dimensional else ["calm", "happy", "sad"]
    config = Wav2Vec2Config(
        hidden_size=8,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=16,
        conv_dim=(8, 8, 8, 8),
        conv_stride=(5, 4, 4, 4),
        conv_kernel=(10, 4, 4, 4),
        num_conv_pos_embeddings=4,
        num_conv_pos_embedding_groups=2,
        id2label=dict(enumerate(labels)),
        label2id={v: i for i, v in enumerate(labels)},
        mask_time_prob=0.0,
    )
    config.save_pretrained(path)
    Wav2Vec2FeatureExtractor(return_attention_mask=True).save_pretrained(path)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(112)
        encoder = Wav2Vec2Model(config)
    state = {f"wav2vec2.{key}": tensor for key, tensor in encoder.state_dict().items()}
    # Dense output is 1.0 so the second projection can distinguish tanh from
    # a linear forward. Use the exact state dict keys of the two public models.
    output = "out_proj" if dimensional else "output"
    state["classifier.dense.weight"] = torch.zeros(8, 8)
    state["classifier.dense.bias"] = torch.ones(8)
    state[f"classifier.{output}.weight"] = torch.eye(3, 8) * torch.tensor([[1.0], [0.5], [0.25]])
    if not incomplete:
        state[f"classifier.{output}.bias"] = torch.tensor([0.0, 0.1, 0.2])
    save_file(state, path / "model.safetensors", metadata={"format": "pt"})


@pytest.fixture(autouse=True)
def isolate_model_cache(monkeypatch):
    monkeypatch.setattr(emotion, "_recognizer_instance", None)
    monkeypatch.setattr(emotion, "_recognizer_profile", None)


def test_enrichment_uses_both_configured_trained_heads(tmp_path, monkeypatch):
    """Prove configuration, real waveform preprocessing, both projections and label order."""
    import torch

    dim, cat = tmp_path / "dim", tmp_path / "cat"
    write_checkpoint(dim, dimensional=True)
    write_checkpoint(cat, dimensional=False)
    monkeypatch.setenv("SLOWER_WHISPER_ENRICH_DIMENSIONAL_MODEL_NAME", str(tmp_path / "unused"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    path = tmp_path / "tone.wav"
    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16_000)
        audio.writeframes((1000 * np.sin(np.arange(16000) * 0.02)).astype("<i2").tobytes() * 2)

    transcript = Transcript(
        file_name=path.name,
        language="en",
        segments=[Segment(id=i, start=i, end=i + 1, text="tone") for i in range(2)],
    )
    config = EnrichmentConfig(
        device="cpu",
        enable_prosody=False,
        max_workers=2,
        enable_emotion=True,
        enable_categorical_emotion=True,
        dimensional_model_name=str(dim),
        categorical_model_name=str(cat),
    )
    enriched = enrich_transcript(transcript, path, config)
    state = enriched.segments[0].audio_state
    assert enriched.meta["audio_enrichment"]["effective_workers"] == 2
    assert state == enriched.segments[1].audio_state
    assert state["extraction_status"]["errors"] == []
    values = state["emotion"]
    logits = np.tanh(1.0) * np.array([1.0, 0.5, 0.25]) + [0, 0.1, 0.2]
    for label, expected in zip(("arousal", "dominance", "valence"), logits, strict=True):
        assert values[label]["score"] == round(expected, 3)
    probabilities = np.exp(logits) / np.exp(logits).sum()
    assert values["categorical"]["all_scores"] == dict(
        zip(("calm", "happy", "sad"), probabilities.round(3), strict=True)
    )


@pytest.mark.parametrize("dimensional", [True, False])
def test_incomplete_classifier_fails_closed(tmp_path, dimensional):
    from transcription._emotion_model import load_checkpoint

    write_checkpoint(tmp_path, dimensional=dimensional, incomplete=True)
    with pytest.raises(ValueError, match="Incomplete"):
        load_checkpoint(str(tmp_path), dimensional=dimensional, cache_dir=str(tmp_path))


def set_logits(path, *, dimensional, values):
    """Set a known output at the last projection of a local checkpoint."""
    import torch
    from safetensors.torch import load_file, save_file

    write_checkpoint(path, dimensional=dimensional)
    file = path / "model.safetensors"
    weights = load_file(file)
    head = "classifier.out_proj" if dimensional else "classifier.output"
    weights[f"{head}.weight"] = torch.zeros_like(weights[f"{head}.weight"])
    weights[f"{head}.bias"] = torch.tensor(values, dtype=torch.float32)
    save_file(weights, file, metadata={"format": "pt"})


@pytest.mark.parametrize(
    ("logits", "ranking", "confidence"),
    [
        ([0.0, 0.0003, -3.0], ("happy", "calm"), (0.488, 0.488)),
        ([0.0, 0.0, 0.0], ("calm", "happy"), (0.333, 0.333)),
        ([200.0, -0.1, 0.1], ("calm", "sad"), (1.0, 0.0)),
    ],
)
def test_categorical_ranks_before_rounding(tmp_path, logits, ranking, confidence):
    set_logits(tmp_path, dimensional=False, values=logits)
    recognizer = emotion.EmotionRecognizer(device="cpu", categorical_model_name=str(tmp_path))
    result = recognizer.extract_emotion_categorical(np.zeros(16000), 16000)["categorical"]
    assert (result["primary"], result["secondary"]) == ranking
    assert (result["confidence"], result["secondary_confidence"]) == confidence
    assert tuple(result["all_scores"][label] for label in ranking) == confidence


@pytest.mark.parametrize("dimensional", [True, False])
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_invalid_logits_fail_without_a_measurement(tmp_path, dimensional, bad):
    set_logits(tmp_path, dimensional=dimensional, values=[0.4, bad, 0.8])
    recognize = emotion.EmotionRecognizer(
        device="cpu", dimensional_model_name=str(tmp_path), categorical_model_name=str(tmp_path)
    )
    extract = (
        recognize.extract_emotion_dimensional
        if dimensional
        else recognize.extract_emotion_categorical
    )
    with pytest.raises(ValueError, match="finite"):
        extract(np.zeros(16000), 16000)


def test_recognizer_cache_is_scoped_by_model_and_device(monkeypatch):
    monkeypatch.setenv("SLOWER_WHISPER_ENRICH_DIMENSIONAL_MODEL_NAME", "one")
    first = emotion.get_emotion_recognizer(device="cpu")
    assert first is emotion.get_emotion_recognizer(device="cpu", dimensional_model_name="one")
    assert first is not emotion.get_emotion_recognizer(device="cuda")
    monkeypatch.setenv("SLOWER_WHISPER_ENRICH_DIMENSIONAL_MODEL_NAME", "two")
    second = emotion.get_emotion_recognizer(device="cpu")
    assert first is not second
    assert first._dimensional_name == "one"
    assert second._dimensional_name == "two"


@pytest.mark.parametrize("dimensional", [True, False])
def test_pooling_precedes_nonlinear_classifier(tmp_path, dimensional, monkeypatch):
    """Unequal frames distinguish a pooled classifier from per-frame scoring."""
    from types import SimpleNamespace

    import torch

    from transcription._emotion_model import load_checkpoint

    write_checkpoint(tmp_path, dimensional=dimensional)
    model = load_checkpoint(str(tmp_path), dimensional=dimensional, cache_dir=str(tmp_path))
    frames = torch.zeros(1, 3, 8)
    frames[0, 0, 0] = 3.0
    frames[0, 1, 1] = -6.0
    frames[0, 2, 2] = 1.5
    monkeypatch.setattr(
        model.wav2vec2,
        "forward",
        lambda *args, **kwargs: SimpleNamespace(last_hidden_state=frames),
    )
    with torch.no_grad():
        model.classifier.dense.weight.copy_(torch.eye(8))
        logits = model(torch.zeros(1, 16000)).logits
    expected = torch.tanh(torch.tensor([[2.0, -1.0, 1.5]]))
    expected = expected * torch.tensor([1.0, 0.5, 0.25]) + torch.tensor([0.0, 0.1, 0.2])
    torch.testing.assert_close(logits, expected)


def test_segment_cache_reuses_inference_and_invalidates_replaced_weights(tmp_path, monkeypatch):
    """Exercise real preprocessing and both classifier paths without any model downloads."""
    from unittest.mock import Mock

    import torch
    from safetensors.torch import load_file, save_file

    from transcription import audio_enrichment as audio

    monkeypatch.setenv("SLOWER_WHISPER_CACHE_ROOT", str(tmp_path / "cache"))
    dim, cat = tmp_path / "dim", tmp_path / "cat"
    write_checkpoint(dim, dimensional=True)
    write_checkpoint(cat, dimensional=False)
    path = tmp_path / "same-audio.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", "NONE"))
        wav.writeframes((1000 * np.sin(np.arange(16000) * 0.02)).astype("<i2").tobytes())

    def run(*, categorical=False, text="tone"):
        item = Transcript(path.name, "en", [Segment(0, 0, 1, text)])
        config = EnrichmentConfig(
            enable_prosody=False,
            enable_emotion=True,
            enable_categorical_emotion=categorical,
            dimensional_model_name=str(dim),
            categorical_model_name=str(cat),
            device="cpu",
            use_cache=True,
        )
        result = enrich_transcript(item, path, config)
        return result.segments[0].audio_state, result.meta["audio_enrichment"]["cache"]

    initial, stats = run()
    assert stats == {"misses": 1, "writes": 1, "hits": 0, "errors": 0}
    with monkeypatch.context() as patch:
        # Changing the text cannot affect audio-only emotion inference.
        patch.setattr(audio, "get_emotion_recognizer", Mock(side_effect=AssertionError))
        cached, stats = run(text="corrected text")
        assert stats["hits"] == 1 and cached == initial

    # Replace the projection without changing model ID, config, labels or file size.
    weights = dim / "model.safetensors"
    state = load_file(weights)
    state["classifier.out_proj.bias"] = torch.tensor([-0.2, 0.1, 0.2])
    new_weights = tmp_path / "changed.safetensors"
    save_file(state, new_weights, metadata={"format": "pt"})
    new_weights.replace(weights)
    updated, stats = run()
    assert stats["misses"] == 1 and stats["writes"] == 1
    assert updated["emotion"]["arousal"]["score"] == round(np.tanh(1.0) - 0.2, 3)
    assert updated["emotion"] != initial["emotion"]
    assert run()[1]["hits"] == 1

    combined, stats = run(categorical=True)
    assert stats["misses"] == 1 and stats["writes"] == 1
    assert {"categorical", "valence", "arousal", "dominance"} <= combined["emotion"].keys()
    assert run(categorical=True)[1]["hits"] == 1


@pytest.mark.parametrize("failure", ["incomplete", "categorical", "dimensional"])
def test_segment_cache_does_not_keep_a_partial_emotion_result(tmp_path, monkeypatch, failure):
    import json

    from transcription import audio_enrichment as audio
    from transcription.writers import write_json

    monkeypatch.setenv("SLOWER_WHISPER_CACHE_ROOT", str(tmp_path / "cache"))
    dim, cat = tmp_path / "dim", tmp_path / "cat"
    if failure == "dimensional":
        set_logits(dim, dimensional=True, values=[0.2, np.inf, 0.7])
    else:
        write_checkpoint(dim, dimensional=True)
    if failure == "categorical":
        set_logits(cat, dimensional=False, values=[0.2, np.nan, 0.7])
    else:
        write_checkpoint(cat, dimensional=False, incomplete=failure == "incomplete")
    path = tmp_path / "example.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", "NONE"))
        wav.writeframes((np.arange(16000) % 500).astype("<i2").tobytes())
    for _ in range(2):
        result = audio.enrich_transcript_audio(
            Transcript(path.name, "en", [Segment(0, 0, 1, "tone")]),
            path,
            enable_prosody=False,
            enable_categorical_emotion=True,
            use_cache=True,
            device="cpu",
            dimensional_model_name=str(dim),
            categorical_model_name=str(cat),
        )
        info = result.meta["audio_enrichment"]
        assert info["partial_count"] == 1
        assert info["cache"] == {"misses": 1, "writes": 0, "hits": 0, "errors": 0}
        target = tmp_path / "result.json"
        write_json(result, target)
        state = json.loads(target.read_bytes())["segments"][0]["audio_state"]
        json.dumps(state, allow_nan=False)
        status = state["extraction_status"]
        if failure == "dimensional":
            assert status["emotion_dimensional"] == "failed"
            assert status["emotion_categorical"] == "success"
            assert set(state["emotion"]) == {"categorical"}
        else:
            assert status["emotion_categorical"] == "failed"
            assert status["emotion_dimensional"] == "success"
            assert set(state["emotion"]) == {"arousal", "dominance", "valence"}
