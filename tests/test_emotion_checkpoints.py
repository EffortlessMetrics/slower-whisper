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
