"""Inference for the two supported Wav2Vec2 speech emotion checkpoints.

Imported lazily by emotion.py. Both checkpoints use a hidden-size dense layer
after mean pooling. The generic Transformers sequence classifier uses a different
projection and silently initializes new weights when loading either checkpoint.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any

import torch
from torch import nn
from transformers import Wav2Vec2Model, Wav2Vec2PreTrainedModel
from transformers.modeling_outputs import SequenceClassifierOutput


class Wav2Vec2ForEmotion(Wav2Vec2PreTrainedModel):
    """Match the encoder and trained classifier names in the published weights."""

    def __init__(self, config: Any, *, dimensional: bool) -> None:
        super().__init__(config)
        self.wav2vec2 = Wav2Vec2Model(config)
        size = config.hidden_size
        # audEERING names the regression layer out_proj, ehcalabres uses output.
        output_name = "out_proj" if dimensional else "output"
        self.classifier = nn.Sequential(
            OrderedDict(
                [
                    ("dense", nn.Linear(size, size)),
                    ("activation", nn.Tanh()),
                    (output_name, nn.Linear(size, config.num_labels)),
                ]
            )
        )
        self.post_init()

    def forward(
        self, input_values: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> SequenceClassifierOutput:
        # Each call contains a single unpadded segment.
        encoded = self.wav2vec2(input_values, attention_mask=attention_mask)
        return SequenceClassifierOutput(
            logits=self.classifier(encoded.last_hidden_state.mean(dim=1))
        )


def load_checkpoint(
    name: str, *, dimensional: bool, cache_dir: str, revision: str | None = None
) -> Wav2Vec2ForEmotion:
    """Require a complete inference graph, including the trained output layer."""
    model, info = Wav2Vec2ForEmotion.from_pretrained(
        name,
        cache_dir=cache_dir,
        revision=revision,
        dimensional=dimensional,
        use_safetensors=True,
        output_loading_info=True,
    )
    if not isinstance(model, Wav2Vec2ForEmotion):
        raise TypeError("Expected a Wav2Vec2 emotion model")
    if info["missing_keys"] or info["mismatched_keys"] or info["error_msgs"]:
        raise ValueError("Incomplete or incompatible Wav2Vec2 emotion checkpoint")
    labels = model.config.id2label
    if dimensional and labels != {0: "arousal", 1: "dominance", 2: "valence"}:
        raise ValueError("Expected dimensional labels in arousal, dominance, valence order")
    if not dimensional and (len(labels) < 2 or len(set(labels.values())) != len(labels)):
        raise ValueError("Expected distinct categorical emotion labels")
    return model
