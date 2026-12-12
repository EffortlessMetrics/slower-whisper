"""Embedding space identity, finite unit vectors and aggregation for speaker matching."""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import asdict, dataclass
from importlib.metadata import version
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class EmbeddingSpace:
    """The full comparison contract, independent of any specific speaker."""

    backend: str
    model: str
    revision: str
    dimension: int
    preprocessing: str
    normalization: str = "l2-float32-v1"

    def __post_init__(self) -> None:
        for value in (self.backend, self.model, self.revision, self.preprocessing):
            if not isinstance(value, str) or not value.strip():
                raise ValueError("A complete embedding space is required")
        if (
            isinstance(self.dimension, bool)
            or not isinstance(self.dimension, int)
            or self.dimension <= 0
        ):
            raise ValueError("Invalid embedding dimension")
        if self.normalization != "l2-float32-v1":
            raise ValueError("Unsupported embedding normalization")

    def key(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))


def model_space(backend: str, model: Any, dimension: int) -> EmbeddingSpace:
    """Identify the loaded parameters, including local or replaced model weights."""
    if backend == "speechbrain":
        name = "speechbrain/spkrec-ecapa-voxceleb"
        prep = "mono-mean/torchaudio-resample-16k/encode-batch"
        network = model.mods
    else:
        name = "resemblyzer/VoiceEncoder"
        prep = "mono-mean/preprocess-wav/embed-utterance"
        network = model
    weights = network.state_dict()
    if not weights:
        raise ValueError("Cannot identify empty speaker model weights")
    hasher = hashlib.sha256()
    for key in sorted(weights):
        value = weights[key].detach().cpu().contiguous().numpy()
        hasher.update(json.dumps([key, value.dtype.str, value.shape]).encode())
        hasher.update(value.tobytes())
    return EmbeddingSpace(
        backend,
        name,
        "sha256:" + hasher.hexdigest(),
        dimension,
        f"{backend}-{version(backend)}/{prep}",
    )


class SpeakerVector(np.ndarray):
    """Keep an extracted vector's origin while preserving the ndarray API."""

    space: EmbeddingSpace | None

    def __new__(cls, values: np.ndarray, space: EmbeddingSpace) -> SpeakerVector:
        vector = np.asarray(values).view(cls)
        if vector.shape != (space.dimension,):
            raise ValueError("Embedding shape disagrees with the model")
        vector.space = space
        return vector

    def __array_finalize__(self, source: Any) -> None:
        self.space = getattr(source, "space", None)

    def __repr__(self) -> str:
        return "<speaker template withheld>"

    __str__ = __repr__


def unit_vector(embedding: np.ndarray) -> np.ndarray:
    """Reject invalid inputs without interpolating their biometric values into errors."""
    values = np.asarray(embedding)
    if values.ndim != 1 or values.size == 0 or values.dtype.kind not in "fiu":
        raise ValueError("Embedding must be a non-empty 1D numeric vector")
    values = values.astype(np.float64)
    norm = float(np.linalg.norm(values))
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError("Embedding must be finite and have a positive norm")
    return (values / norm).astype("<f4")


def prepare(
    embedding: np.ndarray, space: EmbeddingSpace | None
) -> tuple[np.ndarray, EmbeddingSpace]:
    vector = unit_vector(embedding)
    source = getattr(embedding, "space", None)
    if source is not None and space is not None and source != space:
        raise ValueError("Embedding origin differs from the requested space")
    space = space or source
    if space is None:
        # Compatibility for applications supplying their own anonymous arrays.
        # Never infer a backend from dimensions or installed packages.
        logger.warning(
            "Unlabelled speaker vector belongs to the caller's unverified space. "
            "Supply space=EmbeddingSpace(...) when using an external model."
        )
        space = EmbeddingSpace(
            "external", "unspecified", "unverified", len(vector), "caller-defined"
        )
    if space.dimension != len(vector):
        raise ValueError("Embedding dimension differs from its declared space")
    return vector, space
