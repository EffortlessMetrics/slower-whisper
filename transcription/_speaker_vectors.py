"""Embedding space identity, finite unit vectors and aggregation for speaker matching."""

from __future__ import annotations

import hashlib
import json
import logging
import math
from collections.abc import Callable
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
    """An immutable extracted template. NumPy views and computations lose provenance."""

    _space: EmbeddingSpace | None

    def __new__(cls, values: np.ndarray, space: EmbeddingSpace) -> SpeakerVector:
        array = np.asarray(values)
        if array.shape != (space.dimension,) or array.dtype.kind not in "fiu":
            raise ValueError("Embedding shape disagrees with the model")
        # Own the coordinates on a read-only buffer, independent of the caller's array.
        vector = np.frombuffer(array.tobytes(), dtype=array.dtype).view(cls)
        vector._space = space
        return vector

    def __array_finalize__(self, source: Any) -> None:
        self._space = None

    @property
    def space(self) -> EmbeddingSpace | None:
        return self._space

    def __repr__(self) -> str:
        return "<speaker template withheld>"

    __str__ = __repr__


def unit_vector(embedding: np.ndarray) -> np.ndarray:
    """Reject invalid inputs without interpolating their biometric values into errors."""
    values = np.asarray(embedding)
    if values.ndim != 1 or values.size == 0 or values.dtype.kind not in "fiu":
        raise ValueError("Embedding must be a non-empty 1D numeric vector")
    values = values.astype(np.float64)
    scale = float(np.max(np.abs(values)))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Embedding must be finite and have a positive norm")
    values /= scale
    return (values / float(np.linalg.norm(values))).astype("<f4")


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


def extend_centroid(
    direction: np.ndarray, length: float, sample: np.ndarray
) -> tuple[np.ndarray, float]:
    """Give each unit sample equal weight, using the registry's stored float32 direction."""
    total = direction.astype(np.float64) * length + sample
    return unit_vector(total), float(np.linalg.norm(total))


def cosine_scorer(query: np.ndarray) -> Callable[[np.ndarray], float]:
    """Compare a prepared query with float32 directions in its own space."""
    vector = query.astype(np.float64)
    energy = float(vector @ vector)

    def score(template: np.ndarray) -> float:
        # Stored unit vectors are only approximately unit length.
        target = template.astype(np.float64)
        scale = math.sqrt(energy * float(target @ target))
        return min(1.0, max(-1.0, float(vector @ target) / scale))

    return score
