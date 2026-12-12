"""Local evaluation of the experimental speaker matcher, with no registry writes."""

from __future__ import annotations

import hashlib
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from .._speaker_samples import check_enrollment
from .._speaker_vectors import EmbeddingSpace, cosine_scorer, extend_centroid, prepare
from ..device import DeviceChoice, resolve_device
from ..speaker_identity import SpeakerEmbedder
from .results import BenchmarkResult, content_digest
from .runner import BenchmarkRunner
from .voice_manifest import Clip, Corpus, VoiceEvaluationError, load_corpus
from .voice_report import AGGREGATION, PROTOCOL, TrialResults, dataset_name, metrics
from .voice_scores import VoiceScores, validate_target


def _measure(corpus: Corpus, model: SpeakerEmbedder) -> tuple[TrialResults, str, EmbeddingSpace]:
    """Only the local stack frame holds gallery templates, private labels and clip hashes."""
    gallery: dict[str, tuple[np.ndarray, float]] = {}
    seen: set[str] = set()
    selection: list[tuple[str, str]] = []
    space: EmbeddingSpace | None = None

    def encode(clip: Clip) -> np.ndarray:
        nonlocal space
        # Use the same channel conversion, quality checks and encoder as registration.
        audio, rate = model._load_audio_segment(clip.path, None, None)
        if clip.split == "enrollment":
            check_enrollment(audio, rate, 0, None)
        digest = hashlib.sha256(rate.to_bytes(8, "little"))
        digest.update(np.ascontiguousarray(audio, dtype="<f4"))
        sha = digest.hexdigest()
        if sha in seen:
            raise VoiceEvaluationError("Repeated decoded recording. Use independent clips.")
        seen.add(sha)
        selection.append((clip.split, sha))

        sample = model._encode(audio, rate)
        if (
            sample.space is None
            or sample.space != model.embedding_space
            or (space is not None and sample.space != space)
        ):
            raise VoiceEvaluationError("Cannot mix unverified or incompatible embedding spaces.")
        vector, space = prepare(sample, space)
        return vector

    for clip in corpus.select("enrollment"):
        vector = encode(clip)
        if clip.speaker in gallery:
            gallery[clip.speaker] = extend_centroid(*gallery[clip.speaker], vector)
        else:
            gallery[clip.speaker] = (vector, 1.0)

    targets = {key: index for index, key in enumerate(gallery)}

    def score(probe: Clip, table: VoiceScores) -> None:
        compare = cosine_scorer(encode(probe))
        table.add(
            [compare(direction) for direction, _ in gallery.values()], targets.get(probe.speaker)
        )

    development = VoiceScores(len(gallery))
    for clip in corpus.select("development"):
        score(clip, development)
    conditions: dict[str, VoiceScores] = {}
    for clip in corpus.select("test"):
        if clip.condition not in conditions:
            conditions[clip.condition] = VoiceScores(len(gallery))
        score(clip, conditions[clip.condition])

    assert space is not None
    return TrialResults(development, conditions), content_digest(selection), space


class SpeakerIdentityBenchmarkRunner(BenchmarkRunner):
    """The enrollment, development and held-out sets form one indivisible experiment."""

    def __init__(
        self,
        manifest: Path,
        *,
        backend: str,
        device: DeviceChoice,
        max_unknown_far: float,
    ) -> None:
        validate_target(max_unknown_far)
        if backend not in ("speechbrain", "resemblyzer"):
            raise VoiceEvaluationError("Select a specific speaker model backend.")
        self._manifest = manifest
        super().__init__("speaker_identity", "local_audio", "test")
        self._backend = backend
        self._device = device
        self._max_far = max_unknown_far
        self._trials: TrialResults | None = None
        self._result: BenchmarkResult | None = None

    def run(self, limit: int | None = None, verbose: bool = False) -> BenchmarkResult:
        self._result = None
        self._trials = None
        self.runtime.clear()
        if limit is not None:
            raise VoiceEvaluationError("Evaluate all declared speaker trials together.")
        corpus = load_corpus(self._manifest)
        self.dataset = dataset_name(corpus.source)
        device = resolve_device(self._device, backend="torch", allow_fallback=False).device
        print(f"Speaker evaluation using {self._backend} on {device}", file=sys.stderr)
        if verbose:
            print(f"Evaluating {len(corpus.clips)} recordings without a registry.", file=sys.stderr)
        model = SpeakerEmbedder(backend=self._backend, device=device)
        trials, selection, space = _measure(corpus, model)
        if space.backend != self._backend:
            raise VoiceEvaluationError("Loaded embedding backend differs from the request.")
        self.runtime.update(
            backend=space.backend, model=space.model, model_revision=space.revision, device=device
        )
        summary = trials.summary(self._max_far)
        self.options = {
            "protocol": PROTOCOL,
            "source": corpus.source,
            "embedding_space": asdict(space),
            "max_unknown_far": self._max_far,
            "development_threshold": summary["threshold"],
            "aggregation": AGGREGATION,
            "gallery_size": trials.development.gallery_size,
            "enrollment_clips": len(corpus.select("enrollment")),
            "split_counts": dict(Counter(clip.split for clip in corpus.clips)),
        }
        result = BenchmarkResult(
            track=self.track,
            dataset=self.dataset,
            split=self.split,
            samples_evaluated=len(corpus.select("test")),
            samples_failed=0,
            metrics=metrics(summary),
            config=self._configuration(None),
            system_info=self._get_system_info(),
            dataset_digest=selection,
            manifest_digest=corpus.digest,
        )
        self._trials = trials
        self._result = result
        return result

    def report(self) -> dict[str, Any]:
        if self._trials is None or self._result is None:
            raise VoiceEvaluationError("No complete speaker evaluation is available.")
        return self._trials.report(self._result)
