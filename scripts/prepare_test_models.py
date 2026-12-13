"""Verify the four public checkpoints used by the real-model test suites."""

from __future__ import annotations

from pathlib import Path

from scripts.prepare_benchmark_model import ASR_FILES, prepare, prepare_snapshot, read_manifest

EMOTION_FILES = frozenset({"config.json", "preprocessor_config.json", "model.safetensors"})
MODELS = (
    ("tiny", "whisper", "Systran/faster-whisper-tiny", ASR_FILES),
    (
        "dimensional",
        "emotion",
        "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim",
        EMOTION_FILES,
    ),
    (
        "categorical",
        "emotion",
        "ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition",
        EMOTION_FILES,
    ),
)


def prepare_tests(root: Path) -> int:
    """Use the benchmark pin for base ASR, then verify tiny ASR and both emotion models."""
    fetched = prepare(root)
    for name, directory, repo_id, expected in MODELS:
        manifest = Path(__file__).with_name(f"{name}-model.sha256")
        revision, hashes = read_manifest(manifest, repo_id, expected)
        fetched += prepare_snapshot(root / directory, repo_id, revision, hashes)
    return fetched


if __name__ == "__main__":
    prepare_tests(Path.home() / ".cache" / "slower-whisper")
