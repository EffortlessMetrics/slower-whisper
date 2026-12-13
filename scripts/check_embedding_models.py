"""Run the optional retrieval tests on CPU with a verified, offline default encoder."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from scripts.prepare_benchmark_model import prepare_snapshot, read_manifest

REPO_ID = "sentence-transformers/all-MiniLM-L6-v2"
MANIFEST = Path(__file__).with_name("minilm.sha256")
FILES = frozenset(
    {
        "1_Pooling/config.json",
        "config.json",
        "config_sentence_transformers.json",
        "model.safetensors",
        "modules.json",
        "sentence_bert_config.json",
        "special_tokens_map.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.txt",
    }
)


def check(cache: Path) -> None:
    revision, hashes = read_manifest(MANIFEST, REPO_ID, FILES)
    prepare_snapshot(cache, REPO_ID, revision, hashes)
    # Start a fresh interpreter so both libraries read their offline settings at import.
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-v",
            "-W",
            "error",
            "--tb=short",
            "tests/test_integrations.py::TestRAGExporterWithEmbeddings",
        ],
        env={
            **os.environ,
            "SLOWER_WHISPER_TEST_EMBEDDINGS": "1",
            "SLOWER_WHISPER_TEST_REAL": "1",
            "HF_HUB_OFFLINE": "1",
            "HF_HUB_CACHE": str(cache),
            "SENTENCE_TRANSFORMERS_HOME": str(cache),
            "CUDA_VISIBLE_DEVICES": "",
        },
        check=True,
    )


if __name__ == "__main__":
    root = Path(os.environ.get("SLOWER_WHISPER_CACHE_ROOT", Path.home() / ".cache/slower-whisper"))
    check(root / "embeddings")
