"""Lightweight commands must work without importing optional ML runtimes."""

import subprocess
import sys


def test_cli_help_avoids_models_and_preserves_public_enrichment_imports():
    # Use a fresh interpreter so imports from pytest plugins cannot mask a regression.
    program = """
import sys
import transcription
from transcription.cli import main

for command in ("export", "validate", "transcribe", "enrich"):
    try:
        main([command, "--help"])
    except SystemExit as exit:
        assert exit.code == 0
assert "StreamingEnrichmentConfig" in dir(transcription)
for module in ("transcription.emotion", "transcription.prosody", "torch", "transformers", "parselmouth"):
    assert module not in sys.modules, module
from transcription import StreamingEnrichmentConfig, StreamingEnrichmentSession
from transcription import streaming_enrich
assert streaming_enrich.StreamingEnrichmentConfig is StreamingEnrichmentConfig
assert streaming_enrich.StreamingEnrichmentSession is StreamingEnrichmentSession
"""
    result = subprocess.run(
        [sys.executable, "-c", program], capture_output=True, text=True, timeout=90
    )
    assert result.returncode == 0, result.stderr
