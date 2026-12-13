"""Check what a fresh interpreter loads, including in the installed base profile."""

import subprocess
import sys

import pytest


def _check(program: str) -> None:
    result = subprocess.run(
        [sys.executable, "-c", program], capture_output=True, text=True, timeout=90
    )
    assert result.returncode == 0, result.stderr


def test_cli_help_avoids_models_and_preserves_public_enrichment_imports():
    _check("""
import sys
import transcription
from transcription.cli import main

for args in ([], ["export"], ["validate"], ["transcribe"], ["enrich"], ["speakers", "register"]):
    try:
        main([*args, "--help"])
    except SystemExit as exit:
        assert exit.code == 0
    else:
        raise AssertionError(args)
assert "StreamingEnrichmentConfig" in dir(transcription)
for module in (
    "numpy", "transcription.speaker_identity", "transcription.speaker_registry",
    "transcription.streaming_asr", "transcription.emotion", "transcription.prosody",
    "torch", "transformers", "parselmouth",
):
    assert module not in sys.modules, module
from transcription import StreamingEnrichmentConfig, StreamingEnrichmentSession
from transcription import streaming_enrich
assert streaming_enrich.StreamingEnrichmentConfig is StreamingEnrichmentConfig
assert streaming_enrich.StreamingEnrichmentSession is StreamingEnrichmentSession
""")


@pytest.mark.parametrize(
    ("module", "names", "other"),
    [
        (
            "speaker_identity",
            (
                "EmbeddingSpace",
                "MappedTranscript",
                "Speaker",
                "SpeakerEmbedder",
                "SpeakerMatch",
                "SpeakerRegistry",
                "apply_identity_mapping",
                "clear_identity_mapping",
                "get_available_backend",
                "map_diarization_to_identity",
            ),
            "streaming_asr",
        ),
        ("streaming_asr", ("StreamingASRAdapter", "StreamingASRConfig"), "speaker_identity"),
    ],
)
def test_public_imports_load_only_the_requested_feature(module, names, other):
    _check(f"""
import sys
import transcription as package

assert set(package.__all__) <= set(dir(package))
assert set({names!r}) <= set(package.__all__)
assert "{module}" in dir(package)
assert not hasattr(package, "unknown_feature")
assert "numpy" not in sys.modules
from transcription import {", ".join(names)}
for name in {names!r}:
    assert globals()[name] is getattr(package.{module}, name)
    assert vars(package)[name] is globals()[name]
assert "transcription.{other}" not in sys.modules
""")


def test_module_attributes_are_available_before_symbol_imports():
    _check("""
import sys
import transcription as package

for name in (
    "asr_output", "speaker_identity", "speaker_registry",
    "streaming_asr", "streaming_model", "streaming_pcm",
):
    assert name in dir(package)
    assert getattr(package, name) is sys.modules["transcription." + name]
""")


def test_submodule_first_import_preserves_direct_package_access(monkeypatch):
    import importlib

    import transcription as package

    # A cached submodule can exist before the public attribute is populated.
    module = importlib.import_module("transcription.streaming_pcm")
    monkeypatch.delitem(vars(package), "streaming_pcm")
    assert "streaming_pcm" in dir(package)
    assert package.streaming_pcm is module
    assert "streaming_pcm" not in package.__all__
