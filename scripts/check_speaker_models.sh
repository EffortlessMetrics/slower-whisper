#!/usr/bin/env bash
# Optional CPU contract using the public synthetic speech fixture, without user enrollment.
set -euo pipefail
export SLOWER_WHISPER_TEST_SPEAKERS=1 SLOWER_WHISPER_TEST_REAL=1
uv run --locked --extra dev \
  --with 'speechbrain==1.0.3' --with 'hyperpyyaml==1.2.2' --with 'ruamel.yaml==0.18.17' \
  --with 'resemblyzer==0.1.4' --with 'setuptools<81' --with 'typing==3.7.4.3' \
  python -m pytest -v -s --tb=short tests/test_speaker_identity.py::TestSpeakerIdentityIntegration \
  tests/test_voice_models.py "$@"
