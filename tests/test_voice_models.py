"""CPU contracts on generated voices. These do not estimate human recognition quality."""

import os
from pathlib import Path

import pytest


@pytest.mark.heavy
@pytest.mark.skipif(
    os.environ.get("SLOWER_WHISPER_TEST_SPEAKERS") != "1",
    reason="Run bash scripts/check_speaker_models.sh for the optional backends",
)
@pytest.mark.parametrize("backend", ["speechbrain", "resemblyzer"])
def test_real_model_evaluation(tmp_path: Path, backend: str):
    from benchmarks.generate_voice_smoke import generate
    from transcription.benchmark.voice import SpeakerIdentityBenchmarkRunner
    from transcription.benchmark.voice_report import verify_evaluation

    manifest = generate(tmp_path / "synthetic")
    runner = SpeakerIdentityBenchmarkRunner(
        manifest, backend=backend, device="cpu", max_unknown_far=0.05
    )
    result = runner.run()
    report = runner.report()
    verify_evaluation(report)
    assert result.receipt.evidence == "synthetic_smoke"
    assert result.receipt.device == "cpu" and result.receipt.backend == backend
    assert result.receipt.model_revision.startswith("sha256:")
    assert result.config["split_counts"] == {"enrollment": 4, "development": 6, "test": 9}
    summary = report["summary"]
    assert set(summary["test_by_condition"]) == {"clean", "codec", "noise"}
    assert summary["test"]["known_probes"] == 6
    assert summary["test"]["unknown_probes"] == 3
    # A model can fail the target or have no feasible operating point.
    print("Synthetic voice smoke", backend, summary["threshold"], summary["test_by_condition"])
