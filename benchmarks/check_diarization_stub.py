from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

from transcription.benchmark.diagnostics import read_diarization_report
from transcription.benchmark.inputs import file_digest

DATASET_PATH = Path(__file__).resolve().parent / "data/diarization"
MANIFEST_PATH = DATASET_PATH / "manifest.jsonl"


def main() -> int:
    if not DATASET_PATH.exists() or not MANIFEST_PATH.exists():
        print("[check_diarization_stub] missing diarization smoke fixtures")
        print(f"  expected dataset: {DATASET_PATH}")
        print(f"  expected manifest: {MANIFEST_PATH}")
        return 1

    with tempfile.TemporaryDirectory(prefix="diar_stub_eval_") as tmp:
        output_json = Path(tmp) / "diarization_stub_eval.json"
        output_md = Path(tmp) / "diarization_stub_eval.md"
        cmd = [
            sys.executable,
            str(Path(__file__).with_name("eval_diarization.py")),
            "--dataset",
            str(DATASET_PATH),
            "--manifest",
            str(MANIFEST_PATH),
            "--device",
            "cpu",
            "--pyannote-mode",
            "stub",
            "--output-json",
            str(output_json),
            "--output-md",
            str(output_md),
            "--overwrite",
        ]
        proc = subprocess.run(cmd, text=True, capture_output=True, timeout=300)
        if proc.returncode != 0:
            print(f"[check_diarization_stub] eval_diarization failed (exit={proc.returncode})")
            if proc.stdout:
                print(proc.stdout.strip())
            if proc.stderr:
                print(proc.stderr.strip())
            return 1

        if not output_json.exists():
            print("[check_diarization_stub] eval_diarization did not produce output JSON")
            return 1

        try:
            result = read_diarization_report(output_json, backend="stub")
        except (KeyError, OSError, ValueError, TypeError, AttributeError) as exc:
            print(f"[check_diarization_stub] Invalid smoke report ({type(exc).__name__})")
            return 1
    receipt = result.receipt
    assert receipt is not None
    if receipt.manifest_digest != file_digest(MANIFEST_PATH):
        print("[check_diarization_stub] The manifest does not match the selected fixtures")
        return 1
    scores = {m.name: m.value for m in result.metrics}
    avg_der = scores["der"]
    speaker_acc = scores["speaker_count_accuracy"]
    if avg_der is None or not 0 <= avg_der <= 1.5:
        print(f"[check_diarization_stub] avg_der out of range: {avg_der}")
        return 1
    if speaker_acc != 1.0:
        print(f"[check_diarization_stub] speaker_count_accuracy invalid: {speaker_acc}")
        return 1
    print(
        "[check_diarization_stub] OK "
        f"(avg_der={avg_der:.4f}, speaker_count_accuracy={speaker_acc:.3f}, "
        f"manifest={receipt.manifest_digest}, pyannote_mode={receipt.backend}, run={receipt.run_id})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
