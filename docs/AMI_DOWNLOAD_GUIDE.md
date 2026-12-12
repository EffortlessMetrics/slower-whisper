# Obtaining AMI recordings and references

Start with the [AMI project](https://groups.inf.ed.ac.uk/ami/corpus/) and the [official download and licensing page](https://groups.inf.ed.ac.uk/ami/download/). Check the terms attached to your release and obtain permission for the material you need. Retain its version, attribution, and any conditions on sharing. Cite Carletta et al., *The AMI Meeting Corpus. A Pre-announcement* (2005).

## Select recordings

The [catalog entry](../benchmarks/datasets/diarization/ami-headset/manifest.json) describes the 16 meetings used by this repository's default test selection. It does not package the recordings. Prepare the directory and split files from the repository root.

```bash
uv sync --locked --extra dev
uv run --locked python scripts/setup_benchmark_datasets.py setup ami
uv run --locked python - <<'PY'
from transcription.benchmarks import get_benchmarks_root

root = get_benchmarks_root() / "diarization" / "ami-headset"
for meeting in (root / "splits/test.txt").read_text(encoding="utf-8").splitlines():
    if meeting.strip():
        print(root / "audio" / f"{meeting.strip()}.Mix-Headset.wav")
PY
```

Setup keeps existing lists. For a subset, create a separate benchmark root or split list. Record its ordered IDs with your results. Obtain one mixed headset WAV per requested ID. Individual channel recordings need a consistent mixing and alignment procedure before use.

## Prepare independent references

The corpus can distribute annotations as separate XML files per participant and annotation layer. Confirm the structure in the release you received. Do not assume a single XML file per meeting.

1. For diarization, match participant labels to timed speech segments on the audio timeline. Convert the start and end of each turn to a start and duration for [RTTM](AMI_SETUP.md#headset-audio-and-reference-turns). Preserve overlap and silence.
2. For transcript scoring, interleave the participant word streams by meeting time. Document any decisions about non-speech events or disfluencies.
3. For semantic evaluation, retain the human summary and reference transcript in [local JSON](AMI_ANNOTATION_SCHEMA.md). Keep the underlying annotations for audit.
4. Check a few boundaries against the audio. Record source file checksums and your conversion procedure with the selection. Compare against published checksums when the source provides them.

## Verify locally

Run the command for the references you prepared.

```bash
./scripts/verify_ami_setup.sh --track diarization
./scripts/verify_ami_setup.sh --track semantic
```

These checks confirm that the requested audio and reference pairs can be selected. The catalog has no authoritative archive digest for manually staged meetings. Neither a successful selection check nor a locally computed digest establishes which release you obtained.

For local model requirements and the difference between simulated and measured scores, see [AMI setup](AMI_SETUP.md#scoring).
