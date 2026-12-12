"""Generate four synthetic voices with FFmpeg's Flite filter for a mechanics check."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

# Both enrollment prompts contribute equally. Text differs across the splits.
_PROMPTS = (
    (
        "enrollment",
        "clean",
        "The morning started slowly but the team reached the station well before the first train left for the coast",
    ),
    (
        "enrollment",
        "clean",
        "We will bring extra notebooks for everyone who plans to attend the workshop on Thursday afternoon",
    ),
    (
        "development",
        "clean",
        "When the clouds lifted over the hills the children could see the road all the way down to the village",
    ),
    (
        "development",
        "clean",
        "Two small boats left the harbor and sailed along the shore towards the old lighthouse",
    ),
    (
        "test",
        "clean",
        "The shop at the corner sells fresh bread and closes just before the evening traffic reaches the square",
    ),
    (
        "test",
        "codec",
        "A cooler day is expected tomorrow so the gardeners will finish planting the last row of flowers",
    ),
    (
        "test",
        "noise",
        "At the end of the school day the last bus drove away and left the street quiet again",
    ),
)


def generate(directory: Path) -> Path:
    """Build separate enrollment, development and test clips in a new directory."""
    directory.mkdir(mode=0o700, parents=True, exist_ok=False)
    rows = []
    for index, (split, condition, text) in enumerate(_PROMPTS):
        voices = ["awb", "slt"]
        if split != "enrollment":
            # kal and kal16 are the same voice. Use just one as the held-out unknown.
            voices.append("rms" if split == "development" else "kal")
        for voice in voices:
            path = directory / f"{index}-{voice}.wav"
            args = [
                "ffmpeg",
                "-v",
                "error",
                "-nostdin",
                "-n",
                "-f",
                "lavfi",
                "-i",
                f"flite=voice={voice}:text={text}",
            ]
            if condition == "noise":
                args += [
                    "-f",
                    "lavfi",
                    "-i",
                    "anoisesrc=a=0.02:seed=721:r=16000",
                    "-filter_complex",
                    "amix=inputs=2:duration=first:normalize=0",
                ]
            codec = "pcm_mulaw" if condition == "codec" else "pcm_s16le"
            subprocess.run(
                [*args, "-ac", "1", "-ar", "16000", "-c:a", codec, str(path)], check=True
            )
            rows.append(
                {
                    "path": path.name,
                    "speaker": voice,
                    "session": f"recording-{index}",
                    "split": split,
                    "condition": condition,
                    **(
                        {"reviewed_single_speaker": True}
                        if split == "enrollment"
                        else {"known": voice in {"awb", "slt"}}
                    ),
                }
            )
    manifest = directory / "manifest.json"
    manifest.write_text(
        json.dumps({"version": 1, "source": "synthetic", "clips": rows}, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory", type=Path, help="New directory for synthetic WAV files and manifest."
    )
    print(generate(parser.parse_args().directory))
