"""
Test audio generator for benchmarking.

This module generates synthetic audio files with speech-like characteristics
for benchmarking the audio enrichment pipeline without requiring real audio files.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterator
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import soundfile as sf

logger = logging.getLogger(__name__)


def generate_sine_wave(
    frequency: float, duration: float, sample_rate: int, amplitude: float = 0.5
) -> np.ndarray:
    """
    Generate a sine wave.

    Args:
        frequency: Frequency in Hz
        duration: Duration in seconds
        sample_rate: Sample rate in Hz
        amplitude: Amplitude (0.0 to 1.0)

    Returns:
        Audio samples as numpy array
    """
    t = np.linspace(0, duration, frame_count(duration, sample_rate), endpoint=False)
    return amplitude * np.sin(2 * np.pi * frequency * t)


def generate_speech_like_signal(
    duration: float,
    sample_rate: int = 16000,
    base_pitch: float = 150.0,
    pitch_variation: float = 50.0,
    syllables_per_second: float = 5.0,
    add_pauses: bool = True,
    *,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """
    Generate synthetic audio with speech-like characteristics.

    This creates audio that mimics human speech patterns with:
    - Varying pitch (fundamental frequency)
    - Syllabic rhythm
    - Energy variations
    - Optional pauses

    Args:
        duration: Duration in seconds
        sample_rate: Sample rate in Hz
        base_pitch: Base pitch in Hz (typical: 100-250 Hz)
        pitch_variation: Pitch variation range in Hz
        syllables_per_second: Speech rate (typical: 4-7 syllables/sec)
        add_pauses: Whether to add pauses between phrases

    Returns:
        Audio samples as numpy array (mono, float32)
    """
    num_samples = frame_count(duration, sample_rate)
    if rng is None:
        rng = np.random.default_rng(0)

    # Time array
    t = np.linspace(0, duration, num_samples, endpoint=False)

    # Generate pitch contour (varying F0)
    # Use low-frequency modulation to simulate natural pitch variation
    pitch_contour = base_pitch + pitch_variation * np.sin(2 * np.pi * 0.3 * t)

    # Generate syllabic envelope
    # Create amplitude modulation at syllable rate
    syllable_envelope = 0.5 + 0.5 * np.sin(2 * np.pi * syllables_per_second * t)

    # Generate formant-like structure
    # Human speech has multiple formants (resonant frequencies)
    # We'll simulate simplified formants
    formant1 = generate_sine_wave(800, duration, sample_rate, amplitude=0.3)  # F1
    formant2 = generate_sine_wave(1200, duration, sample_rate, amplitude=0.2)  # F2
    formant3 = generate_sine_wave(2500, duration, sample_rate, amplitude=0.1)  # F3

    # Generate fundamental frequency (pitch)
    # Use pitch contour to modulate
    phase = np.cumsum(pitch_contour / sample_rate)
    fundamental = 0.4 * np.sin(2 * np.pi * phase)

    # Add harmonics for richer sound
    harmonic2 = 0.2 * np.sin(4 * np.pi * phase)
    harmonic3 = 0.1 * np.sin(6 * np.pi * phase)

    # Combine components
    audio = fundamental + harmonic2 + harmonic3 + formant1 + formant2 + formant3

    # Apply syllabic envelope
    audio *= syllable_envelope

    # Add pauses if requested
    if add_pauses:
        # Add a pause every 3-5 seconds
        pause_interval = rng.uniform(3.0, 5.0)
        pause_duration = 0.3  # 300ms pauses

        current_time = pause_interval
        while current_time < duration:
            pause_start = int(current_time * sample_rate)
            pause_end = int((current_time + pause_duration) * sample_rate)
            pause_end = min(pause_end, num_samples)

            # Fade out before pause
            fade_samples = int(0.05 * sample_rate)  # 50ms fade
            if pause_start > fade_samples:
                fade_start = pause_start - fade_samples
                fade = np.linspace(1, 0, fade_samples)
                audio[fade_start:pause_start] *= fade

            # Silence during pause
            audio[pause_start:pause_end] = 0

            # Fade in after pause
            if pause_end + fade_samples < num_samples:
                fade = np.linspace(0, 1, fade_samples)
                audio[pause_end : pause_end + fade_samples] *= fade

            current_time += pause_interval + pause_duration

    # Add some noise for realism (very low level)
    noise = rng.normal(0, 0.01, num_samples)
    audio += noise

    # Normalize to prevent clipping
    max_val = np.abs(audio).max()
    if max_val > 0:
        audio = audio / max_val * 0.8  # Leave some headroom

    return np.asarray(audio, dtype=np.float32)


def frame_count(duration: float, sample_rate: int = 16000) -> int:
    """Round once at the PCM boundary. Never schedule an empty segment."""
    if not math.isfinite(duration) or sample_rate <= 0 or duration * sample_rate < 1:
        raise ValueError("Duration must span at least one audio frame")
    return round(duration * sample_rate)


def _variations(
    frames: int, sample_rate: int, count: int, rng: np.random.Generator
) -> Iterator[np.ndarray]:
    """Apply fades inside each block without subtracting time from the recording."""
    if count < 1 or count > frames:
        raise ValueError("Invalid variation count")
    for index in range(count):
        size = frames * (index + 1) // count - frames * index // count
        block = generate_speech_like_signal(
            size / sample_rate,
            sample_rate,
            base_pitch=rng.uniform(100, 200),
            pitch_variation=rng.uniform(20, 60),
            syllables_per_second=rng.uniform(3.5, 6.5),
            rng=rng,
        )
        fade = min(round(0.05 * sample_rate), size // 2)
        if fade:
            ramp = np.linspace(0, 1, fade)
            if index:
                block[:fade] *= ramp
            if index + 1 < count:
                block[-fade:] *= ramp[::-1]
        yield block


def generate_varying_audio(
    duration: float, sample_rate: int = 16000, num_variations: int = 5, *, seed: int = 0
) -> np.ndarray:
    frames = frame_count(duration, sample_rate)
    return np.concatenate(
        list(_variations(frames, sample_rate, num_variations, np.random.default_rng(seed)))
    )


def generate_test_audio_file(
    output_path: Path,
    duration_seconds: float,
    sample_rate: int = 16000,
    add_speech_characteristics: bool = True,
    *,
    seed: int = 0,
) -> Path:
    """Stream seeded PCM to an adjacent temporary file, including the final frames."""
    frames = frame_count(duration_seconds, sample_rate)
    rng = np.random.default_rng(seed)
    output_path = Path(output_path)
    output_path.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(dir=output_path.parent, suffix=".wav", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with sf.SoundFile(temporary, "w", sample_rate, 1, subtype="PCM_16") as writer:
            if not add_speech_characteristics:
                for start in range(0, frames, sample_rate):
                    size = min(sample_rate, frames - start)
                    writer.write(generate_sine_wave(440, size / sample_rate, sample_rate))
            elif duration_seconds <= 30:
                writer.write(
                    generate_speech_like_signal(frames / sample_rate, sample_rate, rng=rng)
                )
            else:
                count = max(5, math.ceil(duration_seconds / 15))
                for block in _variations(frames, sample_rate, count, rng):
                    writer.write(block)
            if writer.tell() != frames:
                raise ValueError("Generated audio length differs from requested duration")
        temporary.replace(output_path)
    finally:
        temporary.unlink(missing_ok=True)
    return output_path


def generate_benchmark_test_suite(output_dir: Path):
    """
    Generate a standard suite of test audio files for benchmarking.

    Creates test files for common durations:
    - 10 seconds
    - 1 minute (60s)
    - 5 minutes (300s)
    - 30 minutes (1800s)

    Args:
        output_dir: Directory where to save test files

    Returns:
        Dictionary mapping duration to file path
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)

    durations = [10, 60, 300, 1800]
    files = {}

    logger.info(f"Generating benchmark test suite in: {output_dir}")

    for duration in durations:
        file_path = output_dir / f"test_audio_{duration}s.wav"

        if file_path.exists():
            logger.info(f"Skipping existing file: {file_path}")
        else:
            generate_test_audio_file(
                output_path=file_path,
                duration_seconds=duration,
                sample_rate=16000,
                add_speech_characteristics=True,
            )

        files[duration] = file_path

    logger.info(f"Test suite generation complete: {len(files)} files")
    return files


# CLI for standalone usage
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate test audio files for benchmarking")
    parser.add_argument("--duration", type=float, required=True, help="Duration in seconds")
    parser.add_argument("--output", type=Path, required=True, help="Output file path")
    parser.add_argument(
        "--sample-rate", type=int, default=16000, help="Sample rate in Hz (default: 16000)"
    )
    parser.add_argument(
        "--simple",
        action="store_true",
        help="Generate simple sine wave instead of speech-like audio",
    )

    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)

    generate_test_audio_file(
        output_path=args.output,
        duration_seconds=args.duration,
        sample_rate=args.sample_rate,
        add_speech_characteristics=not args.simple,
    )
