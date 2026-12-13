"""Exercise each declared runtime profile in a separate temporary installation."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING or __package__:
    from .check_recording_workflow import check_recording_workflow
    from .installed_profiles import PROFILES, REAL_CPU_TESTS, TEST_MODULES, TOOLING
    from .qualify_artifacts import PROJECT, ROOT, verify
else:
    from check_recording_workflow import check_recording_workflow
    from installed_profiles import PROFILES, REAL_CPU_TESTS, TEST_MODULES, TOOLING
    from qualify_artifacts import PROJECT, ROOT, verify

PROBE = ROOT / "scripts" / "installed_public_capability_probe.py"


def check_dogfood(executable: Path, work: Path, env: dict[str, str]) -> None:
    """Keep the installed file workflow independent of a project batch and online services."""
    root = work / "dogfood project"
    raw = root / "raw_audio"
    raw.mkdir(parents=True)
    unrelated = raw / "unrelated.mp3"
    unrelated.write_bytes(b"leave this unprocessed")
    source = work / "selected recording.wav"
    shutil.copy(work / "benchmarks/data/asr/audio/status_update_clean.wav", source)
    report = root / "observations.json"
    target = root / "whisper_json" / "selected_recording.json"
    args = [
        executable,
        "--root",
        root,
        "--file",
        source,
        "--no-diarization",
        "--device",
        "cpu",
        "--model",
        "tiny",
        "--save-results",
        report,
    ]
    subprocess.run(args, cwd=work, env=env, timeout=300, check=True)
    before = target.read_bytes()
    data = json.loads(before)
    stats = json.loads(report.read_bytes())["diarization_stats"]
    if (
        data["file"] != "selected_recording.wav"
        or not data["segments"]
        or stats["num_segments"] != len(data["segments"])
        or stats["diarization_status"] != "disabled"
        or list(target.parent.iterdir()) != [target]
        or unrelated.read_bytes() != b"leave this unprocessed"
    ):
        raise RuntimeError("Installed file check reported an unexpected recording or segment count")
    source.unlink()
    report.unlink()
    subprocess.run([*args, "--skip-transcribe"], cwd=work, env=env, timeout=60, check=True)
    replayed = json.loads(report.read_bytes())["diarization_stats"]
    if target.read_bytes() != before or replayed != stats:
        raise RuntimeError("Installed file check changed results during offline reuse")
    print("Installed dogfood processed one recording and replayed its report without the source")
    check_recording_workflow(executable.parent / "slower-whisper", root, env)


def check_cli_precision(executable: Path, work: Path, env: dict[str, str]) -> None:
    """Run a real file with a file-level precision different from the environment."""
    project = work / "configured project"
    audio = project / "input_audio"
    audio.mkdir(parents=True)
    shutil.copy(work / "benchmarks/data/asr/audio/status_update_clean.wav", audio / "sample.wav")
    config = project / "settings.json"
    config.write_text('{"device":"cpu","compute_type":"float32"}', encoding="utf-8")
    result = subprocess.run(
        [executable, "transcribe", "--root", project, "--config", config],
        check=True,
        cwd=work,
        env={**env, "SLOWER_WHISPER_DEVICE": "cuda", "NO_COLOR": "1"},
        text=True,
        capture_output=True,
        timeout=300,
    )
    output = project / "whisper_json/sample.json"
    transcript = json.loads(output.read_text(encoding="utf-8"))
    meta = transcript["meta"]
    if (
        "compute_type=float32" not in result.stderr
        or "[Device]" in result.stdout
        or not transcript["segments"]
        or meta["device"] != "cpu"
        or meta["model_name"] != "tiny"
        or meta["compute_type"] != "float32"
    ):
        raise RuntimeError("Installed CLI device, precision or recorded inference disagrees")
    print("Installed transcribe used configured tiny CPU float32 over CUDA/int8 environment")


def check_streaming_runs(interactive: dict, final_only: dict) -> None:
    """Verify both installed CLI modes on the same speech fixture."""
    if interactive["receipt"]["config_hash"] == final_only["receipt"]["config_hash"]:
        raise RuntimeError("Streaming modes share a benchmark identity")

    def values(report: dict, partials: bool) -> dict:
        if report["config"].get("partial_results") is not partials:
            raise RuntimeError("The streaming CLI ignored the selected revision mode")
        metrics = {item["name"]: item["value"] for item in report["metrics"]}
        if not metrics["latency_p50"] or metrics["latency_p99"] is not None:
            raise RuntimeError("Expected a real first revision and insufficient p99 coverage")
        if any(metrics[key] is None for key in ("final_wer", "final_cer")):
            raise RuntimeError("Missing final transcript score on labelled speech")
        if not 0 < metrics["peak_active_audio_bytes"] <= 480_000 * 2:
            raise RuntimeError("Unexpected active PCM buffer size")
        return metrics

    before, after = values(interactive, True), values(final_only, False)
    if not (
        0 < after["model_calls"] < before["model_calls"]
        and 0 < after["submitted_audio_ratio"] <= 1
        and after["submitted_audio_ratio"] < before["submitted_audio_ratio"]
    ):
        raise RuntimeError("Final-only streaming did not reduce repeated inference")


def exercise(
    *,
    artifact: Path,
    profile: str,
    python: str,
    constraints: Path,
    results: Path,
    real: bool,
    document: dict,
) -> None:
    kind = "wheel" if artifact.suffix == ".whl" else "sdist"
    label = f"{kind}-{profile}-{python}"
    print(f"Checking {label}", flush=True)
    with tempfile.TemporaryDirectory(prefix="installed-") as folder:
        work = Path(folder)
        isolated = work / "venv" / "bin" / "python"
        env = os.environ.copy()
        for key in (
            "PYTHONPATH",
            "VIRTUAL_ENV",
            "PYTHONHOME",
            "OPENAI_API_KEY",
            "ANTHROPIC_API_KEY",
        ):
            env.pop(key, None)
        env.update(
            PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
            OMP_NUM_THREADS="2",
            OPENBLAS_NUM_THREADS="1",
            MPLCONFIGDIR=str(work / "matplotlib"),
        )

        def run(*args):
            subprocess.run(args, check=True, cwd=work, env=env, timeout=900)

        def install(*packages):
            run(
                "uv",
                "pip",
                "install",
                "--quiet",
                "--python",
                isolated,
                "--constraint",
                constraints,
                *packages,
            )
            run("uv", "pip", "check", "--python", isolated)

        run("uv", "venv", "--quiet", "--python", python, isolated.parents[1])
        install(str(artifact) if profile == "base" else f"{artifact}[{profile}]")
        if profile == "api":
            # Creating the production app must work before adding TestClient's HTTP transport.
            run(
                isolated,
                "-I",
                "-c",
                "from transcription.service import create_app; assert create_app()",
            )
            # Direct ASGI requests use httpx. Starlette's TestClient uses httpx2.
            install("httpx", "httpx2")
        probe = shutil.copy(PROBE, work)
        run(
            isolated,
            "-I",
            probe,
            profile,
            "--version",
            document["version"],
            "--build-id",
            document["build_id"],
            "--commit",
            document["commit"],
        )

        options = []
        if profile == "base":
            # Run the checkout example using only the installed package and a private fixture.
            example = Path("examples/redaction/redact_transcript.py")
            (work / example).parent.mkdir(parents=True)
            shutil.copy(ROOT / example, work / example)
            # The catalog remains a user-staged input, separate from both distributions.
            fixtures = work / "benchmarks"
            for directory in (
                "datasets",
                "data/asr/audio",
                "data/diarization",
                "data/speaker_analytics_samples",
                "gold/semantic",
            ):
                shutil.copytree(ROOT / "benchmarks" / directory, fixtures / directory)
            shutil.copy(ROOT / "benchmarks/manifest_schema.json", fixtures)
            env["SLOWER_WHISPER_BENCHMARK_FIXTURES"] = str(fixtures)
            env["SLOWER_WHISPER_BENCHMARKS"] = str(work / "external-corpora")
            options = ["-W", "error"]
        elif profile == "api":
            install("pytest-asyncio")
            env["SLOWER_WHISPER_INSTALLED_CLI_PARITY"] = "1"
            env["PATH"] = str(isolated.parent) + os.pathsep + env["PATH"]
            if real:
                audio = Path("benchmarks/data/asr/audio/status_update_clean.wav")
                (work / audio).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(ROOT / audio, work / audio)
        elif profile == "integrations":
            install("pytest-asyncio", "httpx")

        if profile in {"base", "api", "integrations"}:
            # These isolated runs do not inherit the checkout's pytest.ini.
            options += [
                "-p",
                "pytest_asyncio.plugin",
                "-o",
                "asyncio_default_fixture_loop_scope=function",
            ]

        tests = TEST_MODULES[profile]
        if real:
            tests += REAL_CPU_TESTS[profile]
        if tests:
            # The unaided probe has passed. Timing tests need the scorer even
            # with controlled engines, before any optional tiny-model benchmarks.
            if profile == "base":
                install("pytest", "pytest-asyncio", "jiwer")
            else:
                install("pytest")
            checks = work / "tests"
            checks.mkdir()
            (work / "pytest.ini").write_text(
                "[pytest]\nmarkers =\n    smoke: CPU ASR\n    timeout: test deadline\n"
                "    integration: multiple product boundaries\n"
            )
            for test in tests:
                shutil.copy(ROOT / "tests" / test, checks)
            run(
                isolated,
                "-I",
                "-m",
                "pytest",
                "-q",
                "--tb=short",
                "--strict-markers",
                "-p",
                "no:cacheprovider",
                "--confcutdir=.",
                # The API tests share fixtures in adjacent test modules. Only
                # this isolated test directory is added to the import path.
                "--import-mode=prepend" if profile == "api" else "--import-mode=importlib",
                "--junitxml",
                results / f"{label}.xml",
                *options,
                checks,
            )
        if profile == "base" and real:
            # The fixture is staged like a user's external dataset. Neither artifact
            # ships the source checkout, its benchmarks package or model weights.
            env.update(
                SLOWER_WHISPER_MODEL="tiny",
                SLOWER_WHISPER_DEVICE="cpu",
                SLOWER_WHISPER_COMPUTE_TYPE="int8",
            )
            env["SLOWER_WHISPER_LANGUAGE"] = "en"
            check_cli_precision(isolated.parent / "slower-whisper", work, env)
            check_dogfood(isolated.parent / "slower-whisper-dogfood", work, env)
            expected = {
                "tool_version": document["version"],
                "git_commit": document["commit"][:12],
                "build_id": document["build_id"],
                "model": "tiny",
                "backend": "faster-whisper",
                "device": "cpu",
                "compute_type": "int8",
                "evidence": "synthetic_smoke",
            }
            selections = set()
            reports = {}
            for track, filename, flags in (
                ("asr", "benchmark", []),
                ("streaming", "streaming-benchmark", []),
                ("streaming", "streaming-final-benchmark", ["--final-only"]),
            ):
                output = results / f"{label}-{filename}.json"
                run(
                    isolated.parent / "slower-whisper",
                    "benchmark",
                    "run",
                    "--track",
                    track,
                    "--dataset",
                    "smoke",
                    "--limit",
                    "1",
                    "--output",
                    output,
                    *flags,
                )
                measured = json.loads(output.read_text(encoding="utf-8"))
                receipt = measured["receipt"]
                expected["measurement"] = "measured" if track == "asr" else "partial"
                if (
                    measured["samples_evaluated"] != 1
                    or measured["samples_failed"]
                    or receipt["track"] != track
                    or not receipt.get("dataset_digest")
                    or not receipt.get("manifest_digest")
                    or any(receipt.get(key) != value for key, value in expected.items())
                ):
                    raise RuntimeError(
                        f"Installed {track} benchmark did not identify the accepted build and smoke runtime"
                    )
                selections.add((receipt["dataset_digest"], receipt["manifest_digest"]))
                metrics = {metric["name"]: metric["value"] for metric in measured["metrics"]}
                if not all(metrics[key] > 0 for key in ("completion_p50", "rtf", "throughput")):
                    raise RuntimeError(f"Installed {track} benchmark missed timing evidence")
                reports[filename] = measured
            check_streaming_runs(
                reports["streaming-benchmark"], reports["streaming-final-benchmark"]
            )
            if len(selections) != 1:
                raise RuntimeError("Installed benchmark tracks used different smoke inputs")

        # Exercise optional combinations only after the original profile passes unaided.
        if profile in ("base", "api"):
            if profile == "base":
                install("pyarrow==22.0.0" if python == "3.14" else "pyarrow==21.0.0")
                extra, module = "parquet", "test_store_parquet.py"
            else:
                install(f"{artifact}[api,enrich-prosody]")
                extra, module = "prosody", "test_service_enrichment.py"
            check = shutil.copy(ROOT / "tests" / module, work / "tests")
            run(
                isolated,
                "-I",
                "-m",
                "pytest",
                "-q",
                "--tb=short",
                "--strict-markers",
                "-p",
                "no:cacheprovider",
                "--junitxml",
                results / f"{label}-{extra}.xml",
                *([] if real else ["-m", "not smoke"]),
                check,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist", type=Path, default=Path("dist"))
    parser.add_argument("--sha256", required=True, help="Input receipt hash from the build job")
    parser.add_argument("--commit", required=True)
    parser.add_argument("--python", choices=["3.12", "3.13", "3.14"], required=True)
    parser.add_argument("--group", choices=[*PROFILES, "published"])
    parser.add_argument("--results", type=Path, default=Path("qualification"))
    parser.add_argument(
        "--real", action="store_true", help="Run tiny CPU inference in the base and API profiles"
    )
    args = parser.parse_args()

    all_profiles = [profile for group in PROFILES.values() for profile in group]
    expected = set(PROJECT["optional-dependencies"]) - TOOLING | {"base"}
    if sorted(all_profiles) != sorted(expected):
        raise ValueError("Classify and exercise every declared runtime extra exactly once")
    document = verify(args.dist, args.sha256, args.commit)
    profiles: tuple[str, ...] | list[str]
    if args.group == "published":
        profiles = ("base", "api")
    else:
        profiles = PROFILES[args.group] if args.group else all_profiles
    results = args.results.resolve()
    results.mkdir(parents=True, exist_ok=True)
    constraints = results / "constraints.txt"
    subprocess.run(
        [
            "uv",
            "export",
            "--locked",
            "--all-extras",
            "--no-emit-project",
            "--no-hashes",
            "--output-file",
            constraints,
        ],
        cwd=ROOT,
        check=True,
        stdout=subprocess.DEVNULL,
    )
    real_profiles = [profile for profile in profiles if args.real and profile in REAL_CPU_TESTS]
    for profile in profiles:
        for filename in sorted(document["artifacts"]):
            exercise(
                artifact=(args.dist / filename).resolve(),
                profile=profile,
                python=args.python,
                constraints=constraints,
                results=results,
                real=profile in real_profiles,
                document=document,
            )
    summary = dict(
        document,
        python=args.python,
        profiles=profiles,
        real_cpu=bool(real_profiles),
        real_cpu_profiles=real_profiles,
    )
    (results / f"{args.group or 'all'}-{args.python}.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
