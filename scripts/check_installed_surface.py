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
    from .qualify_artifacts import PROJECT, ROOT, verify
else:
    from check_recording_workflow import check_recording_workflow
    from qualify_artifacts import PROJECT, ROOT, verify

PROFILES = {
    "compat": ("base",),
    "service": (
        "api",
        "semantic-openai",
        "semantic-anthropic",
        "integrations",
        "enrich-basic",
        "enrich-prosody",
    ),
    "models": ("semantic-local", "emotion", "diarization", "full", "enrich"),
}
TOOLING = {"dev", "docs", "security", "profiling"}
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
            install("httpx")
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

        tests = []
        options = []
        if profile == "base":
            tests = [
                "test_semantic_async_bridge.py",
                "test_semantic_context.py",
                "test_semantic_responses.py",
                "test_semantic.py",
                "test_keyword_matching.py",
                "test_topic_segmentation.py",
                "test_topic_statistics.py",
                "test_compat_contract.py",
                "test_api.py",
                "test_redacted_files.py",
                "test_asr_engine.py",
                "test_asr_vad_negotiation.py",
                "test_streaming_pcm.py",
                "test_audio_health.py",
                "test_audio_work.py",
                "test_prosody_extended.py",
                "test_exporters.py",
                "test_readable_exports.py",
                "test_rag_command.py",
                "test_schema_migration.py",
                "test_schema_validator.py",
                "test_diarization_stub.py",
                "test_validation_roundtrip.py",
                "test_outcomes.py",
                "test_outcome_requests.py",
                "test_outcome_groups.py",
                "test_store_blank_text.py",
                "test_store_ingestion.py",
                "test_store_queries.py",
                "test_store_exports.py",
                "test_store_snapshots.py",
                "test_speaker_registry.py",
                "test_speaker_lifecycle_cli.py",
                "test_cli_confirmations.py",
                "test_cli_commands.py",
                "test_cli_cache.py",
                "test_cli_device.py",
                "test_config_sources.py",
                "test_config_files.py",
                "test_device_precedence.py",
                "test_samples.py",
                "test_sample_commands.py",
                "test_dogfood_workflow.py",
                "test_voice_scores.py",
                "test_voice_evaluation.py",
                "test_benchmark_receipts.py",
                "test_benchmark_inventory.py",
                "test_benchmark_timing.py",
            ]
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
            if real:
                tests.extend(("test_smoke_compat.py", "test_smoke_pcm.py"))
        elif profile == "api":
            install("pytest-asyncio")
            env["SLOWER_WHISPER_INSTALLED_CLI_PARITY"] = "1"
            env["PATH"] = str(isolated.parent) + os.pathsep + env["PATH"]
            tests = [
                # Runtime readiness, REST and the public result surfaces.
                "test_service_lifecycle.py",
                "test_service_runtime.py",
                "test_streaming_runtime_asr.py",
                "test_service_health.py",
                "test_service_metrics.py",
                "test_service_runtime_transcribe.py",
                "test_service_serialization.py",
                "test_service_transcript_validation.py",
                "test_service_source_identity.py",
                "test_sse_batch_contract.py",
                "test_cli_surface_parity.py",
                "test_pipeline_surface_parity.py",
                "test_normalization_recovery.py",
                "test_cli_dry_run.py",
                "test_transcript_only.py",
                "test_provenance_surfaces.py",
                "test_surface_parity.py",
                # VAD, one-writer transport, replay, reconnect and the client.
                "test_incremental_asr.py",
                "test_streaming_packetization.py",
                "test_streaming_energy.py",
                "test_streaming_asr.py",
                "test_direct_streaming_session.py",
                "test_streaming_ws.py",
                "test_public_streaming_real_asr.py",
                "test_streaming_reconnect.py",
                "test_streaming_delivery_edges.py",
                "test_streaming_heartbeat.py",
                "test_streaming_rest.py",
                "test_streaming_client.py",
                "test_streaming_transport.py",
                "test_websocket_streaming.py",
                "test_websocket_real_asr_source_policy.py",
            ]
            if real:
                tests.append("test_smoke_live_stream.py")
                audio = Path("benchmarks/data/asr/audio/status_update_clean.wav")
                (work / audio).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(ROOT / audio, work / audio)
            options = ["-p", "pytest_asyncio.plugin"]
        elif profile == "integrations":
            install("pytest-asyncio", "httpx")
            tests = ["test_webhook_delivery.py", "test_webhook_replay.py"]
            options = ["-p", "pytest_asyncio.plugin"]
        elif profile in ("emotion", "full", "enrich"):
            tests = ["test_emotion_checkpoints.py"]
        if profile in ("diarization", "full", "enrich"):
            tests.append("test_diarization_io.py")
        if profile in ("enrich-basic", "enrich-prosody", "full", "enrich"):
            tests.extend(
                (
                    "test_prosody_frames.py",
                    "test_session_observation.py",
                    "test_enrichment_writes.py",
                    "test_audio_readers.py",
                )
            )
        if profile in ("enrich-prosody", "full", "enrich"):
            tests.extend(("test_enrichment_parallel.py", "test_enrichment_cache.py"))
            tests.append("test_textgrid_roundtrip.py")
        if tests:
            # Install tooling only after first use. Limit discovery and imports to this clean directory.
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
            install("jiwer")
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
    parser.add_argument("--real", action="store_true", help="Run real tiny CPU compatibility smoke")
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
    for profile in profiles:
        for filename in sorted(document["artifacts"]):
            exercise(
                artifact=(args.dist / filename).resolve(),
                profile=profile,
                python=args.python,
                constraints=constraints,
                results=results,
                real=args.real,
                document=document,
            )
    summary = dict(
        document, python=args.python, profiles=profiles, real_cpu=args.real and "base" in profiles
    )
    (results / f"{args.group or 'all'}-{args.python}.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
