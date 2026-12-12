"""Build deployment images from verified distributions and test them offline.

Release jobs supply the independently recorded manifest digest and commit. Local
verification builds a disposable pair from Git HEAD, never the editable install.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

if __package__:
    from .qualify_artifacts import ROOT, digest, record, verify
else:
    from qualify_artifacts import ROOT, digest, record, verify

# target, dependency profile, device
IMAGES = {
    "cpu-base": ("cli", "base", "cpu"),
    "cpu": ("cli", "full", "cpu"),
    "api": ("api", "api-min", "cpu"),
    "api-full": ("api", "api-full", "cpu"),
    "gpu-base": ("gpu", "base", "cuda"),
    "gpu": ("gpu", "full", "cuda"),
}
MODEL_LOCK = ROOT / "config/tiny-model.sha256"
TINY_REPO = "Systran/faster-whisper-tiny"
FIXTURE = ROOT / "benchmarks/data/asr/audio/status_update_clean.wav"


def output(*cmd: str, stdin: str | None = None, timeout: int = 240) -> str:
    result = subprocess.run(
        cmd, cwd=ROOT, check=True, text=True, input=stdin, stdout=subprocess.PIPE, timeout=timeout
    )
    return result.stdout.strip()


def local_pair(work: Path) -> tuple[Path, str, str]:
    """Keep generated package identity, lock checks and build products out of the checkout."""
    commit = output("git", "rev-parse", "HEAD")
    print(f"Building the committed product at {commit}", flush=True)
    archive = work / "source.tar"
    output("git", "archive", "--format=tar", "-o", str(archive), commit)
    src = work / "source"
    with tarfile.open(archive) as tar:
        tar.extractall(src, filter="data")
    build_id = "local-" + commit[:12]
    subprocess.run(
        [
            sys.executable,
            "scripts/write_build_info.py",
            "--source-commit",
            commit,
            "--build-id",
            build_id,
        ],
        check=True,
        cwd=src,
    )
    subprocess.run(["uv", "build", "--python", "3.12"], cwd=src, check=True, timeout=300)
    dist = src / "dist"
    return dist, commit, record(dist, commit, build_id)


def stage_inputs(context: Path, dist: Path, manifest: dict) -> dict[str, str]:
    """Only the wheel, constraint set and installer cross the Docker build boundary."""
    (wheel,) = dist.glob("*.whl")
    (context / "config").mkdir(parents=True)
    (context / "dist").mkdir()
    shutil.copyfile(ROOT / "config/install-wheel.sh", context / "config/install-wheel.sh")
    shutil.copyfile(wheel, context / "dist" / wheel.name)
    constraints = context / "dist/constraints.txt"
    output(
        "uv",
        "export",
        "--locked",
        "--no-dev",
        "--all-extras",
        "--no-emit-project",
        "--no-hashes",
        "--no-annotate",
        "--no-header",
        "--output-file",
        str(constraints),
    )
    return {
        "WHEEL_SHA256": manifest["artifacts"][wheel.name],
        "SOURCE_COMMIT": manifest["commit"],
        "VERSION": manifest["version"],
    }


def model_files(lock: Path = MODEL_LOCK) -> tuple[str, dict[str, str]]:
    """Read a sha256sum manifest rooted at one public model revision."""
    rows = [line.split() for line in lock.read_text().splitlines()]
    (revision,) = {path.split("/")[0] for _, path in rows}
    files = {path.split("/", 1)[1]: checksum for checksum, path in rows}
    if len(rows) != 4 or set(files) != {
        "config.json",
        "model.bin",
        "tokenizer.json",
        "vocabulary.txt",
    }:
        raise ValueError("Incomplete model lock")
    return revision, files


def stage_model(work: Path) -> Path:
    """Reuse a complete local snapshot or download the pinned public tiny fixture."""
    cache = Path(
        os.environ.get("SLOWER_WHISPER_CACHE_ROOT", "~/.cache/slower-whisper")
    ).expanduser()
    folder = "models--" + TINY_REPO.replace("/", "--")
    revision, files = model_files()
    source = cache / "whisper" / folder / "snapshots" / revision
    if not all((source / name).is_file() for name in files):
        source = Path(
            output(
                "uvx",
                "--from",
                "huggingface-hub==0.36.0",
                "hf",
                "download",
                TINY_REPO,
                *files,
                "--revision",
                revision,
                "--cache-dir",
                str(work / "download"),
            )
        )
    cache_path = work / "whisper"
    snapshot = cache_path / folder / "snapshots" / revision
    snapshot.mkdir(parents=True)
    (cache_path / folder / "refs").mkdir()
    (cache_path / folder / "refs/main").write_text(revision)
    for name in files:
        # Docker copies these files as root. Keep them readable by the runtime UID.
        destination = snapshot / name
        shutil.copyfile(source / name, destination)
        if digest(destination) != files[name]:
            raise ValueError(f"Unexpected faster-whisper-tiny file: {name}")
        destination.chmod(0o644)
    for path in cache_path.rglob("*"):
        if path.is_dir():
            path.chmod(0o755)
    cache_path.chmod(0o755)
    (cache_path / folder / "refs/main").chmod(0o644)
    return cache_path


def build(context: Path, variant: str, args: dict[str, str], tag: str) -> str:
    target, mode, device = IMAGES[variant]
    values = dict(args, INSTALL_MODE=mode)
    if target != "api":
        values["DEVICE"] = device
    command = [
        "docker",
        "build",
        "-f",
        str(ROOT / "config/Dockerfile"),
        "--target",
        target,
        "-t",
        tag,
    ]
    for key, value in values.items():
        command.extend(["--build-arg", f"{key}={value}"])
    subprocess.run([*command, str(context)], cwd=ROOT, check=True, timeout=1800)
    [image] = json.loads(output("docker", "image", "inspect", tag))
    labels = image["Config"]["Labels"]
    if labels.get("org.effortlessmetrics.wheel.sha256") != args["WHEEL_SHA256"]:
        raise ValueError("Image has the wrong wheel label")
    return image["Id"]


def wait_healthy(container: str, timeout: float = 45) -> None:
    """A short probe can finish before Docker schedules its first health command."""
    deadline = time.monotonic() + timeout
    while True:
        state = output("docker", "inspect", "-f", "{{.State.Health.Status}}", container)
        if state == "healthy":
            return
        if state != "starting" or time.monotonic() >= deadline:
            raise RuntimeError(f"API health check returned {state}")
        time.sleep(1)


def exercise(image: str, variant: str, model: Path | None) -> dict:
    """No host ports, host path mounts, or network access are needed for acceptance."""
    api = variant.startswith("api")
    script = (ROOT / "scripts/container_probe.py").read_text()
    if not api:
        output("docker", "run", "--rm", "--network", "none", image, "--version")
    flags = [
        "--network",
        "none",
        "-e",
        "HF_HUB_OFFLINE=1",
        "-e",
        "SLOWER_WHISPER_MODEL=tiny",
        "-e",
        "SLOWER_WHISPER_LANGUAGE=en",
        "-e",
        "SLOWER_WHISPER_WORD_TIMESTAMPS=true",
    ]
    probe = ["-I", "-", variant]
    command = [image] if api else ["-i", "--entrypoint", "python", image, *probe]
    container = output("docker", "create", *flags, *command)
    try:
        if model is not None:
            output("docker", "cp", str(model), f"{container}:/cache/")
            fixture = model.parent / "meeting.wav"
            shutil.copyfile(FIXTURE, fixture)
            fixture.chmod(0o644)
            output("docker", "cp", str(fixture), f"{container}:/data/raw_audio/meeting.wav")
        if api:
            output("docker", "start", container)
            response = output("docker", "exec", "-i", container, "python", *probe, stdin=script)
            wait_healthy(container)
            output("docker", "stop", "-t", "90", container)
        else:
            response = output("docker", "start", "-ai", container, stdin=script)
        if output("docker", "wait", container) != "0":
            raise RuntimeError(f"{variant} failed to exit cleanly")
        return json.loads(response)
    except Exception:
        subprocess.run(["docker", "logs", "--tail", "30", container], check=False, timeout=15)
        raise
    finally:
        subprocess.run(["docker", "rm", "-f", container], check=True, timeout=60)


def validate_result(variant: str, manifest: dict, result: dict) -> None:
    expected = {
        "source_commit": manifest["commit"][:12],
        "build_id": manifest["build_id"],
        "version": manifest["version"],
    }
    if any(result.get(field) != value for field, value in expected.items()):
        raise ValueError("Installed image identity differs from the accepted wheel")
    if not isinstance(result.get("uid"), int) or result["uid"] <= 0:
        raise ValueError("Expected a non-root deployment user")
    target, mode, _ = IMAGES[variant]
    if target == "api":
        required = ("rest_segments", "ws_finalized", "ws_last_event")
    elif target == "gpu":
        required = ("cuda_libraries_loaded",)
    else:
        required = ("batch_segments",)
    if mode.endswith("full"):
        required += ("torch", "torchaudio")
    if missing := [key for key in required if not result.get(key)]:
        raise ValueError(f"Incomplete {variant} acceptance: {missing}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--local", action="store_true", help="Build disposable inputs from Git HEAD"
    )
    source.add_argument("--sha256", help="Independently supplied manifest digest")
    parser.add_argument("--commit")
    parser.add_argument("--dist", type=Path, default=ROOT / "dist")
    parser.add_argument("--image", choices=tuple(IMAGES), action="append")
    parser.add_argument("--output", type=Path, default=ROOT / "qualification/images")
    args = parser.parse_args()
    if bool(args.commit) != bool(args.sha256):
        parser.error("--commit and --sha256 must be supplied together")
    with tempfile.TemporaryDirectory(prefix="images-") as folder:
        work = Path(folder)
        dist, commit, sha = (
            local_pair(work) if args.local else (args.dist, args.commit, args.sha256)
        )
        manifest = verify(dist, sha, commit)
        context = work / "context"
        inputs = stage_inputs(context, dist, manifest)
        model = None
        for variant in args.image or ["cpu-base", "api"]:
            tag = f"slower-whisper:{variant}"
            image = build(context, variant, inputs, tag)
            use_model = not variant.startswith("gpu")
            if model is None and use_model:
                model = stage_model(work)
            result = exercise(image, variant, model if use_model else None)
            validate_result(variant, manifest, result)
            receipt = dict(
                result,
                image_id=image,
                variant=variant,
                commit=commit,
                manifest_sha256=sha,
                wheel_sha256=inputs["WHEEL_SHA256"],
                constraints_sha256=digest(context / "dist/constraints.txt"),
            )
            if use_model:
                receipt.update(
                    model_sha256=model_files()[1]["model.bin"],
                    model_lock_sha256=digest(MODEL_LOCK),
                    audio_sha256=digest(FIXTURE),
                )
            args.output.mkdir(exist_ok=True, parents=True)
            document = json.dumps(receipt, sort_keys=True, indent=2) + "\n"
            (args.output / f"{variant}.json").write_text(document)
            print(document, flush=True)


if __name__ == "__main__":
    main()
