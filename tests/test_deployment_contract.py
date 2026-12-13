"""Cross-check rendered inputs, installed image evidence and CLI arguments."""

from __future__ import annotations

import io
import json
import subprocess
import urllib.error
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

from scripts import accept_containers as deploy
from scripts import container_probe
from transcription.cli import build_parser

ROOT = deploy.ROOT
KUBE = ROOT / "k8s"
MANIFEST = {"commit": "abcdef0123456789", "build_id": "candidate-7", "version": "1.2.3"}
IDENTITY = {
    "source_commit": MANIFEST["commit"][:12],
    "build_id": MANIFEST["build_id"],
    "version": MANIFEST["version"],
    "uid": 1000,
}


def read_yaml(file: str) -> dict:
    return yaml.safe_load((ROOT / file).read_text())


def test_service_selects_only_the_single_api_and_has_distinct_health_checks():
    deployment = read_yaml("k8s/deployment.yaml")["spec"]
    template = deployment["template"]
    service = read_yaml("k8s/service.yaml")["spec"]
    assert deployment["replicas"] == 1 and deployment["strategy"]["type"] == "Recreate"
    assert (
        deployment["selector"]["matchLabels"]
        == service["selector"]
        == template["metadata"]["labels"]
    )
    [api] = template["spec"]["containers"]
    assert api["image"] == "slower-whisper:api" and "command" not in api and "args" not in api
    [port] = api["ports"]
    assert service["ports"][0]["targetPort"] == port["name"]
    assert service["ports"][0]["port"] == port["containerPort"] == 8000
    for kind, path in [("startup", "ready"), ("readiness", "ready"), ("liveness", "live")]:
        assert api[f"{kind}Probe"]["httpGet"] == {"path": f"/health/{path}", "port": port["name"]}
    assert template["spec"]["terminationGracePeriodSeconds"] > 60
    [volume] = template["spec"]["volumes"]
    assert (
        volume["persistentVolumeClaim"]["claimName"]
        == read_yaml("k8s/pvc.yaml")["metadata"]["name"]
    )
    assert api["volumeMounts"] == [{"mountPath": "/cache", "name": volume["name"]}]
    assert read_yaml("k8s/configmap.yaml")["data"]["SLOWER_WHISPER_CACHE_ROOT"] == "/cache"
    dockerfile = (ROOT / "config/Dockerfile").read_text()
    api_stage = dockerfile.split("FROM base AS api")[1].split("FROM base AS runtime")[0]
    [command] = [json.loads(line[4:]) for line in api_stage.splitlines() if line.startswith("CMD ")]
    assert command[command.index("--workers") + 1] == "1"
    assert command[command.index("--port") + 1] == str(port["containerPort"])
    assert "/health/ready" in api_stage and "requests.get(" not in api_stage


def test_batch_uses_a_finite_cli_job_with_its_own_storage():
    job = read_yaml("k8s/batch/job.yaml")["spec"]
    cron = read_yaml("k8s/cronjob.yaml")["spec"]
    assert cron["suspend"] and cron["concurrencyPolicy"] == "Forbid"
    assert cron["jobTemplate"]["spec"] == job
    assert (
        job["template"]["metadata"]["labels"] != read_yaml("k8s/service.yaml")["spec"]["selector"]
    )
    pod = job["template"]["spec"]
    assert pod["restartPolicy"] == "Never"
    [batch] = pod["containers"]
    assert batch["image"] == "slower-whisper:cpu-base"
    assert "command" not in batch and "ports" not in batch
    parsed = build_parser().parse_args(batch["args"])
    assert (parsed.command, parsed.root, parsed.device, parsed.compute_type) == (
        "transcribe",
        Path("/data"),
        "cpu",
        "int8",
    )
    assert set(batch["resources"]["limits"]) == {"memory", "cpu"}
    claims = yaml.safe_load_all((KUBE / "batch/pvc.yaml").read_text())
    names = {claim["metadata"]["name"] for claim in claims}
    assert {volume["persistentVolumeClaim"]["claimName"] for volume in pod["volumes"]} == names
    assert {mount["mountPath"] for mount in batch["volumeMounts"]} == {"/data", "/cache"}
    assert set(read_yaml("k8s/batch/kustomization.yaml")["resources"]) == {"job.yaml", "pvc.yaml"}


def test_every_compose_batch_command_uses_the_image_cli():
    config = read_yaml("config/docker-compose.yml")
    for service in config["services"].values():
        assert "build" not in service and "entrypoint" not in service
        args = build_parser().parse_args(service["command"])
        assert args.root == Path("/data") and args.command in {"transcribe", "enrich"}
        assert args.device == ("cuda" if "gpu" in service["image"] else "cpu")
        assert service["image"].split(":")[-1] in deploy.IMAGES


def test_docker_jobs_consume_the_build_job_and_cover_every_variant():
    jobs = read_yaml(".github/workflows/artifact-installed-public-surface.yml")["jobs"]
    assert jobs["images"]["needs"] == "build"
    for name in ("artifact-name", "manifest-sha256"):
        assert f"needs.build.outputs.{name}" in jobs["images"]["with"][name]
    workflow = read_yaml(".github/workflows/docker-build.yml")
    matrix = workflow["jobs"]["build"]["strategy"]["matrix"]
    assert set(matrix["variant"]) == set(deploy.IMAGES)
    assert set(workflow["jobs"]["docker-build-success"]["needs"]) == {"build", "manifests"}


def test_only_new_revisions_of_the_same_pr_can_cancel_qualification():
    workflow = read_yaml(".github/workflows/artifact-installed-public-surface.yml")
    policy = workflow["concurrency"]
    assert "${{ github.workflow }}" in policy["group"]
    assert "${{ github.ref }}" in policy["group"]
    assert policy["cancel-in-progress"] == "${{ github.event_name == 'pull_request' }}"


def test_layer_compression_is_opt_in_on_disposable_builds():
    workflow = read_yaml(".github/workflows/docker-build.yml")
    steps = workflow["jobs"]["build"]["steps"]
    (build,) = (step for step in steps if "accept_containers.py" in step.get("run", ""))
    assert build["env"]["TEMPORARY"] == (
        "${{ github.event_name == 'pull_request' || "
        "(github.event_name == 'push' && github.ref == 'refs/heads/main') }}"
    )
    assert 'if [[ "$TEMPORARY" == "true" ]]' in build["run"]
    assert "options+=(--fast-layers)" in build["run"]
    assert '"${options[@]}"' in build["run"]


@pytest.mark.parametrize("variant", deploy.IMAGES)
@pytest.mark.parametrize("fast", [False, True])
def test_temporary_export_keeps_the_same_build_and_label_checks(
    tmp_path, monkeypatch, variant, fast
):
    commands = []
    tag = f"slower-whisper:{variant}"
    inputs = {"WHEEL_SHA256": "a" * 64, "VERSION": "1.2.3"}
    labels = {"org.effortlessmetrics.wheel.sha256": inputs["WHEEL_SHA256"]}

    def build(command, **kwargs):
        assert kwargs["check"]
        commands.append(command)

    def inspect(*args):
        assert args == ("docker", "image", "inspect", tag)
        return json.dumps([{"Id": "loaded", "Config": {"Labels": labels}}])

    monkeypatch.setattr(subprocess, "run", build)
    monkeypatch.setattr(deploy, "output", inspect)
    options = {"fast_layers": True} if fast else {}
    assert deploy.build(tmp_path, variant, inputs, tag, **options) == "loaded"
    [command] = commands
    assert command[:2] == ["docker", "build"]
    assert command[-1] == str(tmp_path)
    assert "--push" not in command
    target, mode, device = deploy.IMAGES[variant]
    assert command[command.index("--target") + 1] == target
    assert command[command.index("-t") + 1] == tag
    assert f"INSTALL_MODE={mode}" in command
    if target != "api":
        assert f"DEVICE={device}" in command
    for key, value in inputs.items():
        assert f"{key}={value}" in command
    if fast:
        output = command[command.index("--output") + 1]
        assert output == "type=image,compression=zstd,compression-level=1,oci-mediatypes=true"
    else:
        assert "--output" not in command
    labels.clear()
    with pytest.raises(ValueError, match="wrong wheel label"):
        deploy.build(tmp_path, variant, inputs, tag, **options)


def test_stage_only_one_wheel_constraints_and_installer(tmp_path, monkeypatch):
    dist = tmp_path / "dist"
    dist.mkdir()
    wheel = dist / "qualified.whl"
    wheel.write_bytes(b"qualified")
    (dist / "ignored.py").write_text("ignored")
    manifest = dict(MANIFEST, artifacts={wheel.name: deploy.digest(wheel)})
    context = tmp_path / "context"

    def export(*args):
        assert args[:3] == ("uv", "export", "--locked")
        Path(args[-1]).write_text("torch==2.8.0")

    monkeypatch.setattr(deploy, "output", export)
    args = deploy.stage_inputs(context, dist, manifest)
    assert args["WHEEL_SHA256"] == deploy.digest(wheel)
    assert {p.relative_to(context).as_posix() for p in context.rglob("*") if p.is_file()} == {
        "config/install-wheel.sh",
        "dist/constraints.txt",
        "dist/qualified.whl",
    }
    (dist / "other.whl").touch()
    with pytest.raises(ValueError):
        deploy.stage_inputs(tmp_path / "duplicate", dist, manifest)


@pytest.mark.parametrize("variant", deploy.IMAGES)
def test_installer_requires_exact_wheel_before_using_locked_constraints(tmp_path, variant):
    target, mode, device = deploy.IMAGES[variant]
    role = "api" if target == "api" else device
    installer = (ROOT / "config/install-wheel.sh").read_text().replace("/input/", "./")
    (tmp_path / "dist").mkdir()
    wheel = tmp_path / "dist/test.whl"
    wheel.write_bytes(b"accepted")
    (tmp_path / "install.sh").write_text('uv() { echo "uv $*"; }\n' + installer)
    command = ["sh", "install.sh", role, mode, deploy.digest(wheel)]
    run = subprocess.run(command, cwd=tmp_path, text=True, capture_output=True, check=True)
    assert "--constraint ./dist/constraints.txt" in run.stdout
    assert "uv pip check --system" in run.stdout
    assert ("--torch-backend cpu" in run.stdout) == (variant in {"cpu", "api-full"})
    wheel.write_bytes(b"changed")
    failed = subprocess.run(command, cwd=tmp_path, text=True, capture_output=True)
    assert failed.returncode and "uv pip install" not in failed.stdout


@pytest.mark.parametrize(
    "field",
    [
        "version",
        "source_commit",
        "build_id",
        "uid",
        "rest_segments",
        "ws_finalized",
        "ws_last_event",
    ],
)
def test_incomplete_receipts_cannot_qualify_an_image(field):
    result = dict(IDENTITY, rest_segments=2, ws_finalized=1, ws_last_event=3)
    deploy.validate_result("api", MANIFEST, result)
    result[field] = 0
    with pytest.raises(ValueError):
        deploy.validate_result("api", MANIFEST, result)


def test_readiness_race_times_out_and_unhealthy_is_terminal(monkeypatch):
    states = iter(["starting", "healthy", "unhealthy", "starting"])
    monkeypatch.setattr(deploy, "output", lambda *a: next(states))
    monkeypatch.setattr(deploy.time, "sleep", lambda _: None)
    deploy.wait_healthy("container")
    with pytest.raises(RuntimeError, match="unhealthy"):
        deploy.wait_healthy("container")
    with pytest.raises(RuntimeError, match="starting"):
        deploy.wait_healthy("container", timeout=0)


def test_image_probe_closes_failed_readiness_checks_before_retry(monkeypatch):
    url = container_probe.ORIGIN + "/health/ready"
    first, last = io.BytesIO(b"starting"), io.BytesIO(b"unavailable")
    clock = Mock()
    clock.monotonic.side_effect = [0, 1, 90]
    monkeypatch.setattr(container_probe, "time", clock)
    with (
        urllib.error.HTTPError(url, 503, "Unavailable", {}, first) as retry,
        urllib.error.HTTPError(url, 503, "Unavailable", {}, last) as terminal,
    ):

        def respond(request, *, timeout):
            assert request == url and timeout == 5
            if not clock.sleep.called:
                raise retry
            assert first.closed
            raise terminal

        monkeypatch.setattr(container_probe.urllib.request, "urlopen", respond)
        with pytest.raises(urllib.error.HTTPError) as caught:
            container_probe.check_rest("1.0")
        assert caught.value is terminal
        assert last.closed
        clock.sleep.assert_called_once_with(0.5)


def test_image_probe_releases_each_successful_response(tmp_path, monkeypatch):
    fixture = tmp_path / "meeting.wav"
    fixture.write_bytes(b"fixture")
    monkeypatch.setattr(container_probe, "FIXTURE", fixture)
    responses = [
        io.BytesIO(b'{"checks":{"runtime":{"ready":true}}}'),
        io.BytesIO(b'{"version":"1.0"}'),
        io.BytesIO(b'{"segments":[{"text":"Budget Friday","words":[{"word":"Friday"}]}]}'),
    ]
    calls = Mock(side_effect=responses)
    monkeypatch.setattr(container_probe.urllib.request, "urlopen", calls)
    assert container_probe.check_rest("1.0") == {"rest_segments": 1}
    assert [c.kwargs["timeout"] for c in calls.call_args_list] == [5, 5, 90]
    assert all(response.closed for response in responses)


def test_model_snapshot_requires_all_files_and_correct_hashes(tmp_path, monkeypatch):
    monkeypatch.setenv("SLOWER_WHISPER_CACHE_ROOT", str(tmp_path / "cache"))
    revision, files = deploy.model_files()
    snapshot = tmp_path / "cache/whisper/models--Systran--faster-whisper-tiny/snapshots" / revision
    snapshot.mkdir(parents=True)
    for filename in files:
        (snapshot / filename).write_text("corrupt")
    with pytest.raises(ValueError, match="Unexpected faster-whisper-tiny file"):
        deploy.stage_model(tmp_path / "work")
    broken = tmp_path / "tiny.sha256"
    broken.write_text("\n".join(deploy.MODEL_LOCK.read_text().splitlines()[1:]))
    with pytest.raises(ValueError, match="Incomplete model lock"):
        deploy.model_files(broken)
