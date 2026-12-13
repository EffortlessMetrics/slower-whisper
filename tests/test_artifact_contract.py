"""Negative and positive controls for the release input manifest and public boundary."""

from __future__ import annotations

import ast
import io
import json
import sys
import tarfile
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import build_distributions
from scripts import check_installed_surface as installed
from scripts import qualify_artifacts as qualification
from scripts.installed_profiles import PROFILES, REAL_CPU_TESTS, TEST_MODULES, TOOLING
from scripts.write_build_info import render_build_info

COMMIT = "abcde123456789" * 2
BUILD = "qualification-123-2"


def _build(
    directory: Path,
    *,
    change_wheel=None,
    change_sdist=None,
    omit_sdist: str | None = None,
    build_id=BUILD,
    version=None,
) -> dict[str, bytes]:
    project = qualification.PROJECT
    project_name = project["name"]
    release = version or project["version"]
    metadata = f"Name: {project_name}\nVersion: {release}\n"
    metadata += "".join(f"Provides-Extra: {extra}\n" for extra in project["optional-dependencies"])
    metadata += "\nFixture package description.\n"
    files = dict.fromkeys(qualification.REQUIRED, b"")
    files["transcription/_build_info.py"] = render_build_info(
        source_commit=COMMIT, build_id=build_id
    ).encode()
    with zipfile.ZipFile(directory / "example.whl", mode="w") as wheel:
        wheel.writestr("example.dist-info/METADATA", metadata)
        for name, data in (files | (change_wheel or {})).items():
            wheel.writestr(name, data)
    inputs = dict.fromkeys(qualification.SDIST_INPUTS, b"")
    identity = f'name = "{project_name}"\nversion = "{release}"\n'.encode()
    inputs["pyproject.toml"] = b"[project]\n" + identity
    inputs["uv.lock"] = b"[[package]]\n" + identity + b'source = { editable = "." }\n'

    with tarfile.open(directory / "example.tar.gz", mode="w:gz") as source:
        contents = inputs | files | {"PKG-INFO": metadata.encode()} | (change_sdist or {})
        if omit_sdist is not None:
            del contents[omit_sdist]
        for name, data in contents.items():
            item = tarfile.TarInfo("example/" + name)
            item.size = len(data)
            source.addfile(item, io.BytesIO(data))
    return files


@pytest.mark.parametrize(
    "name",
    ["CHANGELOG.md", "THIRD_PARTY_NOTICES.md", ".pre-commit-config.yaml", "LICENSE-MIT", "uv.lock"],
)
def test_source_only_inputs_are_required_even_when_the_wheel_matches(tmp_path, name):
    staged = _build(tmp_path, omit_sdist=name)
    with pytest.raises(ValueError, match="Missing") as error:
        qualification.record(tmp_path, COMMIT, BUILD, staged=staged)
    assert name in str(error.value)
    assert not (tmp_path / "input-receipt.json").exists()


@pytest.mark.parametrize("filename", ["pyproject.toml", "uv.lock"])
def test_candidate_rejects_stale_version_in_packed_source(tmp_path, filename):
    build = "candidate-12-3"
    version = qualification.artifact_version(qualification.PROJECT["version"], build)
    original = (qualification.ROOT / filename).read_bytes()
    staged = _build(tmp_path, build_id=build, version=version, change_sdist={filename: original})
    with pytest.raises(ValueError, match=filename):
        qualification.record(tmp_path, COMMIT, build, staged=staged)
    assert not (tmp_path / "input-receipt.json").exists()


def test_source_requirements_cover_literal_includes_only():
    manifest = """
    # include old
    include README.md *.cfg .config # release files
    include package/schema.json file?.py docs/[abc].txt
    recursive-include package *.md
    exclude other
    """
    assert qualification.literal_includes(manifest) == {
        "README.md",
        ".config",
        "package/schema.json",
    }


def _stage(root: Path, files: dict[str, bytes]) -> None:
    for name, contents in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(contents)


@pytest.mark.parametrize(
    ("name", "staged", "packed"),
    [
        ("transcription/store/_actions.py", b"source", None),
        ("transcription/schemas/new.schema.json", b"{}", b"[]"),
        ("slower_whisper/old.py", None, b"stale"),
    ],
)
def test_matching_archives_must_also_match_the_staged_packages(
    tmp_path, monkeypatch, name, staged, packed
):
    change = {name: packed} if packed is not None else {}
    files = _build(tmp_path, change_wheel=change, change_sdist=change)
    if staged is not None:
        files[name] = staged
    _stage(tmp_path, files)
    monkeypatch.setattr(qualification, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="staged") as error:
        qualification.record(tmp_path, COMMIT, BUILD)
    assert name in str(error.value)
    assert not (tmp_path / "input-receipt.json").exists()


def test_verify_does_not_need_the_staging_tree_after_recording(tmp_path, monkeypatch):
    addition = {"transcription/feature.py": b"contents"}
    files = _build(tmp_path, change_wheel=addition, change_sdist=addition)
    _stage(
        tmp_path,
        files
        | addition
        | {
            "transcription/historian/private.py": b"local tool",
            "transcription/schemas/pr-dossier-v2.schema.json": b"{}",
            "slower_whisper/__pycache__/module.pyc": b"cache",
            "scripts/tool.py": b"local tool",
        },
    )
    monkeypatch.setattr(qualification, "ROOT", tmp_path)
    digest = qualification.record(tmp_path, COMMIT, BUILD)
    monkeypatch.setattr(qualification, "ROOT", tmp_path / "empty")
    assert qualification.verify(tmp_path, digest, COMMIT)["commit"] == COMMIT


@pytest.mark.parametrize("rewrite", [False, True])
def test_build_snapshots_packages_after_stamping_and_before_running_the_backend(
    tmp_path, monkeypatch, rewrite
):
    package = "transcription/component.py"
    source = tmp_path / "source"
    files = _build(tmp_path)
    files["transcription/_build_info.py"] = b"unstamped"
    files["pyproject.toml"] = (qualification.ROOT / "pyproject.toml").read_bytes()
    files[package] = b"original"
    _stage(source, files)
    dist = tmp_path / "dist"

    def run(command, *, cwd, **kwargs):
        if command[:2] == ["git", "archive"]:
            with tarfile.open(command[command.index("-o") + 1], "w") as archive:
                archive.add(source, arcname=".")
            return
        assert command[:2] == ["uv", "build"]
        if rewrite:
            (cwd / package).write_bytes(b"changed")
        addition = {package: (cwd / package).read_bytes()}
        dist.mkdir()
        _build(dist, change_wheel=addition, change_sdist=addition)
        stem = "slower_whisper-" + qualification.PROJECT["version"]
        (dist / "example.whl").rename(dist / f"{stem}-py3-none-any.whl")
        (dist / "example.tar.gz").rename(dist / f"{stem}.tar.gz")

    monkeypatch.setattr(build_distributions, "checkout_commit", lambda: COMMIT)
    monkeypatch.setattr(build_distributions, "subprocess", SimpleNamespace(run=run))
    if rewrite:
        with pytest.raises(ValueError, match="staged.*component"):
            build_distributions.build(dist, COMMIT, BUILD)
        assert not (dist / "input-receipt.json").exists()
    else:
        digest = build_distributions.build(dist, COMMIT, BUILD)
        assert qualification.verify(dist, digest, COMMIT)["build_id"] == BUILD


@pytest.mark.parametrize("name", ["example.whl", "example.tar.gz", "input-receipt.json"])
def test_installed_checks_are_bound_to_both_artifacts_and_the_build(tmp_path, name):
    staged = _build(tmp_path)
    digest = qualification.record(tmp_path, COMMIT, BUILD, staged=staged)
    result = qualification.verify(tmp_path, digest, COMMIT)
    assert set(result["artifacts"]) == {"example.whl", "example.tar.gz"}
    assert result["build_id"] == BUILD
    assert result["version"] == qualification.PROJECT["version"]
    with pytest.raises(ValueError, match="different commit"):
        qualification.verify(tmp_path, digest, COMMIT[::-1])
    with (tmp_path / name).open("ab") as artifact:
        artifact.write(b"changed")
    with pytest.raises(ValueError, match="digest mismatch"):
        qualification.verify(tmp_path, digest, COMMIT)


@pytest.mark.parametrize("in_wheel", [True, False])
@pytest.mark.parametrize(
    ("name", "reason"),
    [
        ("transcription/historian/llm_client.py", "Repository-only"),
        ("scripts/verify_all.py", "Repository-only"),
        ("transcription/schemas/pr-dossier-v2.schema.json", "Repository-only"),
        ("transcription/_build_info.py", "identity"),
        ("transcription/schemas/receipt-v1.schema.json", "disagree"),
        ("transcription/component.py", "disagree"),
    ],
)
def test_reject_wrong_inventory_or_embedded_identity(tmp_path, name, reason, in_wheel):
    change = {name: b"changed"}
    _build(
        tmp_path,
        change_wheel=change if in_wheel else None,
        change_sdist=None if in_wheel else change,
    )
    with pytest.raises(ValueError, match=reason):
        qualification.record(tmp_path, COMMIT, BUILD)


def test_reject_regenerated_manifest_without_trusted_hash(tmp_path):
    staged = _build(tmp_path)
    digest = qualification.record(tmp_path, COMMIT, BUILD, staged=staged)
    path = tmp_path / "input-receipt.json"
    data = json.loads(path.read_text())
    data["version"] = "999.0"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="manifest digest mismatch"):
        qualification.verify(tmp_path, digest, COMMIT)


def test_reject_non_object_manifest_even_when_digest_matches(tmp_path):
    path = tmp_path / "input-receipt.json"
    path.write_text("[]")
    with pytest.raises(ValueError, match="manifest object"):
        qualification.verify(tmp_path, qualification.digest(path), COMMIT)


@pytest.mark.parametrize(
    ("group", "real", "expected"),
    [
        ("compat", True, ["base"]),
        ("service", True, ["api"]),
        ("models", True, []),
        ("published", True, ["base", "api"]),
        ("all", True, ["base", "api"]),
        ("service", False, []),
        ("compat", False, []),
    ],
)
def test_installed_receipt_names_the_profiles_using_tiny(
    tmp_path, monkeypatch, group, real, expected
):
    staged = _build(tmp_path)
    digest = qualification.record(tmp_path, COMMIT, BUILD, staged=staged)
    args = [
        "check_installed_surface.py",
        "--dist",
        str(tmp_path),
        "--sha256",
        digest,
        "--commit",
        COMMIT,
        "--python",
        "3.12",
        "--results",
        str(tmp_path),
    ]
    if group != "all":
        args.extend(["--group", group])
    if real:
        args.append("--real")
    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setattr(installed.subprocess, "run", lambda *a, **kw: None)
    checked = []

    def exercise(**kwargs):
        checked.append((kwargs["profile"], kwargs["artifact"].name, kwargs["real"]))

    monkeypatch.setattr(installed, "exercise", exercise)
    installed.main()
    summary = json.loads((tmp_path / f"{group}-3.12.json").read_text())
    assert summary["real_cpu"] is bool(expected)
    assert summary["real_cpu_profiles"] == expected
    assert checked == [
        (profile, filename, profile in expected)
        for profile in summary["profiles"]
        for filename in sorted(summary["artifacts"])
    ]


def _installed_commands(tmp_path, monkeypatch, profile):
    commands = []

    def capture(args, **kwargs):
        commands.append(tuple(map(str, args)))

    monkeypatch.setattr(installed.subprocess, "run", capture)
    installed.exercise(
        artifact=tmp_path / "example.whl",
        profile=profile,
        python="3.12",
        constraints=tmp_path / "constraints.txt",
        results=tmp_path,
        real=False,
        document={"version": "1.0", "build_id": BUILD, "commit": COMMIT},
    )
    return commands


def test_installed_timing_scorer_is_available_after_first_use_and_before_checks(
    tmp_path, monkeypatch
):
    commands = _installed_commands(tmp_path, monkeypatch, "base")
    first_use = next(i for i, args in enumerate(commands) if installed.PROBE.name in " ".join(args))
    tests = next(i for i, args in enumerate(commands) if "--junitxml" in args)
    (install,) = [i for i, args in enumerate(commands) if "jiwer" in args]
    assert first_use < install < tests


def test_installed_api_starts_without_test_transports(tmp_path, monkeypatch):
    commands = _installed_commands(tmp_path, monkeypatch, "api")
    app = next(i for i, args in enumerate(commands) if "assert create_app()" in args[-1])
    probe = next(i for i, args in enumerate(commands) if installed.PROBE.name in " ".join(args))
    for transport in ("httpx", "httpx2"):
        (install,) = [i for i, args in enumerate(commands) if transport in args]
        assert app < install < probe


@pytest.mark.parametrize("profile", ["base", "api", "integrations"])
def test_isolated_async_fixtures_have_a_function_loop(tmp_path, monkeypatch, profile):
    commands = _installed_commands(tmp_path, monkeypatch, profile)
    (args,) = [args for args in commands if "pytest_asyncio.plugin" in args]
    assert args[args.index("-o") + 1] == "asyncio_default_fixture_loop_scope=function"
    probe = next(i for i, cmd in enumerate(commands) if installed.PROBE.name in " ".join(cmd))
    (plugin,) = [i for i, cmd in enumerate(commands) if "pytest-asyncio" in cmd]
    assert probe < plugin < commands.index(args)
    if profile == "base":
        assert args[args.index("-W") + 1] == "error"


def test_runtime_profiles_have_one_isolated_probe_each():
    tests = [item for group in PROFILES.values() for item in group]
    assert sorted(tests) == sorted(
        (set(qualification.PROJECT["optional-dependencies"]) - TOOLING) | {"base"}
    )
    assert set(TEST_MODULES) == set(tests)
    assert set(REAL_CPU_TESTS) == {"base", "api"}
    smoke = {name for modules in REAL_CPU_TESTS.values() for name in modules}
    for profile, modules in TEST_MODULES.items():
        assert not smoke.intersection(modules)
        selected = modules + REAL_CPU_TESTS.get(profile, ())
        assert len(selected) == len(set(selected))
        for module in selected:
            assert (qualification.ROOT / "tests" / module).is_file()


def test_public_imports_do_not_depend_on_excluded_modules():
    """Catch delayed imports that a single healthy transaction might not exercise."""
    errors = []
    for package in ("transcription", "slower_whisper"):
        for path in (qualification.ROOT / package).rglob("*.py"):
            relative = path.relative_to(qualification.ROOT)
            if relative.as_posix().startswith(qualification.EXCLUDED):
                continue
            tree = ast.parse(path.read_bytes())
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    base = list(relative.parts[: -node.level]) if node.level else []
                    if node.module:
                        base.extend(node.module.split("."))
                    names = [".".join([*base, alias.name]) for alias in node.names]
                elif isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                else:
                    continue
                for name in names:
                    if (name.replace(".", "/") + "/").startswith(qualification.EXCLUDED):
                        errors.append(f"{relative}:{node.lineno} imports {name}")
    assert errors == []
