"""A preview and an actual run must select the same recordings and annotations."""

from __future__ import annotations

import hashlib
import json
import shutil
import wave
from pathlib import Path

import pytest

from scripts import fetch_datasets, setup_benchmark_datasets
from transcription.benchmark.inputs import identify_inputs
from transcription.benchmark_cli import get_benchmark_runner
from transcription.benchmarks import (
    benchmark_fixtures,
    iter_ami_meetings,
    iter_iemocap_clips,
    list_available_benchmarks,
)
from transcription.cli import main


@pytest.fixture
def staging(tmp_path, monkeypatch):
    root = tmp_path / "corpora"
    monkeypatch.setenv("SLOWER_WHISPER_BENCHMARKS", str(root))
    monkeypatch.delenv("SLOWER_WHISPER_BENCHMARK_FIXTURES", raising=False)
    return root


def audio(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, 16000, 0, "NONE", ""))
        stream.writeframes(b"\0\0" * 1600)


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def rttm(recording, speaker="one"):
    return f"SPEAKER {recording} 1 0.00 0.10 <NA> <NA> {speaker} <NA> <NA>\n"


def preview(track, dataset, *flags):
    return main(["benchmark", "run", "--dry-run", "--track", track, "--dataset", dataset, *flags])


@pytest.mark.parametrize(
    "dataset,manifest_id,folder,extension",
    [
        ("ami", "ami-headset", "diarization/ami-headset", ".Mix-Headset.wav"),
        ("callhome", "callhome-english", "diarization/callhome-english", ".wav"),
        ("libricss", "libricss", "libricss", ".wav"),
    ],
)
def test_manual_diarization_selection(staging, dataset, manifest_id, folder, extension, capsys):
    root = staging / folder
    root.mkdir(parents=True)
    assert not list_available_benchmarks()[dataset]["available"]
    write(root / "splits/test.txt", "B\nA\n")
    for key in ("A", "B", "C"):
        audio(root / f"audio/{key}{extension}")
        write(root / f"rttm/{key}.rttm", rttm(key))

    assert preview("diarization", manifest_id, "--limit", "1") == 0
    output = capsys.readouterr().out.splitlines()
    assert "B" in {line.strip() for line in output}
    assert "A" not in {line.strip() for line in output}
    assert list_available_benchmarks()[dataset]["available"]
    runner = get_benchmark_runner("diarization", dataset)
    samples = runner.get_samples()
    assert [row.id for row in samples] == ["B", "A"]
    assert samples[0].reference_speakers == [{"speaker_id": "one", "start": 0.0, "end": 0.1}]
    result = identify_inputs("diarization", dataset, samples)
    manifest = benchmark_fixtures() / "datasets" / "diarization" / manifest_id / "manifest.json"
    assert result[1] == hashlib.sha256(manifest.read_bytes()).hexdigest()
    info = fetch_datasets.find_dataset(manifest_id)
    assert info and fetch_datasets.verify_dataset(info) == (True, [])
    write(root / "rttm/B.rttm", rttm("B", "replacement"))
    assert identify_inputs("diarization", dataset, runner.get_samples())[0] != result[0]
    assert preview("diarization", dataset, "--split", "dev") == 1
    with pytest.raises((ValueError, FileNotFoundError)):
        get_benchmark_runner("diarization", dataset, split="dev").get_samples()


@pytest.mark.parametrize(
    "defect",
    ["missing", "empty", "incomplete", "duplicate", "bad_time", "wrong_id", "missing_audio"],
)
def test_incomplete_staged_calls_fail_before_model_load(staging, defect):
    root = staging / "diarization/callhome-english"
    write(root / "splits/test.txt", "A\nA\n" if defect == "duplicate" else "A\n")
    audio(root / "audio/A.wav")
    if defect == "missing_audio":
        (root / "audio/A.wav").unlink()
    if defect != "missing":
        write(
            root / "rttm/A.rttm",
            {
                "empty": "",
                "incomplete": rttm("A") + "SPEAKER A\n",
                "bad_time": rttm("A").replace("0.10", "nan"),
                "wrong_id": rttm("B"),
            }.get(defect, rttm("A")),
        )

    assert preview("diarization", "callhome") == 1
    with pytest.raises((ValueError, FileNotFoundError)):
        get_benchmark_runner("diarization", "callhome").get_samples()
    info = fetch_datasets.find_dataset("callhome-english")
    assert info and not fetch_datasets.verify_dataset(info)[0]


def test_ami_setup_preserves_local_split_and_does_not_claim_missing_audio(staging):
    root = staging / "diarization/ami-headset"
    write(root / "splits/test.txt", "local\n")
    setup_benchmark_datasets.setup_ami_rttm()
    assert (root / "splits/test.txt").read_text() == "local\n"
    assert not setup_benchmark_datasets.check_ami_status().available
    audio(root / "audio/local.Mix-Headset.wav")
    write(root / "rttm/local.rttm", rttm("local"))
    assert setup_benchmark_datasets.check_ami_status().available
    assert [x.id for x in iter_ami_meetings()] == ["local"]
    write(root / "rttm/local.rttm", "")
    assert not setup_benchmark_datasets.check_ami_status().available


def test_ami_summary_uses_annotated_meetings_with_both_layouts_present(staging):
    root = staging / "ami"
    write(root / "splits/dev.txt", "legacy\n")
    audio(root / "audio/legacy.Mix-Headset.wav")
    write(root / "annotations/legacy.json", json.dumps({"summary": "Yes", "transcript": "Hello"}))
    audio(staging / "diarization/ami-headset/audio/headset.wav")
    assert preview("semantic", "ami", "--split", "dev") == 0
    samples = get_benchmark_runner("semantic", "ami", "dev").get_samples()
    assert len(samples) == 1 and samples[0].reference_summary == "Yes"
    assert samples[0].reference_transcript == "Hello"
    assert identify_inputs("semantic", "ami", samples, split="dev")[1] is None


def test_iemocap_uses_dialog_ids_and_exact_reference_matches(staging):
    root = staging / "iemocap/Session1"
    dialog = "Ses01F_script01_1"
    for clip in ("F001", "F000"):
        audio(root / f"sentences/wav/{dialog}/{dialog}_{clip}.wav")
    write(
        root / f"dialog/EmoEvaluation/{dialog}.txt",
        f"[0 - 1]\t{dialog}_F0000\tang\t[]\n"
        f"[0 - 1]\t{dialog}_F000\tneu\t[]\n"
        f"[1 - 2]\t{dialog}_F001\tsad\t[]\n",
    )
    assert [s.reference_emotions for s in iter_iemocap_clips()] == [["neutral"], ["sad"]]
    assert preview("emotion", "iemocap", "--limit", "1") == 0
    assert len(get_benchmark_runner("emotion", "iemocap").get_samples(1)) == 1
    assert preview("emotion", "iemocap", "--split", "train") == 1


@pytest.mark.parametrize("track", ["asr", "streaming", "diarization", "emotion"])
def test_smoke_preview_checks_the_selected_audio_digest(track, tmp_path, monkeypatch, staging):
    root = tmp_path / "fixtures"
    family = "asr" if track == "streaming" else track
    folder = Path("datasets") / family / "smoke"
    shutil.copytree(benchmark_fixtures() / folder, root / folder)
    shutil.copy2(benchmark_fixtures() / "manifest_schema.json", root)
    if family != "emotion":
        shutil.copytree(benchmark_fixtures() / "data" / family, root / "data" / family)
    monkeypatch.setenv("SLOWER_WHISPER_BENCHMARK_FIXTURES", str(root))
    manifest = root / folder / "manifest.json"
    data = json.loads(manifest.read_text())
    samples = get_benchmark_runner(track, "smoke").get_samples(1)
    assert [s.id for s in samples] == [data["samples"][0]["id"]]
    assert preview(track, "smoke", "--limit", "1") == 0
    samples[0].audio_path.write_bytes(b"changed")
    assert preview(track, "smoke", "--limit", "1") == 1
    with pytest.raises(ValueError):
        get_benchmark_runner(track, "smoke").get_samples(1)


def test_missing_common_voice_audio_is_previewable_and_cannot_be_scored(staging, capsys):
    dataset = "commonvoice_en_smoke"
    assert not list_available_benchmarks()[dataset]["available"]
    assert preview("asr", dataset, "--limit", "2") == 0
    assert "0/2" in capsys.readouterr().out
    audio(staging / dataset / "cv_en_us_002.wav")
    with pytest.raises((ValueError, FileNotFoundError)):
        get_benchmark_runner("asr", dataset).get_samples(1)
    audio(staging / dataset / "cv_en_us_001.wav")
    assert preview("asr", dataset, "--limit", "2") == 0
    assert "2/2" in capsys.readouterr().out
    assert len(get_benchmark_runner("asr", dataset).get_samples(2)) == 2
    info = fetch_datasets.find_dataset(dataset)
    assert info and not fetch_datasets.verify_dataset(info)[0]


def test_common_voice_offline_verification_is_read_only_and_hashes_are_portable(
    staging, tmp_path, monkeypatch
):
    import subprocess
    import sys

    root = tmp_path / "external-fixtures"
    dataset = "commonvoice_en_smoke"
    relative = Path("datasets/asr") / dataset
    source = benchmark_fixtures()
    shutil.copytree(source / relative, root / relative)
    shutil.copy2(source / "manifest_schema.json", root)
    monkeypatch.setenv("SLOWER_WHISPER_BENCHMARK_FIXTURES", str(root))
    manifest = root / relative / "manifest.json"
    selection = manifest.parent / "custom.csv"
    original = json.loads(manifest.read_text())
    original["sample_source"]["file"] = selection.name
    original["meta"]["sample_count"] = 2
    write(manifest, json.dumps(original))
    write(selection, "clip_id,expected_transcript\nlocal_one,first\nlocal_two,second\n")
    script = source / "scripts/stage_commonvoice.py"

    def check(*args):
        return subprocess.run(
            [sys.executable, "-S", str(script), *args], capture_output=True, text=True, cwd=tmp_path
        )

    missing = check("--verify")
    assert missing.returncode == 1 and "missing_or_empty_file" in missing.stdout
    assert not staging.exists()
    assert "placeholders" in check().stderr
    audio(staging / dataset / "local_one.wav")
    assert check("--verify", "--update-manifest").returncode == 1
    assert json.loads(manifest.read_text()) == original
    audio(staging / dataset / "local_two.wav")
    assert check("--verify", "--update-manifest").returncode == 0
    retained = manifest.read_text()
    assert str(tmp_path) not in retained
    assert len(json.loads(retained)["sample_source"]["audio_sha256"]) == 2
    assert preview("asr", dataset) == 0
    assert [s.id for s in get_benchmark_runner("asr", dataset).get_samples()] == [
        "local_one",
        "local_two",
    ]
    (staging / dataset / "local_two.wav").write_bytes(b"changed")
    assert check("--verify").returncode == 1
    assert preview("asr", dataset) == 1
    assert manifest.read_text() == retained


def test_iemocap_no_consensus_excluded_but_missing_reference_invalid(staging):
    root = staging / "iemocap/Session1"
    dialogue_id = "Ses01F_impro01"
    for name in ("F000", "F001"):
        audio(root / f"sentences/wav/{dialogue_id}/{dialogue_id}_{name}.wav")
    labels = root / f"dialog/EmoEvaluation/{dialogue_id}.txt"
    write(labels, f"[0 - 1]\t{dialogue_id}_F000\txxx\t[]\n[1 - 2]\t{dialogue_id}_F001\thap\t[]\n")
    runner = get_benchmark_runner("emotion", "iemocap")
    assert [s.id for s in runner.get_samples(1)] == [dialogue_id + "_F001"]
    write(labels, f"[1 - 2]\t{dialogue_id}_F001\thap\t[]\n")
    with pytest.raises(ValueError, match="Missing emotion"):
        runner.get_samples(1)


@pytest.mark.parametrize(
    ("reference", "hypothesis", "expected_der"),
    [(["A", "B"], ["one"], 50), (["A"], ["one", "two"], 100), (["A", "B"], ["two", "one"], 0)],
)
def test_identical_time_ranges_preserve_every_overlapping_speaker(
    staging, monkeypatch, reference, hypothesis, expected_der
):
    from types import SimpleNamespace

    pytest.importorskip("pyannote.metrics.diarization")
    root = staging / "libricss"
    audio(root / "audio/together.wav")
    write(root / "rttm/together.rttm", "".join(rttm("together", label) for label in reference))
    runner = get_benchmark_runner("diarization", "libricss")
    turns = [SimpleNamespace(start=0.0, end=0.1, speaker_id=label) for label in hypothesis]
    monkeypatch.setattr(
        runner, "_diarizer", SimpleNamespace(run=lambda _: turns, _pipeline_is_stub=True)
    )
    result = runner.run()
    assert result.receipt.measurement == "simulated"
    rates = {row.name: row.value for row in result.metrics}
    assert rates["der"] == pytest.approx(expected_der)


def test_combined_evaluator_accepts_both_ami_speaker_layouts():
    from types import SimpleNamespace

    pytest.importorskip("pyannote.core")
    from benchmarks.eval_asr_diarization import (
        build_hypothesis_annotation,
        build_reference_annotation,
    )

    flat = [{"speaker_id": name, "start": 0, "end": 1} for name in ("A", "B")]
    grouped = [{"id": name, "segments": [{"start": 0, "end": 1}]} for name in ("A", "B")]
    transcript = SimpleNamespace(
        segments=[SimpleNamespace(start=0, end=1, speaker={"id": name}) for name in ("A", "B")]
    )
    for annotation in (
        build_reference_annotation(flat),
        build_reference_annotation(grouped),
        build_hypothesis_annotation(transcript),
    ):
        assert annotation.labels() == ["A", "B"]


def test_annotation_aliases_are_read_without_changing_the_source(staging):
    from scripts.fix_ami_annotations import fix_annotation_file

    root = staging / "ami"
    audio(root / "audio/meeting.wav")
    path = root / "annotations/meeting.json"
    raw = {
        "meeting_id": "meeting",
        "participants": ["A", "B"],
        "metadata": {"room": "X"},
        "reference_transcript": "Voilà.",
        "reference_summary": "Done.",
        "reference_speakers": [{"id": "A", "segments": [{"start": 0.0, "end": 0.05}]}],
    }
    write(path, json.dumps(raw))
    before = path.read_bytes()
    assert preview("semantic", "ami") == 0
    assert preview("diarization", "ami") == 0
    assert fix_annotation_file(path, dry_run=True)["changed"]
    assert before == path.read_bytes()
    assert fix_annotation_file(path)["changed"]
    current = json.loads(path.read_text(encoding="utf-8"))
    for key in ("meeting_id", "participants", "metadata"):
        assert current[key] == raw[key]
    assert current["transcript"] == "Voilà."
    assert not fix_annotation_file(path)["changed"]
    write(path, json.dumps({**raw, "summary": "conflict"}))
    before = path.read_bytes()
    with pytest.raises(ValueError):
        fix_annotation_file(path)
    assert preview("semantic", "ami") == 1
    assert before == path.read_bytes()


@pytest.mark.parametrize(
    "incomplete",
    [
        {},
        {"summary": "  "},
        {"summary": ["not text"]},
        {"summary": "Good", "meeting_id": "different"},
        {"summary": "Good", "transcript": "  "},
    ],
)
def test_summary_selection_cannot_skip_a_bad_meeting(staging, incomplete):
    root = staging / "ami"
    for name in ("A", "B"):
        audio(root / f"audio/{name}.wav")
    write(root / "annotations/A.json", json.dumps({"transcript": "First", **incomplete}))
    write(root / "annotations/B.json", json.dumps({"transcript": "Second", "summary": "Good"}))
    assert preview("semantic", "ami", "--limit", "1") == 1
    with pytest.raises(ValueError):
        get_benchmark_runner("semantic", "ami").get_samples(limit=1)


def test_ami_shell_checks_the_entire_selected_layout_from_another_directory(staging):
    import subprocess

    script = Path(__file__).resolve().parents[1] / "scripts/verify_ami_setup.sh"

    def verify(*args):
        return subprocess.run(
            [str(script), *args], cwd=staging.parent, capture_output=True, text=True
        )

    root = staging / "ami"
    for n in range(6):
        audio(root / f"audio/{n}.wav")
        write(
            root / f"annotations/{n}.json", json.dumps({"summary": "Brief", "transcript": "Hello"})
        )
    result = verify()
    assert result.returncode == 0 and "6" in result.stdout and "semantic" in result.stdout
    (root / "annotations/5.json").unlink()
    assert verify().returncode == 1
    headset = staging / "diarization/ami-headset"
    audio(headset / "audio/file.Mix-Headset.wav")
    assert verify().returncode == 1
    write(headset / "rttm/file.rttm", rttm("file"))
    result = verify()
    assert result.returncode == 0 and "diarization" in result.stdout
    assert verify("--track", "semantic").returncode == 1
    write(root / "splits/dev.txt", "0\n")
    assert verify("--track", "semantic", "--split", "dev").returncode == 0


def test_ami_status_reports_only_the_tasks_with_a_local_selection(staging):
    root = staging / "ami"
    audio(root / "audio/meeting.wav")
    write(root / "annotations/meeting.json", json.dumps({"transcript": "A", "summary": "Summary"}))
    status = list_available_benchmarks()["ami"]
    assert status["available"] and status["available_tasks"] == ["streaming", "semantic"]
    headset = staging / "diarization/ami-headset"
    audio(headset / "audio/file.wav")
    write(headset / "rttm/file.rttm", rttm("file"))
    status = list_available_benchmarks()["ami"]
    assert status["available_tasks"] == status["tasks"]


def test_manifest_schema_changes_are_applied_to_the_same_path(staging):
    from transcription.benchmark.manifests import load_manifest

    fixtures = benchmark_fixtures()
    source = fixtures / "datasets/asr/smoke/manifest.json"
    path = staging / "datasets/asr/smoke/manifest.json"
    schema = staging / "manifest_schema.json"
    write(path, source.read_text(encoding="utf-8"))
    write(schema, '{"type":"object"}')
    assert load_manifest(path)["id"] == "asr-smoke"
    write(schema, '{"type":"array"}')
    with pytest.raises(ValueError, match="Invalid manifest"):
        load_manifest(path)
    write(schema, '{"type":"object"}')
    assert load_manifest(path)["id"] == "asr-smoke"


@pytest.mark.parametrize("mistake", ["duplicate", "extra", "blank"])
def test_invalid_default_ami_list_cannot_generate_splits(staging, monkeypatch, mistake):
    from transcription.benchmark.manifests import load_manifest

    fixtures = benchmark_fixtures()
    relative = Path("datasets/diarization/ami-headset/manifest.json")
    target = staging.parent / "fixtures"
    path = target / relative
    data = json.loads((fixtures / relative).read_text(encoding="utf-8"))
    items = data["test_meetings"]
    if mistake == "blank":
        items[0] = " "
    else:
        items.append(items[0] if mistake == "duplicate" else "additional")
    write(path, json.dumps(data))
    shutil.copyfile(fixtures / "manifest_schema.json", target / "manifest_schema.json")
    monkeypatch.setenv("SLOWER_WHISPER_BENCHMARK_FIXTURES", str(target))
    monkeypatch.setattr(fetch_datasets, "MANIFEST_DIR", target / "datasets")
    assert fetch_datasets.validate_manifests() == (0, 1)
    assert not setup_benchmark_datasets.setup_ami_rttm()
    with pytest.raises(ValueError):
        load_manifest(path)
    assert not staging.exists()


def test_ami_split_failure_never_publishes_truncated_file(staging, monkeypatch):
    original = Path.write_text
    splits = staging / "diarization/ami-headset/splits"

    def failing(path, content, *args, **kwargs):
        if path.name == "test.txt":
            original(path, content[:3], *args, **kwargs)
            raise OSError("disk full")
        return original(path, content, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "write_text", failing)
        assert not setup_benchmark_datasets.setup_ami_rttm()
    assert not list(splits.iterdir())
    assert setup_benchmark_datasets.setup_ami_rttm()
    assert len((splits / "test.txt").read_text().splitlines()) == 16


def test_ami_split_setup_does_not_replace_concurrent_local_file(staging, monkeypatch):
    original = Path.hardlink_to

    def concurrent(path, source):
        if path.name == "test.txt":
            write(path, "custom\n")
        return original(path, source)

    monkeypatch.setattr(Path, "hardlink_to", concurrent)
    assert setup_benchmark_datasets.setup_ami_rttm()
    splits = staging / "diarization/ami-headset/splits"
    assert (splits / "test.txt").read_text() == "custom\n"
    assert {f.name for f in splits.iterdir()} == {"test.txt", "dev.txt"}


@pytest.mark.parametrize("track", ["semantic", "diarization", "streaming"])
def test_headset_manifest_id_cannot_substitute_legacy_ami(staging, track):
    root = staging / "ami"
    audio(root / "audio/A.wav")
    write(root / "annotations/A.json", json.dumps({"transcript": "speech", "summary": "short"}))
    write(root / "rttm/A.rttm", rttm("A"))
    if track == "semantic":
        audio(staging / "diarization/ami-headset/audio/B.wav")
    assert preview(track, "ami") == 0
    assert preview(track, "ami-headset") == 1
    with pytest.raises(ValueError, match="ami-headset"):
        get_benchmark_runner(track, "ami-headset")


def test_streaming_reads_ami_audio_even_when_labels_are_unusable(staging):
    root = staging / "ami"
    audio(root / "audio/A.wav")
    write(root / "annotations/A.json", json.dumps({"transcript": "speech"}))
    write(root / "rttm/A.rttm", rttm("different"))
    assert preview("diarization", "ami") == 1
    assert preview("streaming", "ami") == 0
    sample = get_benchmark_runner("streaming", "ami").get_samples()[0]
    assert sample.id == "A" and sample.reference_speakers is None
    assert sample.reference_transcript is None


def test_shared_selector_enforces_track_and_manifest(staging, monkeypatch):
    from transcription.benchmark_cli import ASRBenchmarkRunner

    root = staging / "ami"
    audio(root / "audio/A.wav")
    write(root / "annotations/A.json", json.dumps({"transcript": "speech"}))
    with pytest.raises(ValueError, match="not supported"):
        ASRBenchmarkRunner("asr", "ami").get_samples()
    corpus = staging / "diarization/callhome-english"
    audio(corpus / "audio/A.wav")
    write(corpus / "rttm/A.rttm", rttm("A"))
    fixture = staging.parent / "fixtures"
    rel = Path("datasets/diarization/callhome-english/manifest.json")
    manifest = json.loads((benchmark_fixtures() / rel).read_text())
    manifest["schema_version"] = 99
    write(fixture / rel, json.dumps(manifest))
    monkeypatch.setenv("SLOWER_WHISPER_BENCHMARK_FIXTURES", str(fixture))
    assert preview("diarization", "callhome") == 1
    with pytest.raises(ValueError, match="manifest"):
        get_benchmark_runner("diarization", "callhome").get_samples()


def test_simulated_libricss_benchmark_scores_flac(staging, monkeypatch):
    import numpy as np
    import soundfile as sf

    pytest.importorskip("pyannote.metrics.diarization")
    monkeypatch.setenv("SLOWER_WHISPER_PYANNOTE_MODE", "stub")
    root = staging / "libricss"
    (root / "audio").mkdir(parents=True)
    sf.write(root / "audio" / "clip.flac", np.zeros(16000), 16000)
    write(root / "splits/test.txt", "clip.flac\n")
    write(
        root / "rttm/clip.rttm",
        "SPEAKER clip 1 0.00 0.50 <NA> <NA> left <NA> <NA>\n"
        "SPEAKER clip 1 0.50 0.50 <NA> <NA> right <NA> <NA>\n",
    )
    result = get_benchmark_runner("diarization", "libricss").run()
    assert result.receipt.measurement == "simulated"
    assert {row.name: row.value for row in result.metrics}["der"] == 0


def test_selected_files_win_without_guessing_the_format(staging):
    root = staging / "libricss"
    for name in ("A.wav", "A.flac"):
        audio(root / "audio" / name)
    write(root / "rttm/A.rttm", rttm("A"))
    split = root / "splits/test.txt"
    runner = get_benchmark_runner("diarization", "libricss")
    for name in ("A.wav", "A.flac"):
        write(split, name + "\n")
        selection = runner.get_samples()
        assert [(s.id, s.audio_path.name) for s in selection] == [("A", name)]
    for bad in ("A", "A.ogg", "A.wav\nA.flac", "../A.wav"):
        write(split, bad + "\n")
        with pytest.raises((ValueError, FileNotFoundError)):
            runner.get_samples()


def _local_voice(staging, monkeypatch):
    root = staging.parent / "fixture"
    relative = Path("datasets/asr/commonvoice_en_smoke/manifest.json")
    fixture = benchmark_fixtures()
    data = json.loads((fixture / relative).read_text())
    manifest = root / relative
    manifest.parent.mkdir(parents=True)
    shutil.copyfile(fixture / "manifest_schema.json", root / "manifest_schema.json")
    monkeypatch.setenv("SLOWER_WHISPER_BENCHMARK_FIXTURES", str(root))
    return data, manifest


@pytest.mark.parametrize("key_name", ["sha256", "audio_sha256"])
def test_inline_common_voice_selection_verifies_declared_digest(staging, monkeypatch, key_name):
    data, manifest = _local_voice(staging, monkeypatch)
    data["meta"]["sample_count"] = 1
    data.pop("sample_source", None)
    clip = manifest.parent / "A.wav"
    audio(clip)
    data["samples"] = [
        {
            "id": "A",
            "reference_transcript": "spoken",
            "audio": "A.wav",
            key_name: hashlib.sha256(clip.read_bytes()).hexdigest(),
        }
    ]
    write(manifest, json.dumps(data))
    runner = get_benchmark_runner("asr", "commonvoice_en_smoke")
    assert runner.get_samples()[0].id == "A"
    info = list_available_benchmarks()["commonvoice_en_smoke"]
    assert info["available"] and Path(info["path"]) == manifest.parent
    clip.write_bytes(b"changed")
    assert not list_available_benchmarks()["commonvoice_en_smoke"]["available"]
    with pytest.raises(ValueError, match="SHA-256"):
        runner.get_samples()
    assert preview("asr", "commonvoice_en_smoke") == 1


def test_csv_optional_fields_and_digest_scope_follow_limit(staging, monkeypatch):
    data, manifest = _local_voice(staging, monkeypatch)
    data["meta"]["sample_count"] = 2
    clip_dir = staging / "commonvoice_en_smoke"
    for name in ("a.wav", "b.wav"):
        audio(clip_dir / name)
    hashes = {
        name: hashlib.sha256((clip_dir / f"{name}.wav").read_bytes()).hexdigest()
        for name in ("a", "b")
    }
    data["sample_source"].update(file="custom.csv", audio_sha256=hashes)
    write(manifest, json.dumps(data))
    write(
        manifest.parent / "custom.csv",
        "path,sentence,duration_s,accent,notes,slot_bucket,slot_feature\na.mp3,first\nb.mp3,second\n",
    )
    runner = get_benchmark_runner("asr", "commonvoice_en_smoke")
    assert len(runner.get_samples()) == 2
    (clip_dir / "b.wav").write_bytes(b"changed")
    assert runner.get_samples(1)[0].metadata["duration_s"] is None
    assert preview("asr", "commonvoice_en_smoke", "--limit", "1") == 0
    with pytest.raises(ValueError, match="SHA-256"):
        runner.get_samples()


def test_librispeech_preview_compatibility(staging, capsys):
    from transcription.benchmark.inputs import preview_librispeech

    preview_librispeech("test-clean", 1)
    assert "test-clean" in capsys.readouterr().out
    with pytest.raises(ValueError):
        preview_librispeech("test-clean", -1)
