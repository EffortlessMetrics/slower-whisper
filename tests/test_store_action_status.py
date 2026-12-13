"""Stable action IDs, status changes and completion times across store clients."""

import json
from datetime import datetime

import pytest

from transcription import cli
from transcription.models import Segment, Transcript
from transcription.store import ActionStatus, ConversationStore


@pytest.fixture
def database(tmp_path):
    path = tmp_path / "actions.db"
    actions = [{"text": f"call {n}", "segment_ids": [3]} for n in range(1, 11)]
    with ConversationStore(path) as store:
        store.ingest_transcript(
            Transcript(
                "calls.wav",
                "en",
                [Segment(3, 0, 1, "follow up")],
                annotations={"semantic": {"actions": actions}},
            )
        )
    return path


@pytest.mark.parametrize("value", ["1_0", " 1", "+1", "１", "1.0", "0", "", str(2**63), "9" * 30])
def test_bad_legacy_id_never_updates_a_different_row(database, value):
    with ConversationStore(database) as store:
        assert store.complete_action(value) is False
        assert len(store.get_action_items(status="open")) == 10


@pytest.mark.parametrize("value", [True, 1.0, "1", 2**63])
def test_typed_status_update_accepts_only_database_ids(database, value):
    with ConversationStore(database) as store:
        assert store.update_action_item_status(value, "completed") is False
        assert len(store.get_action_items(status="open")) == 10


@pytest.mark.parametrize("status", ["compeleted", "", "unknown", None, b"completed"])
def test_invalid_status_cannot_break_future_lists(database, status):
    with ConversationStore(database) as store:
        with pytest.raises(ValueError, match="status"):
            store.update_action_item_status(1, status)
        assert len(store.list_actions(ActionStatus.OPEN)) == 10


def test_cli_completion_is_idempotent_across_connections(database, capsys):
    args = ["store", "actions", "complete"]
    options = ["--store", str(database)]
    assert cli.main([*args, "1_0", *options]) == 1
    assert cli.main([*args, "10", *options]) == 0
    with ConversationStore(database) as store:
        (saved,) = store.get_action_items(status="completed")
        assert saved["action_id"] == 10
        (item,) = store.list_actions(ActionStatus.COMPLETED)
        assert item.completed_at == datetime.fromisoformat(saved["updated_at"])
        store._get_conn().execute(
            "UPDATE action_items SET updated_at='2020-03-02 11:12:13' WHERE id=10"
        )
    assert cli.main([*args, "10", *options]) == 0
    capsys.readouterr()
    listing = ["store", "actions", "list", "--format", "json", "--status"]
    assert cli.main([*listing, "completed", *options]) == 0
    (result,) = json.loads(capsys.readouterr().out)
    assert result["id"] == "10"
    assert result["completed_at"] == "2020-03-02T11:12:13"
    with ConversationStore(database) as store:
        assert store.update_action_item_status(10, ActionStatus.CANCELLED)
        assert not store.complete_action("11")
    assert cli.main([*listing, "cancelled", *options]) == 0
    (result,) = json.loads(capsys.readouterr().out)
    assert result["id"] == "10"
    assert result["completed_at"] is None


def test_repeat_does_not_rewrite_the_action_or_the_full_text_index(database):
    with ConversationStore(database) as store:
        assert store.complete_action(1)
        db = store._get_conn()
        changes = db.total_changes
        assert store.complete_action("1")
        assert db.total_changes == changes
        assert store.update_action_item_status(1, "open")
        assert len(store.list_actions(ActionStatus.OPEN)) == 10


def test_old_invalid_values_remain_visible_and_repairable(database, capsys):
    with ConversationStore(database) as store:
        db = store._get_conn()
        db.execute("UPDATE action_items SET status='done' WHERE id=1")
        db.execute("UPDATE action_items SET status=NULL WHERE id=2")
        db.execute("UPDATE action_items SET status='completed', updated_at='?' WHERE id=3")
        actions = store.list_actions()
        assert len(actions) == 10
        assert next(a for a in actions if a.id == "3").completed_at is None
        assert [a.id for a in store.list_actions(ActionStatus.UNKNOWN)] == ["2", "1"]
        assert [a["status"] for a in store.get_action_items(status="unknown")] == [None, "done"]
    args = ["store", "actions", "list", "--store", str(database), "--format", "json"]
    assert cli.main([*args, "--status", "unknown"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert {a["id"]: a["metadata"]["stored_status"] for a in rows} == {"1": "done", "2": None}
    assert {a["status"] for a in rows} == {"unknown"}
    with ConversationStore(database) as store:
        assert store.update_action_item_status(2, "open")
        assert store.complete_action("1")
        assert not store.list_actions(ActionStatus.UNKNOWN)
        assert len(store.list_actions(ActionStatus.COMPLETED)) == 2


@pytest.mark.parametrize("raw", [b"", b"completed", b"\x00\xff"])
def test_binary_status_keeps_the_whole_page_readable(database, capsys, raw):
    with ConversationStore(database) as store:
        store._get_conn().execute("UPDATE action_items SET status=? WHERE id=1", (raw,))
        (row,) = store.get_action_items(status="unknown")
        (item,) = store.list_actions(ActionStatus.UNKNOWN)
        assert row["status"] == item.metadata["stored_status"] == raw

    args = ["store", "actions", "list", "--store", str(database), "--format", "json"]
    assert cli.main(args) == 0
    page = json.loads(capsys.readouterr().out)
    assert len(page) == 10
    assert cli.main([*args, "--status", "unknown"]) == 0
    (unknown,) = json.loads(capsys.readouterr().out)
    assert unknown == next(action for action in page if action["id"] == "1")
    assert unknown["status"] == "unknown"
    assert unknown["metadata"]["stored_status"] == {"type": "blob", "hex": raw.hex()}
    assert item.to_dict() == unknown
    assert item.metadata["stored_status"] == raw
    with ConversationStore(database) as store:
        (saved,) = store.get_action_items(status="unknown")
        assert saved["status"] == raw
        assert store.complete_action("1")
        assert not store.list_actions(ActionStatus.UNKNOWN)


@pytest.mark.parametrize("timestamp", [None, "", "missing"])
def test_missing_dates_do_not_look_like_new_actions(database, timestamp):
    with ConversationStore(database) as store:
        store._get_conn().execute(
            "UPDATE action_items SET created_at=?, updated_at=?, status='completed' WHERE id=4",
            (timestamp, timestamp),
        )
        (item,) = store.list_actions(ActionStatus.COMPLETED)
        assert item.created_at is None
        assert item.completed_at is None
        assert item.to_dict()["created_at"] is None
        assert item.to_dict()["completed_at"] is None
        (raw,) = store.get_action_items(status="completed")
        assert raw["created_at"] == raw["updated_at"] == timestamp
        assert all(entry.created_at for entry in store.list_actions(ActionStatus.OPEN))
