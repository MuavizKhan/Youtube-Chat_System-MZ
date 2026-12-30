import json
import os
from pathlib import Path

import pytest

from scripts.phase14_3_storage_inventory import (
    _scan_root,
    build_inventory,
)


def test_inventory_reports_metadata_without_reading_file_contents(tmp_path):
    project = tmp_path / "project"
    (project / "data" / "browser_transcripts").mkdir(parents=True)
    secret = "TRANSCRIPT-CONTENT-SENTINEL"
    staged = project / "data" / "browser_transcripts" / "video-id.json"
    staged.write_text(secret, encoding="utf-8")
    dotenv = project / ".env"
    dotenv.write_text("GROQ_API_KEY=SECRET-KEY-SENTINEL", encoding="utf-8")

    before = staged.stat().st_mtime_ns
    inventory = build_inventory(project, environ={})
    serialized = json.dumps(inventory)

    browser_root = next(root for root in inventory["roots"] if root["name"] == "browser_transcripts")
    assert browser_root["state"] == "present"
    assert browser_root["file_count"] == 1
    assert browser_root["total_file_bytes"] == len(secret.encode("utf-8"))
    assert "video-id.json" in serialized
    assert secret not in serialized
    assert "SECRET-KEY-SENTINEL" not in serialized
    assert dotenv.exists()
    assert staged.stat().st_mtime_ns == before
    assert inventory["scan_policy"]["reads_file_contents"] is False
    assert inventory["scan_policy"]["mutates_filesystem"] is False


def test_inventory_deduplicates_default_index_and_chat_database(tmp_path):
    project = tmp_path / "project"
    database = project / "Backend" / "rag_system" / "index_jobs.sqlite3"
    database.parent.mkdir(parents=True)
    database.write_bytes(b"sqlite-placeholder")

    inventory = build_inventory(project, environ={})
    index_root = next(root for root in inventory["roots"] if root["name"] == "index_job_database")
    chat_root = next(root for root in inventory["roots"] if root["name"] == "chat_job_database")

    assert index_root["state"] == "present"
    assert chat_root["state"] == "shared_path"
    assert chat_root["shared_with"] == "index_job_database"
    assert index_root["total_file_bytes"] == len(b"sqlite-placeholder")


def test_inventory_uses_namespaced_index_database_without_moving_chat_database(tmp_path):
    project = tmp_path / "project"
    inventory = build_inventory(
        project,
        environ={"RAG_INDEX_NAMESPACE": "phase-test-01"},
    )
    index_root = next(root for root in inventory["roots"] if root["name"] == "index_job_database")
    chat_root = next(root for root in inventory["roots"] if root["name"] == "chat_job_database")

    assert index_root["path"] == "Backend/rag_system/index_jobs_phase-test-01.sqlite3"
    assert chat_root["path"] == "Backend/rag_system/index_jobs.sqlite3"


def test_inventory_does_not_scan_configured_paths_outside_project(tmp_path):
    project = tmp_path / "project"
    external = tmp_path / "private" / "jobs.sqlite3"
    external.parent.mkdir()
    external.write_text("must not be read", encoding="utf-8")

    inventory = build_inventory(
        project,
        environ={"INDEX_JOB_DB_PATH": str(external)},
    )
    index_root = next(root for root in inventory["roots"] if root["name"] == "index_job_database")

    assert index_root["state"] == "external_path_not_scanned"
    assert str(external) not in json.dumps(inventory)
    assert external.read_text(encoding="utf-8") == "must not be read"


def test_scan_root_does_not_follow_symlinks(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    target = tmp_path / "target"
    target.mkdir()
    (target / "outside.txt").write_text("outside", encoding="utf-8")
    link = root / "linked"
    try:
        link.symlink_to(target, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("Symlink creation is unavailable in this environment.")

    result = _scan_root(tmp_path, "root", root)
    assert result["symlink_or_reparse_count"] == 1
    assert result["file_count"] == 0
    assert result["directory_count"] == 0
    assert result["entries"][0]["kind"] == "symlink_or_reparse"


def test_scan_root_truncates_at_configured_entry_limit(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    for index in range(5):
        (root / f"{index}.txt").write_text("x", encoding="utf-8")

    result = _scan_root(tmp_path, "root", root, max_entries=2)
    assert result["truncated"] is True
    assert result["entry_count"] == 2


def test_inventory_reports_sqlite_wal_and_shm_sidecars(tmp_path):
    project = tmp_path / "project"
    database = project / "Backend" / "rag_system" / "index_jobs.sqlite3"
    database.parent.mkdir(parents=True)
    database.write_bytes(b"main")
    Path(f"{database}-wal").write_bytes(b"wal")
    Path(f"{database}-shm").write_bytes(b"shm")

    inventory = build_inventory(project, environ={})
    roots = {root["name"]: root for root in inventory["roots"]}

    assert roots["index_job_database"]["state"] == "present"
    assert roots["index_job_database_wal"]["state"] == "present"
    assert roots["index_job_database_shm"]["state"] == "present"
    assert roots["index_job_database_wal"]["total_file_bytes"] == 3
    assert roots["index_job_database_shm"]["total_file_bytes"] == 3
    assert roots["chat_job_database_wal"]["state"] == "shared_path"



def test_scan_root_refuses_a_symlinked_parent_directory(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "private.txt").write_text("outside", encoding="utf-8")
    linked_parent = project / "data"
    try:
        linked_parent.symlink_to(outside, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("Symlink creation is unavailable in this environment.")

    result = _scan_root(
        project,
        "data/browser_transcripts",
        linked_parent / "browser_transcripts",
    )
    assert result["state"] == "skipped_reparse_or_symlink"
    assert result["file_count"] == 0
    assert result["entries"] == []


def test_scan_root_enumerates_incrementally_until_entry_limit(tmp_path, monkeypatch):
    root = tmp_path / "root"
    root.mkdir()
    paths = []
    for index in range(5):
        path = root / f"{index}.txt"
        path.write_text("x", encoding="utf-8")
        paths.append(path)

    original_scandir = os.scandir
    yielded = []

    class BoundedScanner:
        def __init__(self, entries):
            self.entries = entries

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            self.entries.close()
            return False

        def __iter__(self):
            return self

        def __next__(self):
            if len(yielded) >= 3:
                raise AssertionError("inventory enumerated beyond the entry cap")
            entry = next(self.entries)
            yielded.append(entry.name)
            return entry

    def tracked_scandir(path):
        return BoundedScanner(original_scandir(path))

    monkeypatch.setattr("scripts.phase14_3_storage_inventory.os.scandir", tracked_scandir)
    result = _scan_root(tmp_path, "root", root, max_entries=2)

    assert result["truncated"] is True
    assert result["entry_count"] == 2
    assert len(yielded) == 3
