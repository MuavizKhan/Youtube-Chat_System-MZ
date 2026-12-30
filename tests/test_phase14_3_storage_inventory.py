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
    Path(f"{database}-journal").write_bytes(b"journal")

    inventory = build_inventory(project, environ={})
    roots = {root["name"]: root for root in inventory["roots"]}

    assert roots["index_job_database"]["state"] == "present"
    assert roots["index_job_database_wal"]["state"] == "present"
    assert roots["index_job_database_shm"]["state"] == "present"
    assert roots["index_job_database_wal"]["total_file_bytes"] == 3
    assert roots["index_job_database_shm"]["total_file_bytes"] == 3
    assert roots["index_job_database_journal"]["state"] == "present"
    assert roots["chat_job_database_wal"]["state"] == "shared_path"
    assert roots["chat_job_database_journal"]["state"] == "shared_path"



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


def _create_phase14_3_sqlite_fixture(database: Path, *, now: float = 1_900_000_000.0):
    import sqlite3

    database.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(database)
    connection.executescript(
        """
        CREATE TABLE index_jobs (
            video_id TEXT PRIMARY KEY,
            job_id TEXT NOT NULL,
            status TEXT NOT NULL,
            action TEXT NOT NULL,
            languages_json TEXT,
            attempt INTEGER NOT NULL,
            error TEXT,
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL,
            lease_until REAL NOT NULL,
            worker_id TEXT,
            browser_transcript_fingerprint TEXT
        );
        CREATE TABLE chat_jobs (
            job_id TEXT PRIMARY KEY,
            fingerprint TEXT NOT NULL,
            video_id TEXT NOT NULL,
            question TEXT NOT NULL,
            conversation_history_json TEXT NOT NULL,
            status TEXT NOT NULL,
            result_json TEXT,
            error_code TEXT,
            error_message TEXT,
            retry_after_seconds INTEGER,
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL,
            lease_until REAL NOT NULL,
            worker_id TEXT,
            attempt INTEGER NOT NULL
        );
        CREATE TABLE groq_token_reservations (
            reservation_id TEXT PRIMARY KEY,
            model TEXT NOT NULL,
            created_at REAL NOT NULL,
            reserved_tokens INTEGER NOT NULL,
            completed_at REAL,
            lease_until REAL NOT NULL
        );
        CREATE TABLE groq_token_quota_state (
            model TEXT PRIMARY KEY,
            limit_tokens INTEGER NOT NULL,
            remaining_tokens INTEGER NOT NULL,
            observed_at REAL NOT NULL,
            reset_at REAL
        );
        CREATE TABLE answer_feedback (
            feedback_id TEXT PRIMARY KEY,
            question TEXT,
            answer TEXT,
            comment TEXT,
            context_shared INTEGER NOT NULL
        );
        """
    )
    connection.execute(
        "INSERT INTO index_jobs VALUES (?, ?, ?, ?, NULL, 0, NULL, ?, ?, ?, ?, ?)",
        ("abcdefghijk", "index-live", "building", "create", now, now, now + 60, "worker-a", "a" * 64),
    )
    connection.execute(
        "INSERT INTO index_jobs VALUES (?, ?, ?, ?, NULL, 0, NULL, ?, ?, 0, NULL, ?)",
        ("lmnopqrstuv", "index-queued", "queued", "create", now, now, "b" * 64),
    )
    connection.execute(
        "INSERT INTO index_jobs VALUES (?, ?, ?, ?, NULL, 0, NULL, ?, ?, 0, NULL, NULL)",
        ("wxyzABC1234", "index-ready", "ready", "create", now, now),
    )
    connection.execute(
        "INSERT INTO index_jobs VALUES (?, ?, ?, ?, NULL, 1, NULL, ?, ?, ?, ?, ?)",
        ("123456789ab", "index-expired", "building", "rebuild", now, now, now - 10, "dead-worker", "c" * 64),
    )
    connection.execute(
        "INSERT INTO chat_jobs VALUES (?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL, ?, ?, ?, ?, ?)",
        ("chat-live", "fingerprint", "abcdefghijk", "QUESTION-SECRET-SENTINEL",
         '[{"role":"user","content":"HISTORY-SECRET-SENTINEL"}]',
         "running", "ANSWER-SECRET-SENTINEL", now, now, now + 30, "worker-chat", 1),
    )
    connection.execute(
        "INSERT INTO groq_token_reservations VALUES (?, ?, ?, ?, NULL, ?)",
        ("reservation-live", "private-model-name", now, 123, now + 45),
    )
    connection.execute(
        "INSERT INTO groq_token_quota_state VALUES (?, ?, ?, ?, ?)",
        ("private-model-name", 8000, 7000, now, now + 60),
    )
    connection.execute(
        "INSERT INTO answer_feedback VALUES (?, ?, ?, ?, ?)",
        ("feedback-1", "FEEDBACK-QUESTION-SENTINEL", "FEEDBACK-ANSWER-SENTINEL",
         "FEEDBACK-COMMENT-SENTINEL", 1),
    )
    connection.commit()
    connection.close()


def test_sqlite_inspection_is_opt_in_and_default_inventory_never_connects(tmp_path, monkeypatch):
    from scripts import phase14_3_storage_inventory as inventory_module

    project = tmp_path / "project"
    database = project / "Backend" / "rag_system" / "index_jobs.sqlite3"
    _create_phase14_3_sqlite_fixture(database)

    def forbidden_connect(*_args, **_kwargs):
        raise AssertionError("default metadata inventory must not open SQLite")

    monkeypatch.setattr(inventory_module.sqlite3, "connect", forbidden_connect)
    inventory = build_inventory(project, environ={})
    assert inventory["scan_policy"]["opens_sqlite_databases"] is False
    assert inventory["scan_policy"]["mutates_filesystem"] is False
    assert "sqlite_inspection" not in next(
        root for root in inventory["roots"] if root["name"] == "index_job_database"
    )


def test_readonly_sqlite_summary_uses_only_safe_aggregates_without_mutation(tmp_path):
    project = tmp_path / "project"
    database = project / "Backend" / "rag_system" / "index_jobs.sqlite3"
    _create_phase14_3_sqlite_fixture(database)
    before = (database.stat().st_size, database.stat().st_mtime_ns, database.stat().st_ctime_ns)

    inventory = build_inventory(
        project,
        environ={},
        inspect_sqlite=True,
        now_epoch=1_900_000_000.0,
    )
    serialized = json.dumps(inventory)
    index_root = next(root for root in inventory["roots"] if root["name"] == "index_job_database")
    chat_root = next(root for root in inventory["roots"] if root["name"] == "chat_job_database")
    inspection = index_root["sqlite_inspection"]

    assert inspection["state"] == "readable"
    assert inspection["snapshot_mode"] == "sqlite_immutable_read_only"
    assert inspection["tables"]["index_jobs"]["row_count"] == 4
    # Expired-but-not-yet-recovered building rows remain active/protected.
    assert inspection["tables"]["index_jobs"]["active_job_count"] == 3
    assert inspection["tables"]["index_jobs"]["live_lease_count"] == 1
    assert inspection["tables"]["index_jobs"]["expired_lease_count"] == 1
    assert inspection["tables"]["index_jobs"]["active_browser_transcript_job_count"] == 3
    assert inspection["tables"]["chat_jobs"]["active_job_count"] == 1
    assert inspection["tables"]["chat_jobs"]["live_lease_count"] == 1
    assert inspection["tables"]["groq_token_reservations"]["live_reservation_count"] == 1
    assert inspection["tables"]["groq_token_quota_state"]["model_state_count"] == 1
    assert inspection["tables"]["answer_feedback"]["context_shared_row_count"] == 1
    assert chat_root["state"] == "shared_path"
    assert chat_root["sqlite_inspection"]["state"] == "readable"
    for sentinel in (
        "QUESTION-SECRET-SENTINEL",
        "HISTORY-SECRET-SENTINEL",
        "ANSWER-SECRET-SENTINEL",
        "FEEDBACK-QUESTION-SENTINEL",
        "FEEDBACK-ANSWER-SENTINEL",
        "FEEDBACK-COMMENT-SENTINEL",
        "private-model-name",
    ):
        assert sentinel not in serialized
    after = (database.stat().st_size, database.stat().st_mtime_ns, database.stat().st_ctime_ns)
    assert before == after
    assert not Path(f"{database}-wal").exists()
    assert not Path(f"{database}-journal").exists()
    assert inventory["scan_policy"]["opens_sqlite_databases"] is True
    assert inventory["scan_policy"]["reads_user_content_columns"] is False
    assert inventory["scan_policy"]["mutates_filesystem"] is False


def test_sqlite_inspection_skips_database_with_wal_or_rollback_journal(tmp_path, monkeypatch):
    from scripts import phase14_3_storage_inventory as inventory_module

    project = tmp_path / "project"
    database = project / "Backend" / "rag_system" / "index_jobs.sqlite3"
    _create_phase14_3_sqlite_fixture(database)
    Path(f"{database}-wal").write_bytes(b"active wal placeholder")

    def forbidden_connect(*_args, **_kwargs):
        raise AssertionError("WAL-backed database must be skipped before SQLite open")

    monkeypatch.setattr(inventory_module.sqlite3, "connect", forbidden_connect)
    inventory = build_inventory(project, environ={}, inspect_sqlite=True)
    index_root = next(root for root in inventory["roots"] if root["name"] == "index_job_database")
    assert index_root["sqlite_inspection"]["state"] == "skipped_uncheckpointed_or_unsafe_sidecar"
    assert index_root["sqlite_inspection"]["wal_sidecar"] == "present"
    assert index_root["sqlite_inspection"]["shm_sidecar"] == "missing"


def test_sqlite_inspection_does_not_open_external_configured_database(tmp_path, monkeypatch):
    from scripts import phase14_3_storage_inventory as inventory_module

    project = tmp_path / "project"
    external = tmp_path / "private" / "jobs.sqlite3"
    external.parent.mkdir(parents=True)
    _create_phase14_3_sqlite_fixture(external)

    def forbidden_connect(*_args, **_kwargs):
        raise AssertionError("external configured database must not be opened")

    monkeypatch.setattr(inventory_module.sqlite3, "connect", forbidden_connect)
    inventory = build_inventory(
        project,
        environ={"INDEX_JOB_DB_PATH": str(external)},
        inspect_sqlite=True,
    )
    index_root = next(root for root in inventory["roots"] if root["name"] == "index_job_database")
    assert index_root["state"] == "external_path_not_scanned"
    assert index_root["sqlite_inspection"]["state"] == "external_path_not_scanned"
    assert str(external) not in json.dumps(inventory)


def test_sqlite_inspection_correlates_active_browser_jobs_with_stage_and_backup_counts(tmp_path):
    project = tmp_path / "project"
    database = project / "Backend" / "rag_system" / "index_jobs.sqlite3"
    _create_phase14_3_sqlite_fixture(database)
    staging = project / "data" / "browser_transcripts"
    staging.mkdir(parents=True)
    (staging / "abcdefghijk.json").write_text("not-read", encoding="utf-8")
    backup = staging / ".phase14-2-restore" / "phase-test" / "lmnopqrstuv.json"
    backup.parent.mkdir(parents=True)
    backup.write_text("also-not-read", encoding="utf-8")

    inventory = build_inventory(
        project,
        environ={},
        inspect_sqlite=True,
        now_epoch=1_900_000_000.0,
    )
    index_root = next(root for root in inventory["roots"] if root["name"] == "index_job_database")
    correlation = index_root["active_browser_job_correlation"]
    assert correlation["state"] == "complete"
    assert correlation["active_browser_index_job_count"] == 3
    assert correlation["matching_staged_transcript_count"] == 1
    assert correlation["matching_recovery_backup_count"] == 1
    assert correlation["matching_any_stage_or_backup_count"] == 2
    assert correlation["missing_stage_or_backup_count"] == 1


def test_sqlite_inspection_reports_schema_mismatch_without_reading_rows(tmp_path):
    import sqlite3

    project = tmp_path / "project"
    database = project / "Backend" / "rag_system" / "index_jobs.sqlite3"
    database.parent.mkdir(parents=True)
    connection = sqlite3.connect(database)
    connection.execute("CREATE TABLE index_jobs (status TEXT, question TEXT)")
    connection.commit()
    connection.close()

    inventory = build_inventory(project, environ={}, inspect_sqlite=True)
    index_root = next(root for root in inventory["roots"] if root["name"] == "index_job_database")
    assert index_root["sqlite_inspection"]["state"] == "readable_with_schema_mismatch"
    assert index_root["sqlite_inspection"]["tables"]["index_jobs"]["state"] == "schema_mismatch"
    assert "question" not in json.dumps(index_root["sqlite_inspection"])


def test_sqlite_inspection_marks_missing_stage_count_unknown_when_filesystem_scan_truncated(tmp_path):
    project = tmp_path / "project"
    database = project / "Backend" / "rag_system" / "index_jobs.sqlite3"
    _create_phase14_3_sqlite_fixture(database)
    staging = project / "data" / "browser_transcripts"
    staging.mkdir(parents=True)
    (staging / "abcdefghijk.json").write_text("not-read", encoding="utf-8")
    (staging / "lmnopqrstuv.json").write_text("not-read", encoding="utf-8")

    inventory = build_inventory(
        project,
        environ={},
        inspect_sqlite=True,
        max_entries_per_root=1,
        now_epoch=1_900_000_000.0,
    )
    index_root = next(root for root in inventory["roots"] if root["name"] == "index_job_database")
    correlation = index_root["active_browser_job_correlation"]
    assert correlation["state"] == "incomplete"
    assert correlation["missing_stage_or_backup_count"] is None
    assert correlation["filesystem_scan_truncated"] is True



def test_active_browser_job_correlation_is_incomplete_when_a_stage_entry_is_a_symlink(tmp_path):
    project = tmp_path / "project"
    database = project / "Backend" / "rag_system" / "index_jobs.sqlite3"
    _create_phase14_3_sqlite_fixture(database)
    staging = project / "data" / "browser_transcripts"
    staging.mkdir(parents=True)
    (staging / "abcdefghijk.json").write_text("not-read", encoding="utf-8")
    outside = project / "outside"
    outside.mkdir()
    target = outside / "payload.json"
    target.write_text("not-read", encoding="utf-8")
    link = staging / "123456789ab.json"
    try:
        link.symlink_to(target)
    except (OSError, NotImplementedError):
        pytest.skip("Symlink creation is unavailable in this environment.")

    inventory = build_inventory(
        project,
        environ={},
        inspect_sqlite=True,
        now_epoch=1_900_000_000.0,
    )
    index_root = next(root for root in inventory["roots"] if root["name"] == "index_job_database")
    correlation = index_root["active_browser_job_correlation"]
    assert correlation["state"] == "incomplete"
    assert correlation["filesystem_skipped_link_count"] == 1
    assert correlation["missing_stage_or_backup_count"] is None



def test_sqlite_inspection_skips_database_with_shm_sidecar(tmp_path, monkeypatch):
    from scripts import phase14_3_storage_inventory as inventory_module

    project = tmp_path / "project"
    database = project / "Backend" / "rag_system" / "index_jobs.sqlite3"
    _create_phase14_3_sqlite_fixture(database)
    Path(f"{database}-shm").write_bytes(b"stale or active shm placeholder")

    def forbidden_connect(*_args, **_kwargs):
        raise AssertionError("SHM-backed database must be skipped before SQLite open")

    monkeypatch.setattr(inventory_module.sqlite3, "connect", forbidden_connect)
    inventory = build_inventory(project, environ={}, inspect_sqlite=True)
    index_root = next(root for root in inventory["roots"] if root["name"] == "index_job_database")
    assert index_root["sqlite_inspection"]["state"] == "skipped_uncheckpointed_or_unsafe_sidecar"
    assert index_root["sqlite_inspection"]["wal_sidecar"] == "missing"
    assert index_root["sqlite_inspection"]["shm_sidecar"] == "present"

