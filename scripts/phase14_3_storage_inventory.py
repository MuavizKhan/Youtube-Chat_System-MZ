"""Read-only inventory of known local YouTube Chat System data roots.

Default mode reports filesystem metadata only and does not open SQLite.
Optional --inspect-sqlite mode reads allowlisted aggregate state from immutable
read-only SQLite snapshots, skipping uncheckpointed or unsafe sidecars. Neither
mode follows symlinks/reparse points or mutates the filesystem.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import stat
import sqlite3
import sys
import time
from typing import Any, Mapping


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCHEMA_VERSION = "1.0.0"
DEFAULT_MAX_ENTRIES_PER_ROOT = 20_000
NAMESPACE_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


def _is_reparse_or_symlink(metadata: os.stat_result) -> bool:
    """Detect POSIX symlinks and Windows reparse points without following them."""
    if stat.S_ISLNK(metadata.st_mode):
        return True
    attributes = getattr(metadata, "st_file_attributes", 0)
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    return bool(attributes & reparse_flag)


def _has_reparse_or_symlink_component(project_root: Path, candidate: Path) -> bool:
    """Return True if the root or any path component is a symlink/reparse point.

    Checking only the final path with lstat is insufficient: an intermediate
    directory symlink would otherwise redirect the scan outside the project.
    Missing components are not followed; filesystem errors fail closed.
    """
    root = Path(os.path.abspath(project_root))
    path = Path(os.path.abspath(candidate))
    try:
        relative = path.relative_to(root)
    except ValueError:
        return True

    components = [root]
    current = root
    for part in relative.parts:
        current = current / part
        components.append(current)

    # Walk from project root to the target, checking each existing component
    # without following the final component of that lstat call.
    for probe in components:
        try:
            metadata = probe.lstat()
        except FileNotFoundError:
            return False
        except OSError:
            return True
        if _is_reparse_or_symlink(metadata):
            return True
    return False


def _path_within_project(project_root: Path, candidate: Path) -> Path | None:
    """Return a project-relative candidate, or None if it escapes the project."""
    root = Path(os.path.abspath(project_root))
    path = candidate if candidate.is_absolute() else root / candidate
    path = Path(os.path.abspath(path))
    try:
        return path.relative_to(root)
    except ValueError:
        return None


def _configured_path(
    project_root: Path,
    value: str | None,
    default_relative: str,
) -> tuple[Path, str]:
    """Resolve an environment override without exposing external absolute paths."""
    if value and value.strip():
        raw = Path(value.strip()).expanduser()
        display = _path_within_project(project_root, raw)
        if display is None:
            return raw, "external"
        return project_root / display, "environment"
    return project_root / default_relative, "default"


def _known_roots(
    project_root: Path,
    environ: Mapping[str, str],
) -> list[dict[str, Any]]:
    """Describe only known application data roots; never scan arbitrary paths."""
    namespace = str(environ.get("RAG_INDEX_NAMESPACE", "")).strip()
    if namespace and not NAMESPACE_PATTERN.fullmatch(namespace):
        namespace = ""

    index_default = (
        f"Backend/rag_system/index_jobs_{namespace}.sqlite3"
        if namespace
        else "Backend/rag_system/index_jobs.sqlite3"
    )
    index_path, index_source = _configured_path(
        project_root,
        environ.get("INDEX_JOB_DB_PATH"),
        index_default,
    )
    chat_path, chat_source = _configured_path(
        project_root,
        environ.get("CHAT_JOB_DB_PATH"),
        "Backend/rag_system/index_jobs.sqlite3",
    )
    quota_path, quota_source = _configured_path(
        project_root,
        environ.get("GROQ_QUOTA_DB_PATH"),
        "data/groq_token_quota.sqlite3",
    )
    feedback_path, feedback_source = _configured_path(
        project_root,
        environ.get("RAG_FEEDBACK_DB_PATH"),
        "data/feedback.sqlite3",
    )

    roots = [
        {
            "name": "browser_transcripts",
            "path": project_root / "data" / "browser_transcripts",
            "source": "application_default",
            "classification": "transcript_content_and_recovery_backups",
        },
        {
            "name": "vector_stores",
            "path": project_root / "Backend" / "rag_system" / "vector_stores",
            "source": "application_default",
            "classification": "derived_index_and_document_content",
        },
        {
            "name": "index_job_database",
            "path": index_path,
            "source": index_source,
            "classification": "durable_job_metadata",
        },
        {
            "name": "chat_job_database",
            "path": chat_path,
            "source": chat_source,
            "classification": "user_questions_history_and_results",
        },
        {
            "name": "provider_quota_database",
            "path": quota_path,
            "source": quota_source,
            "classification": "provider_quota_operational_metadata",
        },
        {
            "name": "feedback_database",
            "path": feedback_path,
            "source": feedback_source,
            "classification": "user_feedback_and_opt_in_context",
        },
        {
            "name": "evaluation_data",
            "path": project_root / "evaluation_data",
            "source": "repository_default",
            "classification": "benchmark_manifests_and_annotations",
        },
        {
            "name": "evaluation_reports",
            "path": project_root / "evaluation_reports",
            "source": "repository_default",
            "classification": "acceptance_and_diagnostic_reports",
        },
        {
            "name": "dotenv_file",
            "path": project_root / ".env",
            "source": "repository_default",
            "classification": "secret_configuration_metadata_only",
        },
        {
            "name": "dotenv_example",
            "path": project_root / ".env.example",
            "source": "repository_default",
            "classification": "non_secret_configuration_template",
        },
    ]

    # SQLite WAL/SHM sidecars are separate files and must be inventoried without
    # opening or checkpointing the database. Preserve the logical DB grouping.
    database_roots = [
        root for root in roots
        if root["name"] in {
            "index_job_database",
            "chat_job_database",
            "provider_quota_database",
            "feedback_database",
        }
    ]
    for database_root in database_roots:
        for suffix, label in (("-wal", "wal"), ("-shm", "shm"), ("-journal", "journal")):
            roots.append(
                {
                    "name": f'{database_root["name"]}_{label}',
                    "path": Path(f'{database_root["path"]}{suffix}'),
                    "source": database_root["source"],
                    "classification": "sqlite_write_ahead_log_sidecar",
                }
            )

    for root in roots:
        # Keep the displayed path repository-relative. External overrides are
        # not scanned, and their absolute paths are never emitted.
        relative = _path_within_project(project_root, Path(root["path"]))
        if relative is None:
            root["display_path"] = "<external-path-not-scanned>"
            root["external"] = True
        else:
            root["display_path"] = relative.as_posix()
            root["external"] = False
        root.pop("path")
    return roots


def _scan_root(
    project_root: Path,
    display_path: str,
    absolute_path: Path,
    *,
    max_entries: int = DEFAULT_MAX_ENTRIES_PER_ROOT,
) -> dict[str, Any]:
    """Summarize one allowlisted root without reading bytes or following links."""
    result: dict[str, Any] = {
        "path": display_path,
        "state": "missing",
        "entry_count": 0,
        "file_count": 0,
        "directory_count": 0,
        "symlink_or_reparse_count": 0,
        "total_file_bytes": 0,
        "oldest_file_mtime_utc": None,
        "newest_file_mtime_utc": None,
        "truncated": False,
        "entries": [],
        "warnings": [],
    }

    if _has_reparse_or_symlink_component(project_root, absolute_path):
        result["state"] = "skipped_reparse_or_symlink"
        result["symlink_or_reparse_count"] = 1
        return result

    try:
        root_metadata = absolute_path.lstat()
    except FileNotFoundError:
        return result
    except OSError as error:
        result["state"] = "inaccessible"
        result["warnings"].append({"path": display_path, "error_type": type(error).__name__})
        return result

    if _is_reparse_or_symlink(root_metadata):
        result["state"] = "skipped_reparse_or_symlink"
        result["symlink_or_reparse_count"] = 1
        return result

    result["state"] = "present"
    files_mtime: list[float] = []
    entries_seen = 0

    def append_entry(relative: Path, metadata: os.stat_result, kind: str) -> None:
        result["entries"].append(
            {
                "path": relative.as_posix(),
                "kind": kind,
                "size_bytes": int(metadata.st_size) if kind == "file" else 0,
                "mtime_utc": datetime.fromtimestamp(
                    metadata.st_mtime, tz=timezone.utc
                ).isoformat(),
            }
        )

    if stat.S_ISREG(root_metadata.st_mode):
        result["entry_count"] = 1
        result["file_count"] = 1
        result["total_file_bytes"] = int(root_metadata.st_size)
        files_mtime.append(root_metadata.st_mtime)
        append_entry(Path(display_path), root_metadata, "file")
    elif not stat.S_ISDIR(root_metadata.st_mode):
        result["state"] = "unsupported_root_type"
        return result
    else:
        pending = [(absolute_path, Path(display_path), 0)]
        while pending:
            directory, display_directory, depth = pending.pop()
            if _has_reparse_or_symlink_component(project_root, directory):
                # The path or one of its parents changed to a reparse point
                # after discovery. Do not open or enumerate it.
                result["symlink_or_reparse_count"] += 1
                result["entry_count"] += 1
                result["warnings"].append(
                    {
                        "path": display_directory.as_posix(),
                        "error_type": "reparse_or_symlink_ancestor",
                    }
                )
                continue

            try:
                with os.scandir(directory) as iterator:
                    for child in iterator:
                        if entries_seen >= max_entries:
                            result["truncated"] = True
                            pending.clear()
                            break

                        entries_seen += 1
                        relative = display_directory / child.name
                        try:
                            metadata = child.stat(follow_symlinks=False)
                        except OSError as error:
                            result["warnings"].append(
                                {"path": relative.as_posix(), "error_type": type(error).__name__}
                            )
                            continue

                        if _is_reparse_or_symlink(metadata):
                            result["symlink_or_reparse_count"] += 1
                            append_entry(relative, metadata, "symlink_or_reparse")
                            result["entry_count"] += 1
                            continue

                        if stat.S_ISDIR(metadata.st_mode):
                            result["directory_count"] += 1
                            result["entry_count"] += 1
                            append_entry(relative, metadata, "directory")
                            if depth < 32:
                                pending.append((Path(child.path), relative, depth + 1))
                            else:
                                result["warnings"].append(
                                    {"path": relative.as_posix(), "error_type": "max_depth_reached"}
                                )
                            continue

                        if stat.S_ISREG(metadata.st_mode):
                            result["file_count"] += 1
                            result["entry_count"] += 1
                            result["total_file_bytes"] += int(metadata.st_size)
                            files_mtime.append(metadata.st_mtime)
                            append_entry(relative, metadata, "file")
            except OSError as error:
                result["warnings"].append(
                    {
                        "path": display_directory.as_posix(),
                        "error_type": type(error).__name__,
                    }
                )
                continue

    if files_mtime:
        result["oldest_file_mtime_utc"] = datetime.fromtimestamp(
            min(files_mtime), tz=timezone.utc
        ).isoformat()
        result["newest_file_mtime_utc"] = datetime.fromtimestamp(
            max(files_mtime), tz=timezone.utc
        ).isoformat()
    return result




_DATABASE_ROOT_NAMES = {
    "index_job_database",
    "chat_job_database",
    "provider_quota_database",
    "feedback_database",
}
_SAFE_JOB_STATUSES = {
    "queued", "building", "running", "ready", "completed",
    "failed", "stale", "invalid", "cancelled",
}
_VIDEO_ID_FILENAME = re.compile(r"^([A-Za-z0-9_-]{11})\.json$")


def _stat_signature(path: Path) -> tuple[int, int, int, int, int] | None:
    """Return a stable metadata signature without following the final path."""
    try:
        metadata = path.lstat()
    except (FileNotFoundError, OSError):
        return None
    if _is_reparse_or_symlink(metadata) or not stat.S_ISREG(metadata.st_mode):
        return None
    return (
        int(getattr(metadata, "st_dev", 0)),
        int(getattr(metadata, "st_ino", 0)),
        int(metadata.st_size),
        int(metadata.st_mtime_ns),
        int(metadata.st_ctime_ns),
    )


def _sidecar_state(database_path: Path, suffix: str) -> str:
    """Inspect a SQLite sidecar without following links or opening it."""
    sidecar = Path(f"{database_path}{suffix}")
    try:
        metadata = sidecar.lstat()
    except FileNotFoundError:
        return "missing"
    except OSError:
        return "inaccessible"
    if _is_reparse_or_symlink(metadata):
        return "unsafe_link"
    return "present" if stat.S_ISREG(metadata.st_mode) else "unsupported_type"


def _safe_status_counts(connection: sqlite3.Connection, table: str) -> dict[str, int]:
    """Aggregate only a fixed status column; never select job payload columns."""
    counts: dict[str, int] = {}
    for raw_status, count in connection.execute(
        f"SELECT status, COUNT(*) FROM {table} GROUP BY status"
    ).fetchall():
        status = raw_status if raw_status in _SAFE_JOB_STATUSES else "other"
        counts[status] = counts.get(status, 0) + int(count)
    return dict(sorted(counts.items()))


def _inspect_sqlite_database(
    project_root: Path,
    database_path: Path,
    *,
    now_epoch: float,
) -> tuple[dict[str, Any], set[str]]:
    """Summarize safe SQLite state from a stable, immutable, read-only snapshot.

    Databases with a WAL or rollback journal are skipped. The immutable URI
    prevents SQLite from taking locks or creating/updating sidecars; the
    before/after signatures reject a snapshot if the main file changes.
    No question, answer, transcript, comment, error payload or credential
    columns are selected.
    """
    empty_refs: set[str] = set()
    if _has_reparse_or_symlink_component(project_root, database_path):
        return {"state": "skipped_reparse_or_symlink"}, empty_refs

    before = _stat_signature(database_path)
    if before is None:
        try:
            database_path.lstat()
        except FileNotFoundError:
            return {"state": "missing"}, empty_refs
        except OSError:
            return {"state": "inaccessible"}, empty_refs
        return {"state": "unsupported_file_type"}, empty_refs

    wal_state = _sidecar_state(database_path, "-wal")
    shm_state = _sidecar_state(database_path, "-shm")
    journal_state = _sidecar_state(database_path, "-journal")
    if (
        wal_state != "missing"
        or shm_state != "missing"
        or journal_state != "missing"
    ):
        return {
            "state": "skipped_uncheckpointed_or_unsafe_sidecar",
            "wal_sidecar": wal_state,
            "shm_sidecar": shm_state,
            "rollback_journal": journal_state,
        }, empty_refs

    uri = f"{database_path.as_uri()}?mode=ro&immutable=1"
    connection: sqlite3.Connection | None = None
    tables: dict[str, Any] = {}
    active_browser_video_ids: set[str] = set()
    try:
        connection = sqlite3.connect(uri, uri=True, timeout=0.25)
        connection.execute("PRAGMA query_only = ON")
        known_tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }

        def table_columns(table_name: str) -> set[str]:
            return {
                row[1]
                for row in connection.execute(
                    f"PRAGMA table_info({table_name})"
                ).fetchall()
            }

        if "index_jobs" not in known_tables:
            tables["index_jobs"] = {"state": "not_initialized"}
        else:
            required = {
                "status", "lease_until", "video_id",
                "browser_transcript_fingerprint",
            }
            columns = table_columns("index_jobs")
            missing = sorted(required - columns)
            if missing:
                tables["index_jobs"] = {
                    "state": "schema_mismatch",
                    "missing_columns": missing,
                }
            else:
                status_counts = _safe_status_counts(connection, "index_jobs")
                active_count = status_counts.get("queued", 0) + status_counts.get("building", 0)
                live_leases = int(connection.execute(
                    "SELECT COUNT(*) FROM index_jobs "
                    "WHERE status = 'building' AND lease_until > ?",
                    (now_epoch,),
                ).fetchone()[0])
                expired_leases = int(connection.execute(
                    "SELECT COUNT(*) FROM index_jobs "
                    "WHERE status = 'building' AND lease_until > 0 AND lease_until <= ?",
                    (now_epoch,),
                ).fetchone()[0])
                reference_rows = connection.execute(
                    "SELECT DISTINCT video_id FROM index_jobs "
                    "WHERE status IN ('queued', 'building') "
                    "AND browser_transcript_fingerprint IS NOT NULL "
                    "AND video_id IS NOT NULL"
                ).fetchall()
                active_browser_video_ids = {
                    str(row[0])
                    for row in reference_rows
                    if isinstance(row[0], str) and re.fullmatch(r"[A-Za-z0-9_-]{11}", row[0])
                }
                tables["index_jobs"] = {
                    "state": "read",
                    "row_count": sum(status_counts.values()),
                    "status_counts": status_counts,
                    "active_job_count": active_count,
                    "live_lease_count": live_leases,
                    "expired_lease_count": expired_leases,
                    "active_browser_transcript_job_count": len(active_browser_video_ids),
                }

        if "chat_jobs" not in known_tables:
            tables["chat_jobs"] = {"state": "not_initialized"}
        else:
            required = {"status", "lease_until"}
            columns = table_columns("chat_jobs")
            missing = sorted(required - columns)
            if missing:
                tables["chat_jobs"] = {
                    "state": "schema_mismatch",
                    "missing_columns": missing,
                }
            else:
                status_counts = _safe_status_counts(connection, "chat_jobs")
                active_count = status_counts.get("queued", 0) + status_counts.get("running", 0)
                live_leases = int(connection.execute(
                    "SELECT COUNT(*) FROM chat_jobs "
                    "WHERE status = 'running' AND lease_until > ?",
                    (now_epoch,),
                ).fetchone()[0])
                expired_leases = int(connection.execute(
                    "SELECT COUNT(*) FROM chat_jobs "
                    "WHERE status = 'running' AND lease_until > 0 AND lease_until <= ?",
                    (now_epoch,),
                ).fetchone()[0])
                tables["chat_jobs"] = {
                    "state": "read",
                    "row_count": sum(status_counts.values()),
                    "status_counts": status_counts,
                    "active_job_count": active_count,
                    "live_lease_count": live_leases,
                    "expired_lease_count": expired_leases,
                }

        if "groq_token_reservations" not in known_tables:
            tables["groq_token_reservations"] = {"state": "not_initialized"}
        else:
            required = {"completed_at", "lease_until"}
            columns = table_columns("groq_token_reservations")
            missing = sorted(required - columns)
            if missing:
                tables["groq_token_reservations"] = {
                    "state": "schema_mismatch",
                    "missing_columns": missing,
                }
            else:
                total_rows = int(connection.execute(
                    "SELECT COUNT(*) FROM groq_token_reservations"
                ).fetchone()[0])
                live_rows = int(connection.execute(
                    "SELECT COUNT(*) FROM groq_token_reservations "
                    "WHERE completed_at IS NULL AND lease_until > ?",
                    (now_epoch,),
                ).fetchone()[0])
                expired_rows = int(connection.execute(
                    "SELECT COUNT(*) FROM groq_token_reservations "
                    "WHERE completed_at IS NULL AND lease_until > 0 AND lease_until <= ?",
                    (now_epoch,),
                ).fetchone()[0])
                tables["groq_token_reservations"] = {
                    "state": "read",
                    "row_count": total_rows,
                    "live_reservation_count": live_rows,
                    "expired_reservation_count": expired_rows,
                }

        if "groq_token_quota_state" not in known_tables:
            tables["groq_token_quota_state"] = {"state": "not_initialized"}
        else:
            tables["groq_token_quota_state"] = {
                "state": "read",
                "model_state_count": int(connection.execute(
                    "SELECT COUNT(*) FROM groq_token_quota_state"
                ).fetchone()[0]),
            }

        if "answer_feedback" not in known_tables:
            tables["answer_feedback"] = {"state": "not_initialized"}
        else:
            if "context_shared" not in table_columns("answer_feedback"):
                tables["answer_feedback"] = {
                    "state": "schema_mismatch",
                    "missing_columns": ["context_shared"],
                }
            else:
                row = connection.execute(
                    "SELECT COUNT(*), "
                    "COALESCE(SUM(CASE WHEN context_shared = 1 THEN 1 ELSE 0 END), 0) "
                    "FROM answer_feedback"
                ).fetchone()
                tables["answer_feedback"] = {
                    "state": "read",
                    "row_count": int(row[0]),
                    "context_shared_row_count": int(row[1]),
                }

        if any(value.get("state") == "schema_mismatch" for value in tables.values()):
            snapshot_state = "readable_with_schema_mismatch"
        else:
            snapshot_state = "readable"
    except sqlite3.DatabaseError as error:
        return {
            "state": "unreadable",
            "error_type": type(error).__name__,
        }, empty_refs
    except OSError as error:
        return {
            "state": "inaccessible",
            "error_type": type(error).__name__,
        }, empty_refs
    finally:
        if connection is not None:
            connection.close()

    path_unsafe_after = _has_reparse_or_symlink_component(project_root, database_path)
    after = _stat_signature(database_path)
    wal_after = _sidecar_state(database_path, "-wal")
    shm_after = _sidecar_state(database_path, "-shm")
    journal_after = _sidecar_state(database_path, "-journal")
    if (
        path_unsafe_after
        or after is None
        or before != after
        or wal_after != "missing"
        or shm_after != "missing"
        or journal_after != "missing"
    ):
        return {
            "state": "unstable_snapshot",
            "reason": "database_or_sidecar_changed_during_inspection",
        }, empty_refs

    return {
        "state": snapshot_state,
        "snapshot_mode": "sqlite_immutable_read_only",
        "wal_sidecar": "missing",
        "rollback_journal": "missing",
        "tables": tables,
    }, active_browser_video_ids


def _correlate_active_browser_jobs(
    index_inspection: Mapping[str, Any],
    active_video_ids: set[str],
    transcript_root: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Compare active browser-index references with transcript/recovery filenames."""
    index_table = index_inspection.get("tables", {}).get("index_jobs", {})
    if index_table.get("state") != "read":
        return {
            "state": "unavailable",
            "reason": "index_job_table_not_read",
        }

    if transcript_root is None:
        return {"state": "unavailable", "reason": "transcript_root_not_in_inventory"}

    root_state = transcript_root.get("state")
    if root_state != "present":
        return {"state": "incomplete", "reason": "transcript_root_not_present"}

    stage_files: set[str] = set()
    recovery_files: set[str] = set()
    for entry in transcript_root.get("entries", []):
        if entry.get("kind") != "file":
            continue
        match = _VIDEO_ID_FILENAME.fullmatch(str(entry.get("path", "")).split("/")[-1])
        if match is None:
            continue
        video_id = match.group(1)
        parts = str(entry.get("path", "")).split("/")
        if ".phase14-2-restore" in parts:
            recovery_files.add(video_id)
        else:
            stage_files.add(video_id)

    available = stage_files | recovery_files
    skipped_links = int(transcript_root.get("symlink_or_reparse_count", 0))
    complete = (
        not transcript_root.get("truncated", False)
        and not transcript_root.get("warnings")
        and skipped_links == 0
    )
    matches = active_video_ids & available
    return {
        "state": "complete" if complete else "incomplete",
        "active_browser_index_job_count": len(active_video_ids),
        "matching_staged_transcript_count": len(active_video_ids & stage_files),
        "matching_recovery_backup_count": len(active_video_ids & recovery_files),
        "matching_any_stage_or_backup_count": len(matches),
        "missing_stage_or_backup_count": (
            len(active_video_ids - available) if complete else None
        ),
        "filesystem_scan_truncated": bool(transcript_root.get("truncated", False)),
        "filesystem_skipped_link_count": skipped_links,
    }


def build_inventory(
    project_root: Path = PROJECT_ROOT,
    *,
    environ: Mapping[str, str] | None = None,
    max_entries_per_root: int = DEFAULT_MAX_ENTRIES_PER_ROOT,
    inspect_sqlite: bool = False,
    now_epoch: float | None = None,
) -> dict[str, Any]:
    """Build a filesystem inventory and optionally inspect safe SQLite metadata."""
    if max_entries_per_root <= 0:
        raise ValueError("max_entries_per_root must be greater than zero.")

    project_root = Path(os.path.abspath(project_root))
    env = os.environ if environ is None else environ
    descriptions = _known_roots(project_root, env)

    root_results: list[dict[str, Any]] = []
    canonical_paths: dict[str, str] = {}
    for description in descriptions:
        item = dict(description)
        if item["external"]:
            item.update(
                {
                    "state": "external_path_not_scanned",
                    "entry_count": 0,
                    "file_count": 0,
                    "directory_count": 0,
                    "symlink_or_reparse_count": 0,
                    "total_file_bytes": 0,
                    "oldest_file_mtime_utc": None,
                    "newest_file_mtime_utc": None,
                    "truncated": False,
                    "entries": [],
                    "warnings": [],
                }
            )
            root_results.append(item)
            continue

        absolute_path = project_root / Path(item["display_path"])
        lexical_key = os.path.normcase(os.path.abspath(absolute_path))
        if lexical_key in canonical_paths:
            item.update(
                {
                    "state": "shared_path",
                    "shared_with": canonical_paths[lexical_key],
                    "entry_count": 0,
                    "file_count": 0,
                    "directory_count": 0,
                    "symlink_or_reparse_count": 0,
                    "total_file_bytes": 0,
                    "oldest_file_mtime_utc": None,
                    "newest_file_mtime_utc": None,
                    "truncated": False,
                    "entries": [],
                    "warnings": [],
                }
            )
            root_results.append(item)
            continue

        canonical_paths[lexical_key] = item["name"]
        scanned = _scan_root(
            project_root,
            item["display_path"],
            absolute_path,
            max_entries=max_entries_per_root,
        )
        item.update(scanned)
        root_results.append(item)

    sqlite_active_video_ids: set[str] = set()
    if inspect_sqlite:
        inspected_by_name: dict[str, dict[str, Any]] = {}
        inspection_time = time.time() if now_epoch is None else float(now_epoch)
        for item in root_results:
            name = item["name"]
            if name not in _DATABASE_ROOT_NAMES:
                continue

            if item["state"] == "shared_path":
                item["sqlite_inspection"] = inspected_by_name.get(
                    item["shared_with"],
                    {"state": "shared_path_inspection_unavailable"},
                )
                continue
            if item.get("external"):
                inspection = {"state": "external_path_not_scanned"}
                active_ids: set[str] = set()
            elif item["state"] != "present":
                inspection = {"state": f"filesystem_{item['state']}"}
                active_ids = set()
            else:
                absolute_path = project_root / Path(item["display_path"])
                inspection, active_ids = _inspect_sqlite_database(
                    project_root,
                    absolute_path,
                    now_epoch=inspection_time,
                )
            item["sqlite_inspection"] = inspection
            inspected_by_name[name] = inspection
            if name == "index_job_database":
                sqlite_active_video_ids = active_ids

        index_root = next(
            (root for root in root_results if root["name"] == "index_job_database"),
            None,
        )
        transcript_root = next(
            (root for root in root_results if root["name"] == "browser_transcripts"),
            None,
        )
        if index_root is not None:
            index_root["active_browser_job_correlation"] = _correlate_active_browser_jobs(
                index_root.get("sqlite_inspection", {}),
                sqlite_active_video_ids,
                transcript_root,
            )

    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "mode": (
            "read_only_metadata_and_sqlite_summary_inventory"
            if inspect_sqlite
            else "read_only_metadata_inventory"
        ),
        "project_root_label": ".",
        "scan_policy": {
            "reads_file_contents": False,
            "opens_sqlite_databases": bool(inspect_sqlite),
            "reads_user_content_columns": False,
            "sqlite_mode": (
                "mode=ro&immutable=1; skip when WAL, SHM or rollback journal exists"
                if inspect_sqlite
                else "not_requested"
            ),
            "follows_symlinks_or_reparse_points": False,
            "mutates_filesystem": False,
            "external_configured_paths": "reported_but_not_scanned",
            "path_overrides_source": "process_environment_only; .env is not parsed",
            "max_entries_per_root": max_entries_per_root,
        },
        "roots": root_results,
        "summary": {
            "roots_present": sum(root["state"] == "present" for root in root_results),
            "roots_missing": sum(root["state"] == "missing" for root in root_results),
            "roots_skipped_external": sum(
                root["state"] == "external_path_not_scanned" for root in root_results
            ),
            "total_files": sum(root["file_count"] for root in root_results),
            "total_directories": sum(root["directory_count"] for root in root_results),
            "total_file_bytes": sum(root["total_file_bytes"] for root in root_results),
            "roots_truncated": sum(bool(root["truncated"]) for root in root_results),
            "warning_count": sum(len(root["warnings"]) for root in root_results),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Inventory known local application data roots using filesystem metadata. "
            "Use --inspect-sqlite for a read-only immutable snapshot of safe job/quota/feedback aggregates. "
            "No files are changed or deleted."
        )
    )
    parser.add_argument(
        "--max-entries-per-root",
        type=int,
        default=DEFAULT_MAX_ENTRIES_PER_ROOT,
        help="Maximum filesystem entries to enumerate under each root (default: %(default)s).",
    )
    parser.add_argument(
        "--inspect-sqlite",
        action="store_true",
        help=(
            "Opt in to read-only immutable SQLite summaries. Databases with a WAL, "
            "SHM or rollback journal are skipped; no user-content columns are queried."
        ),
    )
    args = parser.parse_args(argv)

    try:
        inventory = build_inventory(
            max_entries_per_root=args.max_entries_per_root,
            inspect_sqlite=args.inspect_sqlite,
        )
    except ValueError as error:
        parser.error(str(error))
        return 2

    json.dump(inventory, sys.stdout, ensure_ascii=False, indent=2, sort_keys=True)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
