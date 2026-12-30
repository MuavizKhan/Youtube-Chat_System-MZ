"""Read-only inventory of known local YouTube Chat System data roots.

The command reports filesystem metadata only. It never reads file contents,
opens databases, follows symlinks/reparse points, or mutates the filesystem.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import stat
import sys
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
        for suffix, label in (("-wal", "wal"), ("-shm", "shm")):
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
        append_entry(Path(display_path).name, root_metadata, "file")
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


def build_inventory(
    project_root: Path = PROJECT_ROOT,
    *,
    environ: Mapping[str, str] | None = None,
    max_entries_per_root: int = DEFAULT_MAX_ENTRIES_PER_ROOT,
) -> dict[str, Any]:
    """Build metadata-only inventory for the explicit allowlist of known roots."""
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

    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "mode": "read_only_metadata_inventory",
        "project_root_label": ".",
        "scan_policy": {
            "reads_file_contents": False,
            "opens_sqlite_databases": False,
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
            "Inventory known local application data roots using filesystem metadata only. "
            "No files are opened, changed or deleted."
        )
    )
    parser.add_argument(
        "--max-entries-per-root",
        type=int,
        default=DEFAULT_MAX_ENTRIES_PER_ROOT,
        help="Maximum filesystem entries to enumerate under each root (default: %(default)s).",
    )
    args = parser.parse_args(argv)

    try:
        inventory = build_inventory(max_entries_per_root=args.max_entries_per_root)
    except ValueError as error:
        parser.error(str(error))
        return 2

    json.dump(inventory, sys.stdout, ensure_ascii=False, indent=2, sort_keys=True)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
