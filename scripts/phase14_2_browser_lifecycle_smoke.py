"""Exercise the real Phase 14.2 extension-to-backend caption lifecycle.

The smoke uses a dedicated RAG namespace and Chromium profile. It opens two
verified Phase 14.1 videos through the unpacked extension:
- direct YouTube player timed-text capture;
- transcript-panel capture in two tabs, then navigates the first tab away
  while the second tab is still preparing.

Existing staged transcript cache files are snapshotted and restored in a
finally block, so the accepted Phase 14.1 staging evidence is not overwritten.
No chat/generation requests are made.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import tempfile
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Backend.rag_system.browser_transcripts import BROWSER_TRANSCRIPT_DIRECTORY
from Backend.rag_system.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    EMBEDDING_MODEL,
    RAG_INDEX_NAMESPACE,
    RATE_LIMIT,
    VECTOR_STORE_ROOT,
)
from scripts.phase14_1_automated_intake import (
    add_query_parameters,
    extract_video_id,
    read_extension_build_identity,
    read_index_metadata,
    read_page_capture_diagnostic,
    read_staged_capture,
    required_capture_start_timeout_seconds,
    verify_extension_service_worker_build,
    wait_for_index,
    wait_for_staged_capture,
)
from scripts.phase14_1_unseen_video_corpus import (
    _is_confirmed_index_reuse,
    _request_with_rate_limit_retry,
    _response_error,
    _response_summary,
)

REQUIRED_NAMESPACE_PREFIX = "phase14-2-browser-lifecycle-"
DEFAULT_NAMESPACE = "phase14-2-browser-lifecycle-20261227"
EXPECTED_EMBEDDING_MODEL = (
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)
VIDEO_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{11}$")

# These two cases were accepted in Phase 14.1. Their track identity and
# acquisition route were independently observed in the Phase 14.1 manifest.
TIMEDTEXT_CASE = {
    "case_id": "P14-2-TIMEDTEXT-EN",
    "video_id": "sCiG6rlk2Bc",
    "language": "en",
    "generated": True,
    "method": "youtube_player_timedtext",
    "video_title": "Learn All English Verb Tenses (Easiest Method)",
}
PANEL_CASE = {
    "case_id": "P14-2-PANEL-HI",
    "video_id": "7zT7LnOvXRs",
    "language": "hi",
    "generated": False,
    "method": "youtube_transcript_panel",
    "video_title": "पूरी महाभारत कहानी सिर्फ 20 मिनट में!",
}
CAPTURE_METHODS = {
    "youtube_player_timedtext",
    "youtube_transcript_panel",
}


@dataclass
class StageBackup:
    path: Path
    backup_path: Path
    original_bytes: bytes | None
    original_fingerprint: str | None


def _directory_has_entries(directory: Path) -> bool:
    """Return whether a directory has visible entries; treat enumeration errors as non-empty."""
    try:
        with os.scandir(directory) as entries:
            return next(entries, None) is not None
    except OSError:
        # An inaccessible/cloud-provider directory is not safe to classify as empty.
        return True


def _prune_empty_stage_backup_directories(namespace_dir: Path | None = None) -> None:
    """Remove empty recovery directories without touching any retained backup data."""
    if namespace_dir is not None:
        try:
            namespace_dir.rmdir()
        except OSError:
            # A non-empty or otherwise inaccessible directory is preserved.
            pass

    backup_root = BROWSER_TRANSCRIPT_DIRECTORY / ".phase14-2-restore"
    try:
        backup_root.rmdir()
    except OSError:
        # Other run namespaces or retained files keep the recovery root alive.
        pass


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _validate_namespace(namespace: str) -> None:
    if (
        not isinstance(namespace, str)
        or not namespace.startswith(REQUIRED_NAMESPACE_PREFIX)
        or len(namespace) > 64
        or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", namespace[len(REQUIRED_NAMESPACE_PREFIX):]) is None
    ):
        raise ValueError(
            "RAG_INDEX_NAMESPACE must start with "
            f"{REQUIRED_NAMESPACE_PREFIX!r} and include a unique alphanumeric run suffix."
        )


def _capture_url(video_id: str, case: dict[str, Any]) -> str:
    return add_query_parameters(
        f"https://www.youtube.com/watch?v={video_id}",
        {
            "ytai_capture_language": str(case["language"]),
            "ytai_capture_generated": (
                "true" if case["generated"] else "false"
            ),
            "ytai_capture_method": str(case["method"]),
        },
    )


def _capture_preferences(case: dict[str, Any]) -> dict[str, Any]:
    language = str(case.get("language") or "").strip().lower()
    method = str(case.get("method") or "").strip()
    generated = case.get("generated")
    if language not in {"en", "hi", "ar"}:
        raise ValueError(f"Unsupported Phase 14.2 smoke language: {language!r}.")
    if type(generated) is not bool:
        raise ValueError("Capture generated flag must be a boolean.")
    if method not in CAPTURE_METHODS:
        raise ValueError(f"Unsupported capture method: {method!r}.")
    video_id = str(case.get("video_id") or "")
    if VIDEO_ID_PATTERN.fullmatch(video_id) is None:
        raise ValueError(f"Invalid YouTube video ID: {video_id!r}.")
    return {
        "language": language,
        "generated": generated,
        "acquisition_method": method,
    }


_SAFE_BROWSER_DIAGNOSTIC_KEYS = {
    "reason", "requested_language", "language_code", "requested_generated",
    "kind", "track_kind", "source", "vss_id", "label",
    "requested_track_vss_id", "selected_track_vss_id", "matching_track_count",
    "selected_video_id", "expected_video_id", "selected_track_evidence",
    "selected_track_evidence_count", "matching_track_evidence_count",
    "resolved_track_count", "selected_track_metadata_proven",
    "player_selection_confirmed", "player_set_option_available",
    "player_get_option_available", "player_selection_attempted",
    "panel_visible", "player_selected_track", "player_selected_track_match",
    "requested_track", "player_available_track_candidates",
    "player_eligible_requested_track_candidates", "panel_segment_counts",
    "modern", "legacy",
    "exact_player_track_witness_available", "panel_language",
    "panel_track_label_match", "panel_track_match_count",
    "panel_track_match_ambiguous", "panel_track_match_candidates",
    "player_selected_language_code", "player_selected_kind",
    "panel_target_id", "panel_data_target_id", "panel_dom_variant",
    "panel_language_evidence", "panel_segment_count", "panel_final_coverage",
    "panel_track_confirmed_by_dom", "track_identity_source", "panel_api",
    "parser_error_code", "track_validation", "panel_api_attempt",
    "modern_panel_api", "browser_diagnostic", "diagnostic", "fallback",
    "status", "stage", "code", "method",
    "video_id", "witness_video_matches", "witness_language_matches",
    "witness_variant_matches", "panel_language_matches", "panel_variant_matches",
    "witness_track_id_available", "response_track_matches_witness",
    "exact_normalized_text_matches", "ordered_text_alignment_matches",
    "panel_token_count", "witness_token_count", "panel_shingle_count",
    "witness_shingle_count", "matched_ordered_shingle_count",
    "required_shingle_coverage", "panel_shingle_coverage",
    "witness_shingle_coverage", "shingle_match_pair_count",
    "alignment_available", "witness_segment_count", "first_timestamp_delta_seconds",
    "first_timestamp_within_tolerance", "terminal_timestamp_delta_seconds",
    "terminal_timestamp_within_tolerance", "panel_track_identity_source",
    "modern_panel_api_attempt",
}

_SAFE_BROWSER_DIAGNOSTIC_NESTED_KEYS = {
    "track_validation", "panel_api_attempt", "modern_panel_api",
    "browser_diagnostic", "diagnostic", "player_selected_track", "player_selected_track_match", "requested_track",
    "panel_language_evidence", "panel_segment_counts",
}

_SAFE_BROWSER_DIAGNOSTIC_LIST_KEYS = {
    "selected_track_evidence", "panel_track_match_candidates",
    "player_available_track_candidates", "player_eligible_requested_track_candidates",
}


def _safe_browser_diagnostic_value(key: str, value: Any, depth: int = 0) -> Any:
    """Keep only bounded track-identity diagnostics; never retain raw page payloads."""
    if depth > 3:
        return None
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, int):
        return value if abs(value) <= 10_000_000 else None
    if isinstance(value, float):
        return round(value, 4) if math.isfinite(value) and abs(value) <= 10_000_000 else None

    if isinstance(value, str):
        value = value.strip()
        if not value or len(value) > 160:
            return None
        if key in {"selected_video_id", "expected_video_id", "video_id"}:
            return value if VIDEO_ID_PATTERN.fullmatch(value) else None
        if key in {"requested_track_vss_id", "selected_track_vss_id", "vss_id"}:
            return value if re.fullmatch(r"[A-Za-z0-9_.:-]{1,120}", value) else None
        if key in {
            "requested_language", "language_code", "player_selected_language_code"
        }:
            return value if re.fullmatch(r"[A-Za-z0-9-]{1,24}", value) else None
        if key in {"requested_generated"}:
            return None
        if key in {"reason", "parser_error_code", "code"}:
            pattern = r"[A-Za-z][A-Za-z0-9_]{0,119}"
            return value if re.fullmatch(pattern, value) else None
        if key in {"panel_language", "label"}:
            return value if re.fullmatch(r"[\w\s().-]{1,80}", value, flags=re.UNICODE) else None
        if key in {"panel_api"}:
            return value if value == "youtubei/v1/get_panel" else None
        if key in {"kind", "track_kind", "player_selected_kind"}:
            return value.lower() if value.lower() in {
                "asr", "standard", "automatic", "manual"
            } else None
        if key in {
            "source", "track_identity_source", "panel_track_identity_source",
            "panel_dom_variant", "fallback", "status", "stage", "method",
        }:
            return value if re.fullmatch(r"[A-Za-z0-9_./-]{1,100}", value) else None
        if key in {"panel_target_id", "panel_data_target_id"}:
            return value if value in {
                "engagement-panel-searchable-transcript",
                "PAmodern_transcript_view",
            } else None
        return None

    if isinstance(value, dict):
        return _safe_browser_diagnostic(value, depth=depth + 1)

    if isinstance(value, list) and key in _SAFE_BROWSER_DIAGNOSTIC_LIST_KEYS:
        safe_items = [
            _safe_browser_diagnostic(item, depth=depth + 1)
            for item in value[:12]
            if isinstance(item, dict)
        ]
        return [item for item in safe_items if item]

    return None


def _safe_browser_diagnostic(value: Any, *, depth: int = 0) -> dict[str, Any] | None:
    if not isinstance(value, dict) or depth > 3:
        return None
    safe: dict[str, Any] = {}
    for key, item in value.items():
        if key not in _SAFE_BROWSER_DIAGNOSTIC_KEYS:
            continue
        if key == "requested_generated" or key in {
            "player_selection_confirmed", "player_set_option_available",
            "player_get_option_available", "player_selection_attempted", "panel_visible",
            "selected_track_metadata_proven", "exact_player_track_witness_available",
            "panel_track_label_match", "panel_track_match_ambiguous",
            "panel_track_confirmed_by_dom", "witness_video_matches",
            "witness_language_matches", "witness_variant_matches",
            "panel_language_matches", "panel_variant_matches",
            "witness_track_id_available", "response_track_matches_witness",
            "exact_normalized_text_matches", "ordered_text_alignment_matches",
            "first_timestamp_within_tolerance", "terminal_timestamp_within_tolerance",
            "alignment_available",
        }:
            if isinstance(item, bool):
                safe[key] = item
            continue
        if key in _SAFE_BROWSER_DIAGNOSTIC_NESTED_KEYS:
            nested = _safe_browser_diagnostic(item, depth=depth + 1)
            if nested:
                safe[key] = nested
            continue
        sanitized = _safe_browser_diagnostic_value(key, item, depth=depth)
        if sanitized is not None:
            safe[key] = sanitized
    return safe or None


def _safe_preparation(diagnostic: dict[str, Any]) -> dict[str, Any] | None:
    preparation = diagnostic.get("preparation")
    if not isinstance(preparation, dict):
        return None
    # Keep the report structural and bounded; do not store transcript text,
    # response bodies, full URLs, credentials, request tokens, or browser cookies.
    safe = {
        "status": str(preparation.get("status") or "")[:40],
        "error_code": str(preparation.get("error_code") or "")[:100] or None,
        "extension_version": str(preparation.get("extension_version") or "")[:40] or None,
        "background_build_id": str(preparation.get("background_build_id") or "")[:120] or None,
        "runtime_error": str(preparation.get("runtime_error") or "")[:200] or None,
    }
    browser_diagnostic = _safe_browser_diagnostic(
        preparation.get("browser_diagnostic")
    )
    if browser_diagnostic:
        safe["browser_diagnostic"] = browser_diagnostic
    return safe


class ExtensionPreparationFailure(RuntimeError):
    def __init__(self, message: str, preparation: dict[str, Any] | None = None):
        super().__init__(message)
        self.preparation = preparation


def _wait_for_preparation(
    page: Any,
    *,
    video_id: str,
    timeout_seconds: float,
    allow_failure: bool = False,
) -> tuple[dict[str, Any] | None, str | None]:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        diagnostic = read_page_capture_diagnostic(page)
        if diagnostic.get("video_id") != video_id:
            return None, (
                f"Page moved away from the requested video {video_id} "
                "before the preparation response was observed."
            )
        preparation = diagnostic.get("preparation")
        if isinstance(preparation, dict):
            status = preparation.get("status")
            if status in {"accepted", "failed", "runtime_error", "extension_callback_failed"}:
                if status != "accepted" and not allow_failure:
                    safe = _safe_preparation(diagnostic) or {}
                    return safe, (
                        "Extension preparation did not succeed "
                        f"(status={status}, error_code={safe.get('error_code')})."
                    )
                return diagnostic, None
        time.sleep(0.25)
    return None, (
        f"Timed out waiting for extension preparation diagnostics for {video_id}."
    )


def _wait_for_request_sent(
    page: Any,
    *,
    video_id: str,
    timeout_seconds: float = 25.0,
) -> tuple[dict[str, Any] | None, str | None]:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        diagnostic = read_page_capture_diagnostic(page)
        if diagnostic.get("video_id") != video_id:
            return None, "The page no longer identifies the requested video."
        preparation = diagnostic.get("preparation")
        if isinstance(preparation, dict):
            status = preparation.get("status")
            if status in {"request_sent", "accepted"}:
                return diagnostic, None
            if status in {"failed", "runtime_error", "extension_callback_failed"}:
                return diagnostic, (
                    "The extension reported an early capture failure: "
                    f"{_safe_preparation(diagnostic)}"
                )
        time.sleep(0.2)
    return None, "The extension did not start a preparation request within the timeout."


def _snapshot_stage(video_id: str) -> StageBackup:
    path = BROWSER_TRANSCRIPT_DIRECTORY / f"{video_id}.json"
    backup_path = (
        BROWSER_TRANSCRIPT_DIRECTORY
        / ".phase14-2-restore"
        / RAG_INDEX_NAMESPACE
        / f"{video_id}.json"
    )
    if backup_path.exists():
        raise RuntimeError(
            f"An earlier Phase 14.2 staging backup exists for {video_id}: {backup_path}. "
            "Restore it before starting another lifecycle smoke."
        )
    original_bytes = path.read_bytes() if path.is_file() else None
    fingerprint = None
    if original_bytes is not None:
        try:
            payload = json.loads(original_bytes.decode("utf-8"))
            value = payload.get("fingerprint") if isinstance(payload, dict) else None
            if isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value):
                fingerprint = value
        except (UnicodeDecodeError, json.JSONDecodeError):
            fingerprint = None
        # Preserve a crash-recoverable copy outside the exact video-ID filename
        # read by the backend. The capture test must not see an old stage file.
        backup_path.parent.mkdir(parents=True, exist_ok=True)
        with backup_path.open("xb") as stream:
            stream.write(original_bytes)
            stream.flush()
            os.fsync(stream.fileno())
        path.unlink()
    return StageBackup(
        path=path,
        backup_path=backup_path,
        original_bytes=original_bytes,
        original_fingerprint=fingerprint,
    )


def _restore_stage(backup: StageBackup) -> None:
    backup.path.parent.mkdir(parents=True, exist_ok=True)
    if backup.original_bytes is None:
        backup.path.unlink(missing_ok=True)
        backup.backup_path.unlink(missing_ok=True)
        _prune_empty_stage_backup_directories(backup.backup_path.parent)
        return
    temporary = backup.path.with_name(
        f".{backup.path.stem}.phase14-2-restore-{uuid.uuid4().hex}.tmp"
    )
    try:
        with temporary.open("xb") as stream:
            stream.write(backup.original_bytes)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, backup.path)
        backup.backup_path.unlink(missing_ok=True)
        _prune_empty_stage_backup_directories(backup.backup_path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def _restore_pending_stage_backups_after_terminal_confirmation(
    confirmed_video_ids: set[str],
) -> list[str]:
    """Restore only backup files whose isolated backend jobs were proven terminal."""
    restored: list[str] = []
    backup_root = BROWSER_TRANSCRIPT_DIRECTORY / ".phase14-2-restore"
    namespace_dir = backup_root / RAG_INDEX_NAMESPACE
    if not namespace_dir.is_dir():
        _prune_empty_stage_backup_directories()
        return restored
    backup_files = sorted(namespace_dir.glob("*.json"))
    backup_video_ids = {path.stem for path in backup_files}
    if not backup_video_ids.issubset(confirmed_video_ids):
        unconfirmed = sorted(backup_video_ids - confirmed_video_ids)
        raise RuntimeError(
            "Refusing to restore staged transcript backups without terminal-state "
            f"confirmation for: {', '.join(unconfirmed)}."
        )
    for backup_path in backup_files:
        video_id = backup_path.stem
        if VIDEO_ID_PATTERN.fullmatch(video_id) is None:
            raise RuntimeError(
                f"Refusing to restore an invalid staged-backup filename: {backup_path.name}"
            )
        destination = BROWSER_TRANSCRIPT_DIRECTORY / f"{video_id}.json"
        backup_bytes = backup_path.read_bytes()
        if destination.exists() and destination.read_bytes() != backup_bytes:
            # The index job has been confirmed terminal. The Phase 14.2 staged
            # file can now be replaced by the original bytes preserved in backup.
            os.replace(backup_path, destination)
        elif destination.exists():
            backup_path.unlink()
        else:
            os.replace(backup_path, destination)
        restored.append(video_id)

    _prune_empty_stage_backup_directories(namespace_dir)
    return restored


def _wait_for_backend_index_terminal(
    base_url: str,
    video_id: str,
    *,
    timeout_seconds: float = 240.0,
) -> tuple[bool, str | None]:
    """Do not restore an older staged file while its new index job may still read it."""
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        response = _request_with_rate_limit_retry(
            base_url,
            f"/index/{video_id}",
            method="GET",
            payload=None,
            timeout_seconds=10.0,
        )
        if _response_error(response) is None:
            payload = response.get("payload") or {}
            state = payload.get("state")
            if state in {"ready", "failed", "missing"}:
                return True, str(state)
        time.sleep(3.0)
    return False, None


def restore_pending_stage_backups_when_idle(
    base_url: str,
    *,
    timeout_seconds: float = 240.0,
) -> list[str]:
    """Restore crash-left backups only after each backend index job is terminal."""
    backup_root = BROWSER_TRANSCRIPT_DIRECTORY / ".phase14-2-restore"
    if not backup_root.is_dir():
        return []
    namespace_dirs = sorted(path for path in backup_root.iterdir() if path.is_dir())
    unexpected: list[str] = []
    for other_namespace_dir in namespace_dirs:
        if other_namespace_dir.name == RAG_INDEX_NAMESPACE:
            continue
        try:
            # Older runner versions could leave empty namespace folders even
            # when no original staged file existed. Removing an empty folder
            # is safe; rmdir refuses to remove any folder containing backup data.
            other_namespace_dir.rmdir()
        except OSError:
            # Cloud Files/OneDrive may expose a directory placeholder that
            # enumerates as empty but cannot be removed by this process. Keep
            # that placeholder intact and allow a new namespace only when the
            # directory has no visible backup entries. If enumeration fails
            # or any entry exists, recovery remains fail-closed.
            if _directory_has_entries(other_namespace_dir):
                unexpected.append(other_namespace_dir.name)
    if unexpected:
        raise RuntimeError(
            "Staged transcript backups belong to a different Phase 14.2 namespace: "
            + ", ".join(unexpected)
            + ". Restart the backend with the original namespace and run "
            "--restore-staged-backups before starting another run. "
            "Non-empty recovery directories were preserved."
        )
    namespace_dir = backup_root / RAG_INDEX_NAMESPACE
    backup_files = sorted(namespace_dir.glob("*.json")) if namespace_dir.is_dir() else []
    video_ids = [path.stem for path in backup_files]
    for video_id in video_ids:
        if VIDEO_ID_PATTERN.fullmatch(video_id) is None:
            raise RuntimeError(f"Invalid staged-backup video ID: {video_id!r}.")
        terminal, state = _wait_for_backend_index_terminal(
            base_url,
            video_id,
            timeout_seconds=timeout_seconds,
        )
        if not terminal:
            raise RuntimeError(
                f"Cannot restore the original staged transcript for {video_id}: "
                "the backend did not report a terminal index state. Keep the backup "
                "and inspect the isolated Phase 14.2 backend job before restoring."
            )

    # All jobs above have been proven terminal. The lower-level restore helper
    # refuses to move any backup whose video ID is not in this confirmed set.
    return _restore_pending_stage_backups_after_terminal_confirmation(
        set(video_ids)
    )


def _file_hashes(video_id: str) -> dict[str, str]:
    directory = VECTOR_STORE_ROOT / video_id
    hashes: dict[str, str] = {}
    for name in ("index.faiss", "index.pkl", "metadata.json"):
        path = directory / name
        if not path.is_file():
            raise RuntimeError(f"Persisted index file is missing: {name}")
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


def _wait_for_capture_upload(
    page: Any,
    *,
    case: dict[str, Any],
    timeout_seconds: float,
) -> tuple[dict[str, Any] | None, str | None]:
    diagnostic, error = _wait_for_preparation(
        page,
        video_id=str(case["video_id"]),
        timeout_seconds=timeout_seconds,
    )
    if error:
        # On failure, _wait_for_preparation already returns a bounded, allowlisted
        # preparation record. Retain it so the report can identify which exact
        # panel/player identity check disagreed without storing transcript content.
        return diagnostic, error
    safe = _safe_preparation(diagnostic or {}) or {}
    if safe.get("status") != "accepted":
        return None, (
            "The extension did not acknowledge the browser transcript upload "
            f"(observed status={safe.get('status')!r})."
        )
    return safe, None


def _repeat_index_reuse(
    base_url: str,
    *,
    video_id: str,
    timeout_seconds: float,
) -> dict[str, Any]:
    # Omit languages so the backend checks reuse against the preferences
    # persisted with the original index rather than forcing a rebuild.
    response = _request_with_rate_limit_retry(
        base_url,
        "/index",
        method="POST",
        payload={"video_id": video_id},
        timeout_seconds=timeout_seconds,
    )
    if not _is_confirmed_index_reuse(response):
        raise RuntimeError(
            "Repeat /index did not prove ready/reuse: "
            + json.dumps(_response_summary(response), ensure_ascii=False)
        )
    return _response_summary(response)


def _run_single_tab_case(
    context: Any,
    *,
    case: dict[str, Any],
    base_url: str,
    timeout_seconds: float,
    poll_interval_seconds: float,
) -> dict[str, Any]:
    preferences = _capture_preferences(case)
    video_id = str(case["video_id"])
    page = context.new_page()
    started = datetime.now(timezone.utc).isoformat()
    try:
        page.goto(
            _capture_url(video_id, case),
            wait_until="domcontentloaded",
            timeout=60_000,
        )
        page.wait_for_selector("#youtube-ai-chat-launcher", timeout=30_000)
        upload, failure = _wait_for_capture_upload(
            page,
            case=case,
            timeout_seconds=timeout_seconds,
        )
        if failure:
            raise ExtensionPreparationFailure(
                failure,
                preparation=upload if isinstance(upload, dict) else None,
            )

        staged, failure = wait_for_staged_capture(
            video_id,
            expected_language=preferences["language"],
            expected_generated=preferences["generated"],
            expected_acquisition_method=preferences["acquisition_method"],
            timeout_seconds=timeout_seconds,
            page=page,
            poll_interval_seconds=poll_interval_seconds,
        )
        if failure or staged is None:
            raise RuntimeError(failure or "No valid staged browser transcript appeared.")

        status, failure = wait_for_index(
            base_url,
            video_id,
            expected_fingerprint=staged["fingerprint"],
            vector_store_root=VECTOR_STORE_ROOT,
            total_timeout_seconds=timeout_seconds,
            capture_start_timeout_seconds=min(timeout_seconds, 120.0),
            poll_interval_seconds=max(poll_interval_seconds, 4.0),
        )
        if failure or status is None:
            raise RuntimeError(failure or "Index did not become ready.")

        metadata = read_index_metadata(video_id, VECTOR_STORE_ROOT) or {}
        if (
            metadata.get("transcript_source") != "youtube_browser_captions"
            or metadata.get("transcript_fingerprint") != staged["fingerprint"]
            or metadata.get("transcript_acquisition_method") != preferences["acquisition_method"]
            or metadata.get("transcript_language_code") != preferences["language"]
            or metadata.get("transcript_generated") is not preferences["generated"]
        ):
            raise RuntimeError(
                "Ready index metadata did not match the staged browser transcript identity."
            )

        hashes_before = _file_hashes(video_id)
        repeat = _repeat_index_reuse(
            base_url,
            video_id=video_id,
            timeout_seconds=15.0,
        )
        hashes_after = _file_hashes(video_id)
        if hashes_before != hashes_after:
            raise RuntimeError("A repeat-index ready/reuse request changed persisted files.")

        return {
            "case_id": case["case_id"],
            "video_id": video_id,
            "mode": "single_tab",
            "started_at": started,
            "capture": {
                "language": staged["language_code"],
                "generated": staged["is_generated"],
                "acquisition_method": staged["acquisition_method"],
                "fingerprint": staged["fingerprint"],
                "segment_count": staged["segment_count"],
            },
            "extension_preparation": upload,
            "index_status": {
                "state": status.get("state"),
                "action": status.get("action"),
                "ready": status.get("ready"),
            },
            "repeat_index_response": repeat,
            "persisted_files_unchanged": True,
            "status": "success",
        }
    finally:
        page.close()


def _run_same_video_tab_navigation_case(
    context: Any,
    *,
    case: dict[str, Any],
    base_url: str,
    timeout_seconds: float,
    poll_interval_seconds: float,
) -> dict[str, Any]:
    preferences = _capture_preferences(case)
    video_id = str(case["video_id"])
    page_a = context.new_page()
    page_b = context.new_page()
    started = datetime.now(timezone.utc).isoformat()
    navigated_away = False
    try:
        capture_url = _capture_url(video_id, case)
        page_a.goto(capture_url, wait_until="domcontentloaded", timeout=60_000)
        page_a.wait_for_selector("#youtube-ai-chat-launcher", timeout=30_000)
        first_started, failure = _wait_for_request_sent(
            page_a,
            video_id=video_id,
            timeout_seconds=25.0,
        )
        if failure or first_started is None:
            raise RuntimeError(f"Tab A did not start capture: {failure}")

        page_b.goto(capture_url, wait_until="domcontentloaded", timeout=60_000)
        page_b.wait_for_selector("#youtube-ai-chat-launcher", timeout=30_000)
        second_started, failure = _wait_for_request_sent(
            page_b,
            video_id=video_id,
            timeout_seconds=25.0,
        )
        if failure or second_started is None:
            raise RuntimeError(f"Tab B did not start capture: {failure}")

        # Require a real overlap window. If the first tab has already finished,
        # this run has not exercised the navigation race and must not be counted
        # as a passing cross-tab lifecycle test.
        diagnostic_a_before_navigation = read_page_capture_diagnostic(page_a)
        diagnostic_b_before_navigation = read_page_capture_diagnostic(page_b)
        preparation_a = diagnostic_a_before_navigation.get("preparation")
        preparation_b = diagnostic_b_before_navigation.get("preparation")
        if (
            not isinstance(preparation_a, dict)
            or preparation_a.get("status") != "request_sent"
            or not isinstance(preparation_b, dict)
            or preparation_b.get("status") != "request_sent"
        ):
            raise RuntimeError(
                "The two tab capture requests did not overlap in their request_sent "
                "state; refusing to count this as a navigation-isolation pass."
            )

        # A long/virtualized transcript-panel capture should still be active
        # here. Navigate the first tab to a non-video page, leaving Tab B alive.
        page_a.goto(
            "https://www.youtube.com/",
            wait_until="domcontentloaded",
            timeout=45_000,
        )
        navigated_away = extract_video_id(page_a.url) is None

        upload_b, failure = _wait_for_capture_upload(
            page_b,
            case=case,
            timeout_seconds=timeout_seconds,
        )
        if failure:
            raise ExtensionPreparationFailure(
                "Tab B failed after Tab A navigated away: " + failure,
                preparation=upload_b if isinstance(upload_b, dict) else None,
            )

        staged, failure = wait_for_staged_capture(
            video_id,
            expected_language=preferences["language"],
            expected_generated=preferences["generated"],
            expected_acquisition_method=preferences["acquisition_method"],
            timeout_seconds=timeout_seconds,
            page=page_b,
            poll_interval_seconds=poll_interval_seconds,
        )
        if failure or staged is None:
            raise RuntimeError(
                "Tab B did not produce its requested transcript after Tab A navigation: "
                + str(failure)
            )

        status, failure = wait_for_index(
            base_url,
            video_id,
            expected_fingerprint=staged["fingerprint"],
            vector_store_root=VECTOR_STORE_ROOT,
            total_timeout_seconds=timeout_seconds,
            capture_start_timeout_seconds=min(timeout_seconds, 120.0),
            poll_interval_seconds=max(poll_interval_seconds, 5.0),
        )
        if failure or status is None:
            raise RuntimeError(failure or "Shared backend index did not become ready.")

        metadata = read_index_metadata(video_id, VECTOR_STORE_ROOT) or {}
        if (
            metadata.get("transcript_source") != "youtube_browser_captions"
            or metadata.get("transcript_fingerprint") != staged["fingerprint"]
            or metadata.get("transcript_acquisition_method") != preferences["acquisition_method"]
            or metadata.get("transcript_language_code") != preferences["language"]
            or metadata.get("transcript_generated") is not preferences["generated"]
        ):
            raise RuntimeError(
                "Tab B's ready index metadata did not match the expected browser transcript."
            )

        hashes_before = _file_hashes(video_id)
        repeat = _repeat_index_reuse(
            base_url,
            video_id=video_id,
            timeout_seconds=15.0,
        )
        hashes_after = _file_hashes(video_id)
        if hashes_before != hashes_after:
            raise RuntimeError("Repeat-index reuse changed persisted files.")

        return {
            "case_id": case["case_id"],
            "video_id": video_id,
            "mode": "two_tabs_same_video_tab_a_navigates_away",
            "started_at": started,
            "tab_a_navigated_away": navigated_away,
            "tab_a_started_preparation": True,
            "tab_b_started_preparation": True,
            "overlapping_request_sent_window_observed": True,
            "tab_b_extension_preparation": upload_b,
            "capture": {
                "language": staged["language_code"],
                "generated": staged["is_generated"],
                "acquisition_method": staged["acquisition_method"],
                "fingerprint": staged["fingerprint"],
                "segment_count": staged["segment_count"],
            },
            "index_status": {
                "state": status.get("state"),
                "action": status.get("action"),
                "ready": status.get("ready"),
            },
            "repeat_index_response": repeat,
            "persisted_files_unchanged": True,
            "status": "success",
        }
    finally:
        page_a.close()
        page_b.close()


def _write_report(report: dict[str, Any]) -> Path:
    report_dir = PROJECT_ROOT / "evaluation_reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    destination = report_dir / (
        f"phase14_2_browser_lifecycle_smoke_{timestamp}_{uuid.uuid4().hex[:8]}.json"
    )
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite an existing report: {destination}")
    temporary = destination.with_suffix(".tmp")
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def _run(args: argparse.Namespace) -> dict[str, Any]:
    try:
        _validate_namespace(RAG_INDEX_NAMESPACE)
    except ValueError as error:
        raise RuntimeError(str(error)) from error
    if EMBEDDING_MODEL != EXPECTED_EMBEDDING_MODEL:
        raise RuntimeError(
            f"Expected embedding model {EXPECTED_EMBEDDING_MODEL!r}; "
            f"observed {EMBEDDING_MODEL!r}."
        )
    if (CHUNK_SIZE, CHUNK_OVERLAP) != (1000, 200):
        raise RuntimeError(
            f"Expected chunk size/overlap 1000/200; observed {CHUNK_SIZE}/{CHUNK_OVERLAP}."
        )
    if not args.base_url.startswith(("http://127.0.0.1:", "http://localhost:")):
        raise RuntimeError("This smoke runner only permits a loopback backend URL.")

    from urllib.request import Request, urlopen
    with urlopen(
        Request(f"{args.base_url.rstrip('/')}/openapi.json", headers={"Accept": "application/json"}),
        timeout=5.0,
    ) as response:
        if response.status != 200:
            raise RuntimeError("Local backend did not return a successful OpenAPI response.")

    restored_from_previous_run = restore_pending_stage_backups_when_idle(
        args.base_url,
        timeout_seconds=240.0,
    )
    cases = [
        {**TIMEDTEXT_CASE, "mode": "single_tab"},
        {**PANEL_CASE, "mode": "two_tabs"},
    ]
    for case in cases:
        _capture_preferences(case)
        existing_index = VECTOR_STORE_ROOT / str(case["video_id"])
        if existing_index.exists():
            raise RuntimeError(
                f"{case['video_id']} already has a Phase 14.2 index in namespace "
                f"{RAG_INDEX_NAMESPACE!r}. Use a new run suffix in "
                "RAG_INDEX_NAMESPACE; existing reports and indexes are preserved."
            )

    extension_path = PROJECT_ROOT / "chrome-extension"
    extension_identity = read_extension_build_identity(extension_path)
    profile_root = Path(tempfile.gettempdir())
    profile_name = (
        "youtube-chat-phase14-2-profile-"
        + extension_identity["extension_version"].replace(".", "-")
        + "-"
        + re.sub(r"[^A-Za-z0-9_-]", "-", extension_identity["background_build_id"])
    )
    profile_path = profile_root / profile_name
    profile_path.mkdir(parents=True, exist_ok=True)

    try:
        from playwright.sync_api import sync_playwright
    except ImportError as error:
        raise RuntimeError(
            "Playwright is not installed. Run "
            "python -m pip install -r requirements-phase14-automation.txt"
        ) from error

    backups: dict[str, StageBackup] = {}
    try:
        for case in cases:
            backups[case["video_id"]] = _snapshot_stage(case["video_id"])
    except Exception:
        for backup in backups.values():
            _restore_stage(backup)
        raise

    report: dict[str, Any] = {
        "report_schema_version": "1.0.0",
        "report_id": "phase14_2_browser_lifecycle_smoke_v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "backend_base_url": args.base_url,
        "rag_index_namespace": RAG_INDEX_NAMESPACE,
        "embedding_model": EMBEDDING_MODEL,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "rate_limit": RATE_LIMIT,
        "vector_store_root": str(VECTOR_STORE_ROOT),
        "restored_previous_stage_backups": restored_from_previous_run,
        "extension_identity": extension_identity,
        "staged_transcript_backups": {
            video_id: {
                "existed_before": backup.original_bytes is not None,
                "original_fingerprint": backup.original_fingerprint,
                "crash_recovery_backup": (
                    str(backup.backup_path) if backup.original_bytes is not None else None
                ),
            }
            for video_id, backup in backups.items()
        },
        "cases": [],
        "quality_passed": False,
    }

    identity = report["extension_identity"]
    context = None
    failures: list[str] = []
    try:
        with sync_playwright() as playwright:
            context = playwright.chromium.launch_persistent_context(
                str(profile_path),
                channel="chromium",
                headless=False,
                viewport={"width": 1440, "height": 1000},
                args=[
                    f"--disable-extensions-except={extension_path}",
                    f"--load-extension={extension_path}",
                    "--no-first-run",
                    "--no-default-browser-check",
                ],
            )
            if not context.service_workers:
                context.wait_for_event("serviceworker", timeout=20_000)
            report["loaded_extension_identity"] = verify_extension_service_worker_build(
                context,
                extension_path,
            )

            try:
                report["cases"].append(
                    _run_single_tab_case(
                        context,
                        case=cases[0],
                        base_url=args.base_url,
                        timeout_seconds=args.timeout_seconds,
                        poll_interval_seconds=args.poll_interval_seconds,
                    )
                )
            except Exception as error:
                failures.append(f"{cases[0]['case_id']}: {type(error).__name__}: {error}")
                failed_case = {
                    "case_id": cases[0]["case_id"],
                    "video_id": cases[0]["video_id"],
                    "mode": "single_tab",
                    "status": "failed",
                    "failure": f"{type(error).__name__}: {error}"[:700],
                }
                preparation_failure = getattr(error, "preparation", None)
                if isinstance(preparation_failure, dict):
                    failed_case["extension_preparation_failure"] = preparation_failure
                report["cases"].append(failed_case)

            try:
                report["cases"].append(
                    _run_same_video_tab_navigation_case(
                        context,
                        case=cases[1],
                        base_url=args.base_url,
                        timeout_seconds=args.timeout_seconds,
                        poll_interval_seconds=args.poll_interval_seconds,
                    )
                )
            except Exception as error:
                failures.append(f"{cases[1]['case_id']}: {type(error).__name__}: {error}")
                failed_case = {
                    "case_id": cases[1]["case_id"],
                    "video_id": cases[1]["video_id"],
                    "mode": "two_tabs_same_video_tab_a_navigates_away",
                    "status": "failed",
                    "failure": f"{type(error).__name__}: {error}"[:700],
                }
                preparation_failure = getattr(error, "preparation", None)
                if isinstance(preparation_failure, dict):
                    failed_case["extension_preparation_failure"] = preparation_failure
                report["cases"].append(failed_case)
            report["quality_passed"] = not failures and len(report["cases"]) == 2
            report["failures"] = failures
            report["chromium_profile"] = str(profile_path)
            report["profile_purpose"] = (
                "isolated Phase 14.2 extension profile; retained for diagnostics"
            )
    finally:
        if context is not None:
            try:
                context.close()
            except Exception:
                pass
        pending_stage_restores: list[str] = []
        terminal_states: dict[str, str | None] = {}
        for video_id, backup in backups.items():
            terminal, state = _wait_for_backend_index_terminal(
                args.base_url,
                video_id,
                timeout_seconds=240.0,
            )
            terminal_states[video_id] = state
            if terminal:
                _restore_stage(backup)
            else:
                # Keep the hidden original-byte backup until the index worker
                # is known to have stopped reading its staged transcript.
                pending_stage_restores.append(video_id)
        report["backend_terminal_states_before_restore"] = terminal_states
        report["stage_restore_pending"] = pending_stage_restores
        report["stage_restore_completed"] = not pending_stage_restores
        if pending_stage_restores:
            failures.append(
                "Staged transcript restoration deferred because these backend "
                "index jobs did not reach a terminal state: "
                + ", ".join(pending_stage_restores)
            )
            report["failures"] = failures
            report["quality_passed"] = False

    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--restore-staged-backups",
        action="store_true",
        help="Restore crash-left Phase 14.2 staging backups and exit without starting Chromium.",
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--timeout-seconds", type=float, default=600.0)
    parser.add_argument("--poll-interval-seconds", type=float, default=1.0)
    args = parser.parse_args()
    if args.restore_staged_backups:
        try:
            _validate_namespace(RAG_INDEX_NAMESPACE)
        except ValueError as error:
            print(f"Stage recovery namespace error: {error}", file=sys.stderr)
            return 1
        try:
            restored = restore_pending_stage_backups_when_idle(
                args.base_url,
                timeout_seconds=240.0,
            )
        except Exception as error:
            print(f"Stage recovery failed: {type(error).__name__}: {error}", file=sys.stderr)
            return 1
        print(json.dumps({
            "restored_video_ids": restored,
            "restored_count": len(restored),
        }, indent=2))
        return 0
    if args.timeout_seconds < 60:
        parser.error("--timeout-seconds must be at least 60.")
    if args.poll_interval_seconds <= 0:
        parser.error("--poll-interval-seconds must be positive.")

    report: dict[str, Any]
    try:
        report = _run(args)
    except Exception as error:
        report = {
            "report_schema_version": "1.0.0",
            "report_id": "phase14_2_browser_lifecycle_smoke_v1",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "quality_passed": False,
            "fatal_error": f"{type(error).__name__}: {error}"[:1000],
        }
    path = _write_report(report)
    print(json.dumps({
        "report_path": str(path),
        "quality_passed": report.get("quality_passed") is True,
        "case_count": len(report.get("cases", [])),
        "failed_case_count": sum(
            case.get("status") != "success" for case in report.get("cases", [])
        ),
        "stage_restore_completed": report.get("stage_restore_completed"),
        "stage_restore_pending": report.get("stage_restore_pending", []),
        "fatal_error": report.get("fatal_error"),
    }, ensure_ascii=False, indent=2))
    return 0 if report.get("quality_passed") is True else 1


if __name__ == "__main__":
    raise SystemExit(main())
