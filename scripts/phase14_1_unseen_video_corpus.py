"""Live acceptance runner for the Phase 14.1 unseen-video indexing corpus.

Candidates must first be captured and indexed by the unpacked extension,
normally through scripts/phase14_1_automated_intake.py. This runner audits
persisted metadata and verifies repeat-index reuse; it never calls the chat
model/provider.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from datetime import date, datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Backend.rag_system.benchmark_registry import VIDEO_BENCHMARKS
from Backend.rag_system.browser_transcripts import load_browser_transcript
from Backend.rag_system.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    EMBEDDING_MODEL,
    RAG_INDEX_NAMESPACE,
    VECTOR_STORE_ROOT,
)
from scripts.phase11_0_unseen_video_smoke import (
    _api_request,
    _sha256,
    classify_transcript_timeline,
)

REQUIRED_NAMESPACE = "phase14-1-unseen-video-corpus-20261216"
EXPECTED_EMBEDDING_MODEL = (
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)
DEFAULT_MANIFEST = (
    PROJECT_ROOT / "evaluation_data" / "phase14_1_unseen_video_corpus.json"
)
REPORT_DIRECTORY = PROJECT_ROOT / "evaluation_reports"
SMOKE_MANIFEST = (
    PROJECT_ROOT / "evaluation_data" / "phase11_0_unseen_video_smoke.json"
)
VIDEO_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{11}$")
FINGERPRINT_PATTERN = re.compile(r"^[0-9a-f]{64}$")
PHASE14_0_VALIDATION_VIDEO_IDS = {"YcAYmIFtA0o", "OlLEyrOHiM8"}

LANGUAGES = ("en", "hi", "ar")
TIMELINE_COUNTS_PER_LANGUAGE = {"short": 3, "medium": 4, "long": 3}
CONTENT_DOMAINS = (
    "education_tutorials",
    "interviews_podcasts",
    "science_technology",
    "business_workplace",
    "news_explainers",
    "culture_history_arts",
)
SPEAKING_STYLES = {
    "lecture_tutorial",
    "interview_podcast",
    "panel_discussion",
    "news_presentation",
    "documentary_narration",
    "one_person_explainer",
    "demonstration_walkthrough",
    "other",
}
ACQUISITION_METHODS = {
    "youtube_player_timedtext",
    "youtube_transcript_panel",
}
REQUIRED_FILES = ("index.faiss", "index.pkl", "metadata.json")


def _protected_video_ids() -> set[str]:
    protected = set(VIDEO_BENCHMARKS) | PHASE14_0_VALIDATION_VIDEO_IDS
    payload = json.loads(SMOKE_MANIFEST.read_text(encoding="utf-8"))
    for case in payload.get("cases", []):
        video_id = case.get("video_id")
        if isinstance(video_id, str):
            protected.add(video_id)
    return protected


def _require_text(case: dict[str, Any], field: str, case_id: str) -> str:
    value = case.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{case_id}: {field} must be a non-empty string.")
    return value.strip()


def validate_manifest(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    """Fail closed unless the 30-video selection matrix is complete."""
    if not isinstance(manifest, dict):
        raise ValueError("The Phase 14.1 manifest must be a JSON object.")
    if manifest.get("schema_version") != "1.0.0":
        raise ValueError("Unsupported Phase 14.1 manifest schema_version.")
    if manifest.get("dataset_id") != "phase14_1_unseen_video_corpus_v1":
        raise ValueError("Unexpected Phase 14.1 dataset_id.")
    if manifest.get("manifest_status") != "ready_for_acceptance":
        raise ValueError(
            "Manifest is not ready. Complete candidate intake and set "
            "manifest_status to 'ready_for_acceptance'."
        )

    cases = manifest.get("cases")
    if not isinstance(cases, list) or len(cases) != 30:
        raise ValueError("The acceptance manifest must contain exactly 30 cases.")

    protected = _protected_video_ids()
    seen_ids: set[str] = set()
    seen_case_ids: set[str] = set()
    language_counts: Counter[str] = Counter()
    track_counts: dict[str, Counter[bool]] = defaultdict(Counter)
    timeline_counts: dict[str, Counter[str]] = defaultdict(Counter)
    domain_counts: Counter[str] = Counter()
    channel_counts: Counter[str] = Counter()
    styles_by_language: dict[str, set[str]] = defaultdict(set)

    for case in cases:
        if not isinstance(case, dict):
            raise ValueError("Every case must be a JSON object.")
        case_id = _require_text(case, "case_id", "case")
        if case_id in seen_case_ids:
            raise ValueError(f"{case_id}: duplicate case_id.")
        seen_case_ids.add(case_id)

        if case.get("candidate_status") != "accepted":
            raise ValueError(f"{case_id}: candidate_status must be 'accepted'.")
        if case.get("caption_verified_in_player") is not True:
            raise ValueError(
                f"{case_id}: captions must be verified in the YouTube player."
            )

        video_id = _require_text(case, "video_id", case_id)
        if VIDEO_ID_PATTERN.fullmatch(video_id) is None:
            raise ValueError(f"{case_id}: video_id must be an 11-character YouTube ID.")
        if video_id in seen_ids:
            raise ValueError(f"{case_id}: duplicate video_id {video_id}.")
        if video_id in protected:
            raise ValueError(
                f"{case_id}: {video_id} is already in a frozen benchmark, smoke, or Phase 14.0 validation set."
            )
        seen_ids.add(video_id)

        language = _require_text(case, "expected_language_code", case_id).lower()
        if language not in LANGUAGES:
            raise ValueError(f"{case_id}: language must be one of {LANGUAGES}.")
        if case.get("languages") != [language]:
            raise ValueError(
                f"{case_id}: languages must contain only the verified target language."
            )

        expected_generated = case.get("expected_generated")
        if type(expected_generated) is not bool:
            raise ValueError(f"{case_id}: expected_generated must be a boolean.")

        timeline_class = _require_text(case, "expected_timeline_class", case_id)
        if timeline_class not in TIMELINE_COUNTS_PER_LANGUAGE:
            raise ValueError(f"{case_id}: invalid expected_timeline_class.")

        domain = _require_text(case, "content_domain", case_id)
        if domain not in CONTENT_DOMAINS:
            raise ValueError(f"{case_id}: invalid content_domain.")

        style = _require_text(case, "speaking_style", case_id)
        if style not in SPEAKING_STYLES:
            raise ValueError(f"{case_id}: invalid speaking_style.")

        _require_text(case, "accent_or_variety", case_id)
        _require_text(case, "caption_track_label", case_id)
        _require_text(case, "video_title", case_id)
        _require_text(case, "channel_name", case_id)
        channel_id = _require_text(case, "channel_id", case_id)
        _require_text(case, "verification_notes", case_id)

        video_url = _require_text(case, "video_url", case_id)
        if video_url != f"https://www.youtube.com/watch?v={video_id}":
            raise ValueError(f"{case_id}: video_url must match the exact video_id.")

        verified_on = _require_text(case, "verification_date", case_id)
        try:
            date.fromisoformat(verified_on)
        except ValueError as error:
            raise ValueError(
                f"{case_id}: verification_date must be YYYY-MM-DD."
            ) from error

        language_counts[language] += 1
        track_counts[language][expected_generated] += 1
        timeline_counts[language][timeline_class] += 1
        domain_counts[domain] += 1
        channel_counts[channel_id] += 1
        styles_by_language[language].add(style)

    for language in LANGUAGES:
        if language_counts[language] != 10:
            raise ValueError(
                f"Expected 10 {language} videos; got {language_counts[language]}."
            )
        if track_counts[language][True] != 5 or track_counts[language][False] != 5:
            raise ValueError(
                f"{language}: expected 5 auto-generated and 5 publisher-uploaded tracks."
            )
        if dict(timeline_counts[language]) != TIMELINE_COUNTS_PER_LANGUAGE:
            raise ValueError(
                f"{language}: expected timeline counts {TIMELINE_COUNTS_PER_LANGUAGE}; "
                f"got {dict(timeline_counts[language])}."
            )
        if len(styles_by_language[language]) < 2:
            raise ValueError(f"{language}: include at least two speaking styles.")

    if domain_counts != Counter({domain: 5 for domain in CONTENT_DOMAINS}):
        raise ValueError(
            "Each of the six content domains must have exactly five videos; "
            f"got {dict(domain_counts)}."
        )
    if len(channel_counts) < 15 or max(channel_counts.values(), default=0) > 2:
        raise ValueError(
            "Use at least 15 distinct channels and no more than two videos per channel."
        )
    if len({style for styles in styles_by_language.values() for style in styles}) < 4:
        raise ValueError("The corpus must include at least four speaking styles.")

    return cases


def _git_provenance() -> dict[str, Any]:
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout
    except (OSError, subprocess.SubprocessError) as error:
        raise RuntimeError(f"Could not verify the Git runner state: {error}") from error
    return {"runner_commit": sha, "working_tree_clean": not bool(status.strip())}


def _check(name: str, passed: bool, detail: str) -> dict[str, Any]:
    return {"name": name, "passed": bool(passed), "detail": detail}



# Match the repository's existing live-audit convention: two extra attempts,
# Retry-After plus a one-second safety buffer, and a bounded total wait.
MAX_HTTP_429_RETRIES = 2
MAX_RATE_LIMIT_WAIT_SECONDS = 130.0


def _retry_after_delay(
    response: dict[str, Any],
    *,
    retry_number: int,
) -> tuple[float | None, str | None]:
    """Return a bounded Retry-After delay or an explanatory failure."""
    raw_value = response.get("retry_after")
    delay: float | None = None
    if isinstance(raw_value, str) and raw_value.strip():
        try:
            delay = float(raw_value.strip())
        except ValueError:
            try:
                retry_at = parsedate_to_datetime(raw_value)
                if retry_at.tzinfo is None:
                    retry_at = retry_at.replace(tzinfo=timezone.utc)
                delay = (retry_at - datetime.now(timezone.utc)).total_seconds()
            except (TypeError, ValueError, OverflowError):
                delay = None

    if delay is not None and (not math.isfinite(delay) or delay < 0):
        delay = None
    if delay is None:
        delay = min(5.0 * (2 ** (retry_number - 1)), MAX_RATE_LIMIT_WAIT_SECONDS)
    # Follow the server's Retry-After value, with the same one-second safety
    # buffer used by the existing Phase 11 live audit runner.
    return max(0.0, delay) + 1.0, None


def _request_with_rate_limit_retry(
    base_url: str,
    path: str,
    *,
    method: str,
    payload: dict[str, Any] | None,
    timeout_seconds: float,
) -> dict[str, Any]:
    """Retry HTTP 429 only, respecting Retry-After within a strict bound."""
    cumulative_wait = 0.0
    for retry_count in range(MAX_HTTP_429_RETRIES + 1):
        result = dict(_api_request(
            base_url,
            path,
            method=method,
            payload=payload,
            timeout_seconds=timeout_seconds,
        ))
        result["rate_limit_retries"] = retry_count
        result["rate_limit_retry_wait_seconds"] = round(cumulative_wait, 3)
        if result.get("http_status") != 429:
            return result
        if retry_count >= MAX_HTTP_429_RETRIES:
            result["http_error"] = (
                f"HTTP 429 rate limit persisted after "
                f"{MAX_HTTP_429_RETRIES} retries."
            )
            return result
        delay, delay_error = _retry_after_delay(
            result,
            retry_number=retry_count + 1,
        )
        if delay_error:
            result["http_error"] = delay_error
            return result
        if cumulative_wait + delay > MAX_RATE_LIMIT_WAIT_SECONDS:
            result["http_error"] = (
                "Rate-limit retry deferred because Retry-After plus safety "
                f"buffer would exceed the {MAX_RATE_LIMIT_WAIT_SECONDS:.1f}s "
                "total wait budget; the request was not retried early."
            )
            return result
        time.sleep(delay)
        cumulative_wait += delay

    raise AssertionError("The bounded HTTP retry loop should always return.")


def _response_error(response: dict[str, Any]) -> str | None:
    """Reject transport, parse and every non-2xx HTTP response explicitly."""
    if response.get("transport_error"):
        return str(response["transport_error"])
    if response.get("parse_error"):
        return str(response["parse_error"])
    status = response.get("http_status")
    if type(status) is not int:
        return f"Missing or invalid HTTP status: {status!r}."
    if not 200 <= status < 300:
        return response.get("http_error") or f"HTTP request failed with status {status}."
    return None


def _response_summary(response: dict[str, Any]) -> dict[str, Any]:
    payload = response.get("payload")
    if not isinstance(payload, dict):
        payload = {}
    return {
        "http_status": response.get("http_status"),
        "state": payload.get("state"),
        "action": payload.get("action"),
        "ready": payload.get("ready"),
        "rate_limit_retries": response.get("rate_limit_retries", 0),
        "rate_limit_retry_wait_seconds": response.get("rate_limit_retry_wait_seconds", 0.0),
        "retry_after": response.get("retry_after"),
        "http_error": response.get("http_error"),
        "transport_error": response.get("transport_error"),
        "parse_error": response.get("parse_error"),
    }


def _is_confirmed_index_reuse(response: dict[str, Any]) -> bool:
    payload = response.get("payload")
    return (
        _response_error(response) is None
        and isinstance(payload, dict)
        and payload.get("state") == "ready"
        and payload.get("ready") is True
        and payload.get("action") == "reuse"
    )


def _poll_phase14_index_status(
    base_url: str,
    video_id: str,
    *,
    timeout_seconds: float,
    poll_interval_seconds: float,
    max_wait_seconds: float,
) -> dict[str, Any]:
    """Poll only after successful HTTP responses; never hide an HTTP error."""
    deadline = time.monotonic() + max_wait_seconds
    last_result: dict[str, Any] | None = None
    while time.monotonic() < deadline:
        last_result = _request_with_rate_limit_retry(
            base_url,
            f"/index/{video_id}",
            method="GET",
            payload=None,
            timeout_seconds=timeout_seconds,
        )
        if _response_error(last_result) is not None:
            return last_result
        payload = last_result.get("payload") or {}
        if payload.get("state") in {"ready", "failed"}:
            return last_result
        time.sleep(poll_interval_seconds)

    return {
        "http_status": None if last_result is None else last_result.get("http_status"),
        "payload": None if last_result is None else last_result.get("payload"),
        "transport_error": (
            f"Index job did not reach a terminal state within {max_wait_seconds:.1f}s."
        ),
        "rate_limit_retries": (
            0 if last_result is None else last_result.get("rate_limit_retries", 0)
        ),
    }



def _case_result(
    case: dict[str, Any],
    *,
    base_url: str,
    timeout_seconds: float,
    poll_interval_seconds: float,
    max_wait_seconds: float,
) -> dict[str, Any]:
    case_id = case["case_id"]
    video_id = case["video_id"]
    languages = case["languages"]
    checks: list[dict[str, Any]] = []

    initial = _request_with_rate_limit_retry(
        base_url,
        "/index",
        method="POST",
        payload={"video_id": video_id, "languages": languages},
        timeout_seconds=timeout_seconds,
    )
    initial_error = _response_error(initial)
    if initial_error is not None:
        return {
            "case_id": case_id,
            "video_id": video_id,
            "initial_index_http_status": initial.get("http_status"),
            "status": (
                "transport_error"
                if initial.get("transport_error") or initial.get("parse_error")
                else "http_error"
            ),
            "failure": initial_error,
            "initial_index_response": _response_summary(initial),
            "checks": checks,
        }

    current = initial
    payload = current.get("payload") or {}
    if payload.get("state") not in {"ready", "failed"}:
        current = _poll_phase14_index_status(
            base_url,
            video_id,
            timeout_seconds=timeout_seconds,
            poll_interval_seconds=poll_interval_seconds,
            max_wait_seconds=max_wait_seconds,
        )
        current_error = _response_error(current)
        if current_error is not None:
            return {
                "case_id": case_id,
                "video_id": video_id,
                "initial_index_http_status": initial.get("http_status"),
                "status": (
                    "transport_error"
                    if current.get("transport_error") or current.get("parse_error")
                    else "http_error"
                ),
                "failure": current_error,
                "initial_index_response": _response_summary(initial),
                "index_status_response": _response_summary(current),
                "checks": checks,
            }
        payload = current.get("payload") or {}

    if payload.get("state") != "ready" or payload.get("ready") is not True:
        return {
            "case_id": case_id,
            "video_id": video_id,
            "initial_index_http_status": initial.get("http_status"),
            "status": "index_failure",
            "state": payload.get("state"),
            "error_code": payload.get("error_code"),
            "error_message": payload.get("error_message"),
            "initial_index_response": _response_summary(initial),
            "index_status_response": _response_summary(current),
            "checks": [
                _check(
                    "index_ready",
                    False,
                    f"Expected ready; got state={payload.get('state')!r}.",
                )
            ],
        }

    video_store = VECTOR_STORE_ROOT / video_id
    missing_files = [
        name for name in REQUIRED_FILES if not (video_store / name).is_file()
    ]
    checks.append(_check(
        "persisted_index_files",
        not missing_files,
        "All FAISS and metadata files exist."
        if not missing_files else "Missing: " + ", ".join(missing_files),
    ))
    if missing_files:
        return {
            "case_id": case_id,
            "video_id": video_id,
            "initial_index_http_status": initial.get("http_status"),
            "status": "quality_failure",
            "checks": checks,
        }

    try:
        metadata = json.loads(
            (video_store / "metadata.json").read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError) as error:
        return {
            "case_id": case_id,
            "video_id": video_id,
            "initial_index_http_status": initial.get("http_status"),
            "status": "quality_failure",
            "failure": f"Could not read index metadata: {error}",
            "checks": checks,
        }
    if not isinstance(metadata, dict):
        return {
            "case_id": case_id,
            "video_id": video_id,
            "initial_index_http_status": initial.get("http_status"),
            "status": "quality_failure",
            "failure": "Index metadata must be a JSON object.",
            "checks": checks,
        }

    expected_language = case["expected_language_code"]
    actual_language = metadata.get("transcript_language_code")
    actual_language_base = (
        actual_language.lower().split("-", 1)[0]
        if isinstance(actual_language, str) else None
    )
    checks.append(_check(
        "selected_language",
        actual_language_base == expected_language,
        f"Expected base language {expected_language}; observed {actual_language!r}.",
    ))

    expected_generated = case["expected_generated"]
    actual_generated = metadata.get("transcript_generated")
    checks.append(_check(
        "caption_track_variant",
        actual_generated is expected_generated,
        f"Expected transcript_generated={expected_generated}; observed {actual_generated!r}.",
    ))

    requested_languages_ok = metadata.get("requested_languages") == languages
    checks.append(_check(
        "requested_language_preferences",
        requested_languages_ok,
        f"Expected {languages}; observed {metadata.get('requested_languages')!r}.",
    ))

    transcript_source = metadata.get("transcript_source")
    checks.append(_check(
        "browser_caption_source",
        transcript_source == "youtube_browser_captions",
        f"Expected youtube_browser_captions; observed {transcript_source!r}.",
    ))

    fingerprint = metadata.get("transcript_fingerprint")
    fingerprint_ok = (
        isinstance(fingerprint, str)
        and FINGERPRINT_PATTERN.fullmatch(fingerprint) is not None
    )
    checks.append(_check(
        "transcript_fingerprint",
        fingerprint_ok,
        "A valid SHA-256 transcript fingerprint is persisted."
        if fingerprint_ok else "The transcript fingerprint is missing or malformed.",
    ))

    acquisition_method = metadata.get("transcript_acquisition_method")
    checks.append(_check(
        "browser_acquisition_method",
        acquisition_method in ACQUISITION_METHODS,
        f"Observed acquisition method: {acquisition_method!r}.",
    ))

    stats = {
        key: metadata.get(key)
        for key in (
            "chunk_count",
            "transcript_segment_count",
            "transcript_character_count",
            "transcript_timeline_start_seconds",
            "transcript_timeline_end_seconds",
            "transcript_timeline_span_seconds",
        )
    }
    numeric_timeline_values = (
        stats["transcript_timeline_start_seconds"],
        stats["transcript_timeline_end_seconds"],
        stats["transcript_timeline_span_seconds"],
    )
    stats_ok = (
        type(stats["chunk_count"]) is int and stats["chunk_count"] > 0
        and type(stats["transcript_segment_count"]) is int
        and stats["transcript_segment_count"] > 0
        and type(stats["transcript_character_count"]) is int
        and stats["transcript_character_count"] > 0
        and all(
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(float(value))
            for value in numeric_timeline_values
        )
        and float(stats["transcript_timeline_start_seconds"]) >= 0
        and float(stats["transcript_timeline_end_seconds"])
            > float(stats["transcript_timeline_start_seconds"])
        and float(stats["transcript_timeline_span_seconds"]) > 0
        and math.isclose(
            float(stats["transcript_timeline_span_seconds"]),
            float(stats["transcript_timeline_end_seconds"])
            - float(stats["transcript_timeline_start_seconds"]),
            rel_tol=1e-9,
            abs_tol=1e-6,
        )
    )
    checks.append(_check(
        "transcript_statistics",
        stats_ok,
        "Non-empty segment, character, chunk and timeline statistics are present."
        if stats_ok else f"Missing or invalid transcript statistics: {stats}.",
    ))

    staged_transcript = None
    staged_error = None
    try:
        staged_transcript = load_browser_transcript(video_id)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        staged_error = str(error)
    staged_present = staged_transcript is not None
    checks.append(_check(
        "staged_browser_transcript",
        staged_present,
        "The validated browser transcript cache is present."
        if staged_present else f"Staged browser transcript is absent or invalid: {staged_error or 'not found'}.",
    ))
    if staged_present:
        staged_fingerprint_ok = (
            staged_transcript.fingerprint == fingerprint
            and staged_transcript.language_code.lower().split("-", 1)[0]
                == expected_language
            and staged_transcript.is_generated is expected_generated
            and staged_transcript.acquisition_method == acquisition_method
        )
        checks.append(_check(
            "staged_indexed_provenance_match",
            staged_fingerprint_ok,
            "Staged caption fingerprint, language, track variant and acquisition method match the ready index."
            if staged_fingerprint_ok else "Staged caption provenance differs from the ready index metadata.",
        ))
        if stats_ok:
            staged_snippets = staged_transcript.snippets
            staged_segment_count = len(staged_snippets)
            staged_character_count = sum(len(item.text) for item in staged_snippets)
            staged_start = min(float(item.start) for item in staged_snippets)
            staged_end = max(
                float(item.start) + float(item.duration) for item in staged_snippets
            )
            staged_stats_match = (
                staged_segment_count == stats["transcript_segment_count"]
                and staged_character_count == stats["transcript_character_count"]
                and math.isclose(
                    staged_start,
                    float(stats["transcript_timeline_start_seconds"]),
                    rel_tol=1e-9,
                    abs_tol=1e-6,
                )
                and math.isclose(
                    staged_end,
                    float(stats["transcript_timeline_end_seconds"]),
                    rel_tol=1e-9,
                    abs_tol=1e-6,
                )
            )
        else:
            staged_stats_match = False
        checks.append(_check(
            "staged_indexed_transcript_statistics",
            staged_stats_match,
            "Staged caption segment, character and timeline statistics match the ready index."
            if staged_stats_match else "Staged caption statistics differ from or cannot be checked against the ready index metadata.",
        ))

    observed_timeline_class = None
    if stats_ok:
        observed_timeline_class = classify_transcript_timeline(
            float(stats["transcript_timeline_span_seconds"])
        )
    checks.append(_check(
        "timeline_class",
        observed_timeline_class == case["expected_timeline_class"],
        f"Expected {case['expected_timeline_class']}; observed {observed_timeline_class!r}.",
    ))

    embedding_ok = metadata.get("embedding_model") == EXPECTED_EMBEDDING_MODEL
    checks.append(_check(
        "frozen_embedding_model",
        embedding_ok,
        f"Expected {EXPECTED_EMBEDDING_MODEL}; observed {metadata.get('embedding_model')!r}.",
    ))
    chunking_ok = (
        metadata.get("chunk_size") == CHUNK_SIZE
        and metadata.get("chunk_overlap") == CHUNK_OVERLAP
    )
    checks.append(_check(
        "chunking_configuration",
        chunking_ok,
        f"Expected chunk_size/chunk_overlap={CHUNK_SIZE}/{CHUNK_OVERLAP}; "
        f"observed {metadata.get('chunk_size')}/{metadata.get('chunk_overlap')}.",
    ))

    all_metadata_checks = all(check["passed"] for check in checks)
    repeat_result: dict[str, Any] | None = None
    if all_metadata_checks:
        before_hashes = {
            name: _sha256(video_store / name) for name in REQUIRED_FILES
        }
        repeated = _request_with_rate_limit_retry(
            base_url,
            "/index",
            method="POST",
            payload={"video_id": video_id, "languages": languages},
            timeout_seconds=timeout_seconds,
        )
        repeated_payload = repeated.get("payload") or {}
        repeat_error = _response_error(repeated)
        reuse_ok = _is_confirmed_index_reuse(repeated)
        after_hashes = {
            name: _sha256(video_store / name) for name in REQUIRED_FILES
        }
        hashes_unchanged = before_hashes == after_hashes
        checks.append(_check(
            "repeat_index_reuse",
            reuse_ok and hashes_unchanged,
            "Second POST /index returned ready/reuse and all persisted file hashes were unchanged."
            if reuse_ok and hashes_unchanged
            else "Repeat indexing did not prove ready/reuse with unchanged persisted files.",
        ))
        repeat_result = {
            **_response_summary(repeated),
            "failure": repeat_error,
            "persisted_files_unchanged": hashes_unchanged,
        }

    characters_per_minute = None
    if stats_ok:
        span_minutes = float(stats["transcript_timeline_span_seconds"]) / 60.0
        if span_minutes > 0:
            characters_per_minute = round(
                float(stats["transcript_character_count"]) / span_minutes, 2
            )

    failed = [check for check in checks if not check["passed"]]
    return {
        "case_id": case_id,
        "video_id": video_id,
        "initial_index_http_status": initial.get("http_status"),
        "video_title": case["video_title"],
        "channel_name": case["channel_name"],
        "channel_id": case["channel_id"],
        "content_domain": case["content_domain"],
        "speaking_style": case["speaking_style"],
        "accent_or_variety": case["accent_or_variety"],
        "expected_language_code": expected_language,
        "expected_generated": expected_generated,
        "expected_timeline_class": case["expected_timeline_class"],
        "observed_timeline_class": observed_timeline_class,
        "transcript_source": transcript_source,
        "transcript_fingerprint": fingerprint,
        "transcript_acquisition_method": acquisition_method,
        "transcript_metadata": stats,
        "characters_per_minute": characters_per_minute,
        "initial_index_response": _response_summary(initial),
        "index_status_response": _response_summary(current),
        "repeat_index_response": repeat_result,
        "status": "success" if not failed else "quality_failure",
        "failed_checks": [check["name"] for check in failed],
        "checks": checks,
    }


def run_corpus(
    *,
    manifest_path: Path,
    output_path: Path,
    base_url: str,
    timeout_seconds: float,
    poll_interval_seconds: float,
    max_wait_seconds: float,
) -> dict[str, Any]:
    if RAG_INDEX_NAMESPACE != REQUIRED_NAMESPACE:
        raise RuntimeError(
            f"Phase 14.1 requires RAG_INDEX_NAMESPACE={REQUIRED_NAMESPACE!r}; "
            f"observed {RAG_INDEX_NAMESPACE!r}."
        )
    if EMBEDDING_MODEL != EXPECTED_EMBEDDING_MODEL:
        raise RuntimeError(
            f"Phase 14.1 requires embedding model {EXPECTED_EMBEDDING_MODEL!r}; "
            f"observed {EMBEDDING_MODEL!r}."
        )

    try:
        runner_sha = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout
    except (OSError, subprocess.SubprocessError) as error:
        raise RuntimeError(f"Could not verify the Git runner state: {error}") from error
    if dirty.strip():
        raise RuntimeError(
            "The working tree must be clean before the live corpus run. "
            "Commit the verified manifest before executing acceptance."
        )

    raw_manifest = manifest_path.read_bytes()
    manifest = json.loads(raw_manifest.decode("utf-8"))
    cases = validate_manifest(manifest)
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite an existing report: {output_path}")

    results = [
        _case_result(
            case,
            base_url=base_url,
            timeout_seconds=timeout_seconds,
            poll_interval_seconds=poll_interval_seconds,
            max_wait_seconds=max_wait_seconds,
        )
        for case in cases
    ]

    successful = [item for item in results if item["status"] == "success"]
    failed = [item for item in results if item["status"] != "success"]
    language_counts = Counter(item["expected_language_code"] for item in successful)
    track_counts: dict[str, Counter[str]] = defaultdict(Counter)
    timeline_counts: dict[str, Counter[str]] = defaultdict(Counter)
    acquisition_counts: dict[str, Counter[str]] = defaultdict(Counter)
    domain_counts = Counter(item["content_domain"] for item in successful)
    speaking_styles = Counter(item["speaking_style"] for item in successful)

    for item in successful:
        language = item["expected_language_code"]
        track = (
            "youtube_auto_generated"
            if item["expected_generated"] else "youtube_publisher_uploaded"
        )
        track_counts[language][track] += 1
        timeline = item.get("observed_timeline_class")
        if timeline:
            timeline_counts[language][timeline] += 1
        method = item.get("transcript_acquisition_method")
        if method:
            acquisition_counts[language][method] += 1

    missing_coverage: list[str] = []
    for language in LANGUAGES:
        if language_counts[language] != 10:
            missing_coverage.append(
                f"{language}: expected 10 successful cases, got {language_counts[language]}."
            )
        if track_counts[language]["youtube_auto_generated"] != 5:
            missing_coverage.append(
                f"{language}: expected 5 auto-generated caption tracks."
            )
        if track_counts[language]["youtube_publisher_uploaded"] != 5:
            missing_coverage.append(
                f"{language}: expected 5 publisher-uploaded caption tracks."
            )
        for timeline, expected_count in TIMELINE_COUNTS_PER_LANGUAGE.items():
            if timeline_counts[language][timeline] != expected_count:
                missing_coverage.append(
                    f"{language}: expected {expected_count} {timeline} timelines; "
                    f"got {timeline_counts[language][timeline]}."
                )
        for method in ACQUISITION_METHODS:
            if acquisition_counts[language][method] < 2:
                missing_coverage.append(
                    f"{language}: expected at least 2 {method} captures; "
                    f"got {acquisition_counts[language][method]}."
                )

    for domain in CONTENT_DOMAINS:
        if domain_counts[domain] != 5:
            missing_coverage.append(
                f"{domain}: expected 5 successful videos; got {domain_counts[domain]}."
            )
    if len(speaking_styles) < 4:
        missing_coverage.append("Expected at least four speaking styles in successful cases.")

    report = {
        "report_schema_version": "1.0.0",
        "report_id": "phase14_1_unseen_video_corpus_v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "backend_base_url": base_url.rstrip("/"),
        "rag_index_namespace": RAG_INDEX_NAMESPACE,
        "embedding_model": EMBEDDING_MODEL,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "runner_commit": runner_sha,
        "working_tree_clean": True,
        "manifest_path": str(manifest_path),
        "manifest_sha256": hashlib.sha256(raw_manifest).hexdigest(),
        "target_case_count": 30,
        "cases_attempted": len(results),
        "cases_succeeded": len(successful),
        "cases_failed": len(failed),
        "unique_channel_count": len({
            item["channel_id"] for item in successful
        }),
        "caption_track_counts_by_language": {
            language: dict(track_counts[language]) for language in LANGUAGES
        },
        "timeline_counts_by_language": {
            language: dict(timeline_counts[language]) for language in LANGUAGES
        },
        "acquisition_method_counts_by_language": {
            language: dict(acquisition_counts[language]) for language in LANGUAGES
        },
        "content_domain_counts": dict(domain_counts),
        "speaking_style_counts": dict(speaking_styles),
        "missing_required_coverage": missing_coverage,
        "required_coverage_passed": not missing_coverage,
        "quality_passed": not failed and not missing_coverage,
        "results": results,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the isolated Phase 14.1 unseen-video indexing corpus."
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--poll-interval", type=float, default=2.0)
    parser.add_argument("--max-wait-seconds", type=float, default=600.0)
    args = parser.parse_args()
    if args.timeout <= 0 or args.poll_interval <= 0 or args.max_wait_seconds <= 0:
        parser.error("Timeout and polling values must be greater than zero.")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    output_path = args.output or (
        REPORT_DIRECTORY / f"phase14_1_unseen_video_corpus_{stamp}.json"
    )
    report = run_corpus(
        manifest_path=args.manifest,
        output_path=output_path,
        base_url=args.base_url,
        timeout_seconds=args.timeout,
        poll_interval_seconds=args.poll_interval,
        max_wait_seconds=args.max_wait_seconds,
    )
    print(json.dumps({
        "report_path": str(output_path),
        "cases_attempted": report["cases_attempted"],
        "cases_succeeded": report["cases_succeeded"],
        "cases_failed": report["cases_failed"],
        "unique_channel_count": report["unique_channel_count"],
        "missing_required_coverage": report["missing_required_coverage"],
        "quality_passed": report["quality_passed"],
    }, ensure_ascii=False, indent=2))
    return 0 if report["quality_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
