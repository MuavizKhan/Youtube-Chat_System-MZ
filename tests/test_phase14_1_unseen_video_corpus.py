import subprocess
import sys
from pathlib import Path

import pytest

from scripts import phase11_0_unseen_video_smoke as smoke_runner
from scripts import phase14_1_unseen_video_corpus as corpus_runner
from scripts.phase14_1_unseen_video_corpus import (
    CONTENT_DOMAINS,
    validate_manifest,
)


def make_manifest():
    cases = []
    timeline_order = [
        "short", "medium", "long",
        "short", "medium", "long",
        "short", "medium", "medium", "long",
    ]
    styles = [
        "lecture_tutorial",
        "interview_podcast",
        "panel_discussion",
        "news_presentation",
    ]
    index = 0
    for language in ("en", "hi", "ar"):
        for position in range(10):
            index += 1
            video_id = f"T{index:010d}"
            cases.append({
                "case_id": f"U14-{index:02d}",
                "candidate_status": "accepted",
                "caption_verified_in_player": True,
                "video_id": video_id,
                "video_url": f"https://www.youtube.com/watch?v={video_id}",
                "video_title": f"Test video {index}",
                "channel_name": f"Test channel {index // 2}",
                "channel_id": f"UC{index // 2:010d}",
                "languages": [language],
                "expected_language_code": language,
                "expected_generated": position % 2 == 0,
                "expected_timeline_class": timeline_order[position],
                "content_domain": CONTENT_DOMAINS[(index - 1) % 6],
                "speaking_style": styles[position % len(styles)],
                "accent_or_variety": "not_assessed",
                "caption_track_label": f"{language} captions",
                "verification_date": "2026-12-16",
                "verification_notes": "Synthetic validator fixture; not a real candidate.",
            })
    return {
        "schema_version": "1.0.0",
        "dataset_id": "phase14_1_unseen_video_corpus_v1",
        "manifest_status": "ready_for_acceptance",
        "cases": cases,
    }


def test_validate_manifest_accepts_complete_balanced_corpus():
    assert len(validate_manifest(make_manifest())) == 30


def test_validate_manifest_rejects_intake_template():
    manifest = make_manifest()
    manifest["manifest_status"] = "candidate_intake_template"
    with pytest.raises(ValueError, match="not ready"):
        validate_manifest(manifest)


def test_validate_manifest_rejects_duplicate_video_ids():
    manifest = make_manifest()
    manifest["cases"][1]["video_id"] = manifest["cases"][0]["video_id"]
    manifest["cases"][1]["video_url"] = manifest["cases"][0]["video_url"]
    with pytest.raises(ValueError, match="duplicate video_id"):
        validate_manifest(manifest)


def test_validate_manifest_rejects_existing_benchmark_video():
    from Backend.rag_system.benchmark_registry import VIDEO_BENCHMARKS

    manifest = make_manifest()
    protected_id = next(iter(VIDEO_BENCHMARKS))
    manifest["cases"][0]["video_id"] = protected_id
    manifest["cases"][0]["video_url"] = (
        f"https://www.youtube.com/watch?v={protected_id}"
    )
    with pytest.raises(ValueError, match="frozen benchmark, smoke, or Phase 14.0 validation"):
        validate_manifest(manifest)


def test_validate_manifest_rejects_phase11_smoke_video():
    manifest = make_manifest()
    manifest["cases"][0]["video_id"] = "k1vQz0Pedfs"
    manifest["cases"][0]["video_url"] = "https://www.youtube.com/watch?v=k1vQz0Pedfs"
    with pytest.raises(ValueError, match="frozen benchmark, smoke, or Phase 14.0 validation"):
        validate_manifest(manifest)



@pytest.mark.parametrize("video_id", ["YcAYmIFtA0o", "OlLEyrOHiM8"])
def test_validate_manifest_rejects_phase14_overview_validation_videos(video_id):
    manifest = make_manifest()
    manifest["cases"][0]["video_id"] = video_id
    manifest["cases"][0]["video_url"] = f"https://www.youtube.com/watch?v={video_id}"
    with pytest.raises(ValueError, match="frozen benchmark, smoke, or Phase 14.0 validation"):
        validate_manifest(manifest)


def test_validate_manifest_rejects_language_matrix_mismatch():
    manifest = make_manifest()
    manifest["cases"][0]["expected_language_code"] = "hi"
    manifest["cases"][0]["languages"] = ["hi"]
    with pytest.raises(ValueError, match="Expected 10 en videos"):
        validate_manifest(manifest)


def test_validate_manifest_rejects_incorrect_timeline_distribution():
    manifest = make_manifest()
    manifest["cases"][0]["expected_timeline_class"] = "long"
    with pytest.raises(ValueError, match="expected timeline counts"):
        validate_manifest(manifest)


def test_validate_manifest_rejects_channel_overrepresentation():
    manifest = make_manifest()
    shared_channel = manifest["cases"][0]["channel_id"]
    for index in (2, 3):
        manifest["cases"][index]["channel_id"] = shared_channel
    with pytest.raises(ValueError, match="at least 15 distinct channels"):
        validate_manifest(manifest)


def test_runner_exposes_documented_direct_script_invocation():
    project_root = Path(__file__).resolve().parents[1]
    runner = project_root / "scripts" / "phase14_1_unseen_video_corpus.py"
    completed = subprocess.run(
        [sys.executable, str(runner), "--help"],
        cwd=project_root,
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stderr
    assert "--manifest" in completed.stdout
    assert "--max-wait-seconds" in completed.stdout

def test_rate_limit_retry_honors_retry_after_and_records_retry_count(monkeypatch):
    responses = iter([
        {
            "http_status": 429,
            "payload": {"detail": "rate limited"},
            "retry_after": "2",
        },
        {
            "http_status": 200,
            "payload": {"state": "ready", "ready": True},
            "retry_after": None,
        },
    ])
    delays = []
    calls = []

    def fake_request(*args, **kwargs):
        calls.append((args, kwargs))
        return next(responses)

    monkeypatch.setattr(corpus_runner, "_api_request", fake_request)
    monkeypatch.setattr(corpus_runner.time, "sleep", delays.append)

    result = corpus_runner._request_with_rate_limit_retry(
        "http://localhost:8000",
        "/index",
        method="POST",
        payload={"video_id": "abcdefghijk", "languages": ["en"]},
        timeout_seconds=5,
    )

    assert len(calls) == 2
    assert delays == [3.0]  # Retry-After plus the one-second safety buffer.
    assert result["http_status"] == 200
    assert result["rate_limit_retries"] == 1
    assert result["rate_limit_retry_wait_seconds"] == 3.0


def test_rate_limit_retry_is_bounded_and_returns_http_429(monkeypatch):
    calls = []
    delays = []

    def fake_request(*args, **kwargs):
        calls.append((args, kwargs))
        return {
            "http_status": 429,
            "payload": {"detail": "rate limited"},
            "retry_after": "0",
        }

    monkeypatch.setattr(corpus_runner, "_api_request", fake_request)
    monkeypatch.setattr(corpus_runner.time, "sleep", delays.append)

    result = corpus_runner._request_with_rate_limit_retry(
        "http://localhost:8000",
        "/index",
        method="POST",
        payload={"video_id": "abcdefghijk", "languages": ["en"]},
        timeout_seconds=5,
    )

    assert len(calls) == corpus_runner.MAX_HTTP_429_RETRIES + 1
    assert len(delays) == corpus_runner.MAX_HTTP_429_RETRIES
    assert all(delay == 1.0 for delay in delays)  # Retry-After 0 plus safety buffer.
    assert result["http_status"] == 429
    assert result["rate_limit_retries"] == corpus_runner.MAX_HTTP_429_RETRIES
    assert "persisted after" in result["http_error"]


def test_initial_http_429_never_polls_and_cannot_accept_stale_ready_job(monkeypatch):
    calls = []

    def fake_request(*args, **kwargs):
        calls.append((args, kwargs))
        # Deliberately return an old-looking ready payload with HTTP 429.
        return {
            "http_status": 429,
            "payload": {"state": "ready", "ready": True, "action": "reuse"},
            "retry_after": "0",
        }

    def unexpected_poll(*args, **kwargs):
        pytest.fail("A failed initial POST must not poll a possibly stale index job.")

    monkeypatch.setattr(corpus_runner, "_api_request", fake_request)
    monkeypatch.setattr(corpus_runner.time, "sleep", lambda _delay: None)
    monkeypatch.setattr(corpus_runner, "_poll_phase14_index_status", unexpected_poll)

    result = corpus_runner._case_result(
        {
            "case_id": "U14-TEST",
            "video_id": "abcdefghijk",
            "languages": ["en"],
        },
        base_url="http://localhost:8000",
        timeout_seconds=5,
        poll_interval_seconds=0.01,
        max_wait_seconds=0.1,
    )

    assert result["status"] == "http_error"
    assert result["initial_index_response"]["http_status"] == 429
    assert result["initial_index_response"]["rate_limit_retries"] == (
        corpus_runner.MAX_HTTP_429_RETRIES
    )
    assert len(calls) == corpus_runner.MAX_HTTP_429_RETRIES + 1


def test_repeat_index_reuse_requires_successful_http_status():
    rate_limited_ready_body = {
        "http_status": 429,
        "payload": {"state": "ready", "ready": True, "action": "reuse"},
        "rate_limit_retries": 3,
    }
    successful_reuse = {
        "http_status": 200,
        "payload": {"state": "ready", "ready": True, "action": "reuse"},
    }

    assert not corpus_runner._is_confirmed_index_reuse(rate_limited_ready_body)
    assert corpus_runner._is_confirmed_index_reuse(successful_reuse)
    assert corpus_runner._response_summary(rate_limited_ready_body)["http_status"] == 429


def test_api_response_preserves_http_retry_after_header(monkeypatch):
    from email.message import Message
    from io import BytesIO
    from urllib.error import HTTPError
    from urllib.request import Request

    headers = Message()
    headers["Retry-After"] = "7"
    error = HTTPError(
        "http://localhost:8000/index",
        429,
        "Too Many Requests",
        headers,
        BytesIO(b'{"detail":"rate limited"}'),
    )

    def raise_rate_limit(*args, **kwargs):
        raise error

    monkeypatch.setattr(smoke_runner, "urlopen", raise_rate_limit)
    response = smoke_runner._read_json_response(
        Request("http://localhost:8000/index", method="POST"),
        timeout_seconds=5,
    )

    assert response["http_status"] == 429
    assert response["retry_after"] == "7"
    assert response["payload"] == {"detail": "rate limited"}

def test_rate_limit_retry_defers_instead_of_retrying_before_long_retry_after(monkeypatch):
    calls = []
    delays = []

    def fake_request(*args, **kwargs):
        calls.append((args, kwargs))
        return {
            "http_status": 429,
            "payload": {"detail": "rate limited"},
            "retry_after": "130",
        }

    monkeypatch.setattr(corpus_runner, "_api_request", fake_request)
    monkeypatch.setattr(corpus_runner.time, "sleep", delays.append)

    result = corpus_runner._request_with_rate_limit_retry(
        "http://localhost:8000",
        "/index",
        method="POST",
        payload={"video_id": "abcdefghijk", "languages": ["en"]},
        timeout_seconds=5,
    )

    assert len(calls) == 1
    assert delays == []
    assert result["http_status"] == 429
    assert "not retried early" in result["http_error"]

