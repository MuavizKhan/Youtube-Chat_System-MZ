import json

import pytest

from scripts import phase14_2_browser_lifecycle_smoke as smoke


def test_capture_preferences_accepts_exact_supported_identity():
    assert smoke._capture_preferences({
        "case_id": "TEST01",
        "video_id": "AbCdEfGhIjK",
        "language": "ar",
        "generated": False,
        "method": "youtube_transcript_panel",
    }) == {
        "language": "ar",
        "generated": False,
        "acquisition_method": "youtube_transcript_panel",
    }


@pytest.mark.parametrize(
    "case",
    [
        {
            "video_id": "AbCdEfGhIjK",
            "language": "ur",
            "generated": False,
            "method": "youtube_transcript_panel",
        },
        {
            "video_id": "AbCdEfGhIjK",
            "language": "ar",
            "generated": "false",
            "method": "youtube_transcript_panel",
        },
        {
            "video_id": "AbCdEfGhIjK",
            "language": "ar",
            "generated": False,
            "method": "unsupported_route",
        },
        {
            "video_id": "bad",
            "language": "ar",
            "generated": False,
            "method": "youtube_transcript_panel",
        },
    ],
)
def test_capture_preferences_fail_closed_on_invalid_identity(case):
    with pytest.raises(ValueError):
        smoke._capture_preferences(case)


def test_stage_backup_restore_preserves_existing_phase14_1_bytes(monkeypatch, tmp_path):
    video_id = "AbCdEfGhIjK"
    original = json.dumps(
        {
            "video_id": video_id,
            "fingerprint": "a" * 64,
            "snippets": [{"text": "private original caption", "start": 0, "duration": 1}],
        },
        ensure_ascii=False,
    ).encode("utf-8")
    monkeypatch.setattr(smoke, "BROWSER_TRANSCRIPT_DIRECTORY", tmp_path)
    path = tmp_path / f"{video_id}.json"
    path.write_bytes(original)

    backup = smoke._snapshot_stage(video_id)
    assert backup.original_fingerprint == "a" * 64

    path.write_text(
        json.dumps({
            "video_id": video_id,
            "fingerprint": "b" * 64,
            "snippets": [{"text": "new test capture", "start": 0, "duration": 1}],
        }),
        encoding="utf-8",
    )

    smoke._restore_stage(backup)
    assert path.read_bytes() == original


def test_stage_restore_removes_new_temporary_stage_file(monkeypatch, tmp_path):
    video_id = "ZyXwVuTsRqP"
    monkeypatch.setattr(smoke, "BROWSER_TRANSCRIPT_DIRECTORY", tmp_path)

    backup = smoke._snapshot_stage(video_id)
    path = tmp_path / f"{video_id}.json"
    path.write_text('{"video_id":"ZyXwVuTsRqP"}', encoding="utf-8")

    smoke._restore_stage(backup)
    assert not path.exists()


def test_safe_preparation_diagnostic_drops_raw_and_untrusted_fields():
    diagnostic = {
        "preparation": {
            "status": "accepted",
            "error_code": None,
            "extension_version": "1.5.26",
            "background_build_id": "phase14-2-tab-scoped-index-preparation-r1",
            "runtime_error": None,
            "transcript_text": "DO_NOT_REPORT_TRANSCRIPT_SENTINEL",
            "timedtext_url": "https://example.invalid/?pot=SECRET",
            "request_body": {"secret": "SECRET"},
        }
    }

    safe = smoke._safe_preparation(diagnostic)
    serialized = json.dumps(safe)

    assert safe["status"] == "accepted"
    assert "DO_NOT_REPORT_TRANSCRIPT_SENTINEL" not in serialized
    assert "example.invalid" not in serialized
    assert "SECRET" not in serialized
