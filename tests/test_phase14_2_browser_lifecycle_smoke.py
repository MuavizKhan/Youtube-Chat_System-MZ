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


def test_stage_backup_restore_preserves_existing_phase14_1_bytes(
    monkeypatch,
    tmp_path,
):
    video_id = "AbCdEfGhIjK"
    monkeypatch.setattr(smoke, "RAG_INDEX_NAMESPACE", "phase14-2-browser-lifecycle-stage-test1")
    monkeypatch.setattr(smoke, "BROWSER_TRANSCRIPT_DIRECTORY", tmp_path)
    original = json.dumps(
        {
            "video_id": video_id,
            "fingerprint": "a" * 64,
            "snippets": [{"text": "private original caption", "start": 0, "duration": 1}],
        },
        ensure_ascii=False,
    ).encode("utf-8")
    path = tmp_path / f"{video_id}.json"
    path.write_bytes(original)

    backup = smoke._snapshot_stage(video_id)
    assert backup.original_fingerprint == "a" * 64
    assert backup.backup_path.is_file()
    assert not path.exists()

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
    assert not backup.backup_path.exists()
    assert not backup.backup_path.parent.exists()
    assert not (tmp_path / ".phase14-2-restore").exists()

def test_stage_restore_removes_new_temporary_stage_file(monkeypatch, tmp_path):
    video_id = "ZyXwVuTsRqP"
    monkeypatch.setattr(smoke, "RAG_INDEX_NAMESPACE", "phase14-2-browser-lifecycle-stage-test2")
    monkeypatch.setattr(smoke, "BROWSER_TRANSCRIPT_DIRECTORY", tmp_path)

    backup = smoke._snapshot_stage(video_id)
    path = tmp_path / f"{video_id}.json"
    path.write_text('{"video_id":"ZyXwVuTsRqP"}', encoding="utf-8")

    smoke._restore_stage(backup)
    assert not path.exists()
    assert not backup.backup_path.exists()

def test_safe_preparation_diagnostic_drops_raw_and_untrusted_fields():
    diagnostic = {
        "preparation": {
            "status": "accepted",
            "error_code": None,
            "extension_version": "1.5.27",
            "background_build_id": "phase14-2-final-acceptance-20261229-r1",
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

def test_safe_preparation_retains_track_mismatch_evidence_without_raw_payloads():
    diagnostic = {
        "preparation": {
            "status": "failed",
            "error_code": "TRANSCRIPT_PANEL_TRACK_MISMATCH",
            "extension_version": "1.5.28",
            "background_build_id": "phase14-2-final-acceptance-20261229-r2",
            "browser_diagnostic": {
                "stage": "capture",
                "code": "TRANSCRIPT_PANEL_TRACK_MISMATCH",
                "browser_diagnostic": {
                "reason": "modern_panel_selected_track_mismatch",
                "requested_language": "hi",
                "requested_generated": False,
                "requested_track_vss_id": ".hi",
                "selected_track_vss_id": ".en",
                "selected_track_evidence": [
                    {
                        "language_code": "en",
                        "track_kind": "standard",
                        "source": "selected_track_node",
                    }
                ],
                "panel_visible": True,
                "player_set_option_available": True,
                "player_get_option_available": True,
                "player_selection_attempted": True,
                "panel_segment_counts": {"modern": 0, "legacy": 18},
                "player_selected_track_match": {
                    "language_code": "hi",
                    "kind": "standard",
                    "vss_id": ".hi",
                    "label": "Hindi",
                },
                "panel_api_attempt": {
                    "reason": "modern_panel_selected_track_mismatch",
                    "selected_track_vss_id": ".en",
                    "request_body": {"secret": "DO_NOT_REPORT_SECRET"},
                },
                "track_validation": {
                    "status": "failed",
                    "witness_video_matches": True,
                    "witness_language_matches": True,
                    "witness_variant_matches": True,
                    "ordered_text_alignment_matches": False,
                    "panel_shingle_coverage": 0.91,
                    "transcript_text": "DO_NOT_REPORT_TRANSCRIPT_SENTINEL",
                },
                "timedtext_url": "https://example.invalid/?pot=SECRET",
                "cookies": "DO_NOT_REPORT_COOKIE",
                "raw_response": "DO_NOT_REPORT_RAW_RESPONSE",
                },
            },
            "transcript_text": "DO_NOT_REPORT_TRANSCRIPT_SENTINEL",
        }
    }

    safe = smoke._safe_preparation(diagnostic)
    serialized = json.dumps(safe)

    assert safe["error_code"] == "TRANSCRIPT_PANEL_TRACK_MISMATCH"
    wrapper = safe["browser_diagnostic"]
    assert wrapper["stage"] == "capture"
    assert wrapper["code"] == "TRANSCRIPT_PANEL_TRACK_MISMATCH"
    panel_diagnostic = wrapper["browser_diagnostic"]
    assert panel_diagnostic["reason"] == "modern_panel_selected_track_mismatch"
    assert panel_diagnostic["requested_language"] == "hi"
    assert panel_diagnostic["requested_generated"] is False
    assert panel_diagnostic["requested_track_vss_id"] == ".hi"
    assert panel_diagnostic["selected_track_vss_id"] == ".en"
    assert panel_diagnostic["selected_track_evidence"] == [
        {
            "language_code": "en",
            "track_kind": "standard",
            "source": "selected_track_node",
        }
    ]
    assert panel_diagnostic["panel_visible"] is True
    assert panel_diagnostic["player_selection_attempted"] is True
    assert panel_diagnostic["panel_segment_counts"] == {
        "modern": 0,
        "legacy": 18,
    }
    assert panel_diagnostic["player_selected_track_match"] == {
        "language_code": "hi",
        "kind": "standard",
        "vss_id": ".hi",
        "label": "Hindi",
    }
    assert panel_diagnostic["track_validation"]["ordered_text_alignment_matches"] is False
    assert panel_diagnostic["track_validation"]["panel_shingle_coverage"] == 0.91
    for forbidden in (
        "DO_NOT_REPORT_SECRET",
        "DO_NOT_REPORT_TRANSCRIPT_SENTINEL",
        "DO_NOT_REPORT_COOKIE",
        "DO_NOT_REPORT_RAW_RESPONSE",
        "example.invalid",
        "timedtext_url",
        "request_body",
        "raw_response",
    ):
        assert forbidden not in serialized


def test_restore_pending_stage_backup_recovers_original_file(monkeypatch, tmp_path):
    video_id = "LmNoPqRsTuv"
    namespace = "phase14-2-browser-lifecycle-test1"
    monkeypatch.setattr(smoke, "RAG_INDEX_NAMESPACE", namespace)
    monkeypatch.setattr(smoke, "BROWSER_TRANSCRIPT_DIRECTORY", tmp_path)
    backup_dir = tmp_path / ".phase14-2-restore" / namespace
    backup_dir.mkdir(parents=True)
    backup_path = backup_dir / f"{video_id}.json"
    destination = tmp_path / f"{video_id}.json"
    original = b'{"video_id":"LmNoPqRsTuv","fingerprint":"' + b"a" * 64 + b'"}'
    backup_path.write_bytes(original)

    restored = smoke._restore_pending_stage_backups_after_terminal_confirmation(
        {video_id}
    )

    assert restored == [video_id]
    assert destination.read_bytes() == original
    assert not backup_path.exists()

def test_confirmed_restore_replaces_temporary_stage_with_original_bytes(
    monkeypatch,
    tmp_path,
):
    video_id = "MnOpQrStUvw"
    namespace = "phase14-2-browser-lifecycle-test2"
    monkeypatch.setattr(smoke, "RAG_INDEX_NAMESPACE", namespace)
    monkeypatch.setattr(smoke, "BROWSER_TRANSCRIPT_DIRECTORY", tmp_path)
    backup_dir = tmp_path / ".phase14-2-restore" / namespace
    backup_dir.mkdir(parents=True)
    backup_path = backup_dir / f"{video_id}.json"
    destination = tmp_path / f"{video_id}.json"
    original = b'{"video_id":"MnOpQrStUvw","fingerprint":"' + b"a" * 64 + b'"}'
    backup_path.write_bytes(original)
    destination.write_text("different", encoding="utf-8")

    # Explicitly confirmed terminal backend state authorizes replacement with
    # the saved Phase 14.1 bytes.
    restored = smoke._restore_pending_stage_backups_after_terminal_confirmation(
        {video_id}
    )

    assert restored == [video_id]
    assert destination.read_bytes() == original
    assert not backup_path.exists()

def test_snapshot_stage_refuses_unrestored_backup_without_touching_stage(
    monkeypatch,
    tmp_path,
):
    video_id = "OpQrStUvWxy"
    namespace = "phase14-2-browser-lifecycle-test3"
    monkeypatch.setattr(smoke, "RAG_INDEX_NAMESPACE", namespace)
    monkeypatch.setattr(smoke, "BROWSER_TRANSCRIPT_DIRECTORY", tmp_path)
    stage_path = tmp_path / f"{video_id}.json"
    backup_path = (
        tmp_path / ".phase14-2-restore" / namespace / f"{video_id}.json"
    )
    backup_path.parent.mkdir(parents=True)
    stage_path.write_text("staged", encoding="utf-8")
    backup_path.write_text("backup", encoding="utf-8")

    with pytest.raises(RuntimeError, match="earlier Phase 14.2 staging backup"):
        smoke._snapshot_stage(video_id)

    assert stage_path.read_text(encoding="utf-8") == "staged"
    assert backup_path.read_text(encoding="utf-8") == "backup"

def test_backend_index_terminal_wait_accepts_ready_state(monkeypatch):
    monkeypatch.setattr(
        smoke,
        "_request_with_rate_limit_retry",
        lambda *args, **kwargs: {
            "http_status": 200,
            "payload": {"state": "ready", "ready": True},
        },
    )

    terminal, state = smoke._wait_for_backend_index_terminal(
        "http://127.0.0.1:8000",
        "AbCdEfGhIjK",
        timeout_seconds=1,
    )

    assert terminal is True
    assert state == "ready"


def test_backend_index_terminal_wait_polls_until_job_is_terminal(monkeypatch):
    responses = iter([
        {"http_status": 200, "payload": {"state": "building", "ready": False}},
        {"http_status": 200, "payload": {"state": "failed", "ready": False}},
    ])
    monkeypatch.setattr(
        smoke,
        "_request_with_rate_limit_retry",
        lambda *args, **kwargs: next(responses),
    )
    monkeypatch.setattr(smoke.time, "sleep", lambda _seconds: None)

    terminal, state = smoke._wait_for_backend_index_terminal(
        "http://127.0.0.1:8000",
        "AbCdEfGhIjK",
        timeout_seconds=2,
    )

    assert terminal is True
    assert state == "failed"


def test_backend_index_terminal_wait_does_not_restore_during_active_job(monkeypatch):
    monkeypatch.setattr(
        smoke,
        "_request_with_rate_limit_retry",
        lambda *args, **kwargs: {
            "http_status": 200,
            "payload": {"state": "building", "ready": False},
        },
    )

    terminal, state = smoke._wait_for_backend_index_terminal(
        "http://127.0.0.1:8000",
        "AbCdEfGhIjK",
        timeout_seconds=0,
    )

    assert terminal is False
    assert state is None

def test_pending_backup_restore_checks_all_backend_jobs_before_restoring(
    monkeypatch,
    tmp_path,
):
    first = "AbCdEfGhIjK"
    second = "ZyXwVuTsRqP"
    namespace = "phase14-2-browser-lifecycle-test4"
    monkeypatch.setattr(smoke, "RAG_INDEX_NAMESPACE", namespace)
    monkeypatch.setattr(smoke, "BROWSER_TRANSCRIPT_DIRECTORY", tmp_path)
    backup_dir = tmp_path / ".phase14-2-restore" / namespace
    backup_dir.mkdir(parents=True)
    for video_id in (first, second):
        (backup_dir / f"{video_id}.json").write_text(
            f'{{"video_id":"{video_id}"}}',
            encoding="utf-8",
        )

    checked = []

    def terminal(_base_url, video_id, *, timeout_seconds):
        checked.append(video_id)
        return True, "ready" if video_id == first else "failed"

    monkeypatch.setattr(smoke, "_wait_for_backend_index_terminal", terminal)
    restored = smoke.restore_pending_stage_backups_when_idle(
        "http://127.0.0.1:8000",
        timeout_seconds=5,
    )

    assert checked == [first, second]
    assert restored == [first, second]
    assert (tmp_path / f"{first}.json").is_file()
    assert (tmp_path / f"{second}.json").is_file()

def test_pending_backup_restore_refuses_when_backend_job_is_still_active(
    monkeypatch,
    tmp_path,
):
    video_id = "AbCdEfGhIjK"
    namespace = "phase14-2-browser-lifecycle-test5"
    monkeypatch.setattr(smoke, "RAG_INDEX_NAMESPACE", namespace)
    monkeypatch.setattr(smoke, "BROWSER_TRANSCRIPT_DIRECTORY", tmp_path)
    backup_dir = tmp_path / ".phase14-2-restore" / namespace
    backup_dir.mkdir(parents=True)
    backup = backup_dir / f"{video_id}.json"
    backup.write_text(f'{{"video_id":"{video_id}"}}', encoding="utf-8")
    monkeypatch.setattr(
        smoke,
        "_wait_for_backend_index_terminal",
        lambda *_args, **_kwargs: (False, None),
    )

    with pytest.raises(RuntimeError, match="did not report a terminal index state"):
        smoke.restore_pending_stage_backups_when_idle(
            "http://127.0.0.1:8000",
            timeout_seconds=1,
        )

    assert backup.is_file()
    assert not (tmp_path / f"{video_id}.json").exists()

def test_idle_restore_replaces_phase14_2_stage_with_preserved_original(
    monkeypatch,
    tmp_path,
):
    video_id = "QwErTyUiOpA"
    namespace = "phase14-2-browser-lifecycle-test6"
    monkeypatch.setattr(smoke, "RAG_INDEX_NAMESPACE", namespace)
    monkeypatch.setattr(smoke, "BROWSER_TRANSCRIPT_DIRECTORY", tmp_path)
    backup_dir = tmp_path / ".phase14-2-restore" / namespace
    backup_dir.mkdir(parents=True)
    backup = backup_dir / f"{video_id}.json"
    destination = tmp_path / f"{video_id}.json"
    original = b'{"video_id":"QwErTyUiOpA","fingerprint":"' + b"a" * 64 + b'"}'
    backup.write_bytes(original)
    destination.write_text("temporary Phase 14.2 capture", encoding="utf-8")

    monkeypatch.setattr(
        smoke,
        "_wait_for_backend_index_terminal",
        lambda *_args, **_kwargs: (True, "ready"),
    )

    restored = smoke.restore_pending_stage_backups_when_idle(
        "http://127.0.0.1:8000",
        timeout_seconds=1,
    )

    assert restored == [video_id]
    assert destination.read_bytes() == original
    assert not backup.exists()

def test_restore_helper_refuses_without_explicit_terminal_confirmation(
    monkeypatch,
    tmp_path,
):
    video_id = "XyZaBcDeFgH"
    namespace = "phase14-2-browser-lifecycle-guard-test"
    monkeypatch.setattr(smoke, "RAG_INDEX_NAMESPACE", namespace)
    monkeypatch.setattr(smoke, "BROWSER_TRANSCRIPT_DIRECTORY", tmp_path)
    backup_dir = tmp_path / ".phase14-2-restore" / namespace
    backup_dir.mkdir(parents=True)
    backup = backup_dir / f"{video_id}.json"
    backup.write_text('{"video_id":"XyZaBcDeFgH"}', encoding="utf-8")

    with pytest.raises(RuntimeError, match="without terminal-state confirmation"):
        smoke._restore_pending_stage_backups_after_terminal_confirmation(set())

    assert backup.is_file()
    assert not (tmp_path / f"{video_id}.json").exists()


def test_restore_refuses_backups_from_another_run_namespace(
    monkeypatch,
    tmp_path,
):
    active_namespace = "phase14-2-browser-lifecycle-r2"
    interrupted_namespace = "phase14-2-browser-lifecycle-r1"
    video_id = "XyZaBcDeFgH"
    monkeypatch.setattr(smoke, "RAG_INDEX_NAMESPACE", active_namespace)
    monkeypatch.setattr(smoke, "BROWSER_TRANSCRIPT_DIRECTORY", tmp_path)
    backup_dir = tmp_path / ".phase14-2-restore" / interrupted_namespace
    backup_dir.mkdir(parents=True)
    backup = backup_dir / f"{video_id}.json"
    backup.write_text('{"video_id":"XyZaBcDeFgH"}', encoding="utf-8")

    with pytest.raises(RuntimeError, match="different Phase 14.2 namespace"):
        smoke.restore_pending_stage_backups_when_idle(
            "http://127.0.0.1:8000",
            timeout_seconds=1,
        )

    assert backup.is_file()
    assert not (tmp_path / f"{video_id}.json").exists()


def test_phase14_2_namespace_validator_requires_unique_run_prefix():
    smoke._validate_namespace(smoke.DEFAULT_NAMESPACE)
    smoke._validate_namespace("phase14-2-browser-lifecycle-20261227-r2")

    for invalid in (
        "",
        "default",
        "phase14-2-browser-lifecycle-",
        "phase14-2-browser-lifecycle-../escape",
        "x" * 65,
    ):
        with pytest.raises(ValueError):
            smoke._validate_namespace(invalid)

def test_wait_for_preparation_waits_past_request_sent_until_upload_is_accepted(
    monkeypatch,
):
    video_id = "AbCdEfGhIjK"
    diagnostics = iter([
        {
            "video_id": video_id,
            "preparation": {"status": "request_sent"},
        },
        {
            "video_id": video_id,
            "preparation": {
                "status": "accepted",
                "error_code": None,
                "extension_version": "1.5.27",
                "background_build_id": "phase14-2-final-acceptance-20261229-r1",
            },
        },
    ])
    monkeypatch.setattr(
        smoke,
        "read_page_capture_diagnostic",
        lambda _page: next(diagnostics),
    )
    monkeypatch.setattr(smoke.time, "sleep", lambda _seconds: None)

    diagnostic, error = smoke._wait_for_preparation(
        object(),
        video_id=video_id,
        timeout_seconds=1,
    )

    assert error is None
    assert diagnostic["preparation"]["status"] == "accepted"


def test_repeat_index_reuse_uses_persisted_language_preferences(monkeypatch):
    observed = {}

    def fake_request(base_url, path, **kwargs):
        observed["base_url"] = base_url
        observed["path"] = path
        observed.update(kwargs)
        return {
            "http_status": 200,
            "payload": {
                "state": "ready",
                "action": "reuse",
                "ready": True,
            },
        }

    monkeypatch.setattr(smoke, "_request_with_rate_limit_retry", fake_request)

    result = smoke._repeat_index_reuse(
        "http://127.0.0.1:8000",
        video_id="AbCdEfGhIjK",
        timeout_seconds=15.0,
    )

    assert observed["path"] == "/index"
    assert observed["method"] == "POST"
    assert observed["payload"] == {"video_id": "AbCdEfGhIjK"}
    assert "languages" not in observed["payload"]
    assert result["state"] == "ready"
    assert result["action"] == "reuse"
    assert result["ready"] is True




def test_snapshot_without_existing_stage_does_not_create_empty_backup_namespace(
    monkeypatch,
    tmp_path,
):
    video_id = "AbCdEfGhIjK"
    namespace = "phase14-2-browser-lifecycle-empty-snapshot"
    monkeypatch.setattr(smoke, "RAG_INDEX_NAMESPACE", namespace)
    monkeypatch.setattr(smoke, "BROWSER_TRANSCRIPT_DIRECTORY", tmp_path)

    backup = smoke._snapshot_stage(video_id)

    assert backup.original_bytes is None
    assert not backup.backup_path.parent.exists()
    assert not (tmp_path / ".phase14-2-restore").exists()

    smoke._restore_stage(backup)
    assert not (tmp_path / ".phase14-2-restore").exists()


def test_restore_prunes_legacy_empty_directory_from_another_namespace(
    monkeypatch,
    tmp_path,
):
    active_namespace = "phase14-2-browser-lifecycle-active-r2"
    stale_namespace = "phase14-2-browser-lifecycle-stale-r1"
    monkeypatch.setattr(smoke, "RAG_INDEX_NAMESPACE", active_namespace)
    monkeypatch.setattr(smoke, "BROWSER_TRANSCRIPT_DIRECTORY", tmp_path)

    backup_root = tmp_path / ".phase14-2-restore"
    stale_namespace_dir = backup_root / stale_namespace
    stale_namespace_dir.mkdir(parents=True)

    restored = smoke.restore_pending_stage_backups_when_idle(
        "http://127.0.0.1:8000",
        timeout_seconds=1,
    )

    assert restored == []
    assert not stale_namespace_dir.exists()
    assert not backup_root.exists()


def test_restore_preserves_nonempty_directory_from_another_namespace(
    monkeypatch,
    tmp_path,
):
    active_namespace = "phase14-2-browser-lifecycle-active-r2"
    stale_namespace = "phase14-2-browser-lifecycle-stale-r1"
    video_id = "AbCdEfGhIjK"
    monkeypatch.setattr(smoke, "RAG_INDEX_NAMESPACE", active_namespace)
    monkeypatch.setattr(smoke, "BROWSER_TRANSCRIPT_DIRECTORY", tmp_path)

    stale_namespace_dir = tmp_path / ".phase14-2-restore" / stale_namespace
    stale_namespace_dir.mkdir(parents=True)
    backup = stale_namespace_dir / f"{video_id}.json"
    original = b'{"video_id":"AbCdEfGhIjK","fingerprint":"' + b"a" * 64 + b'"}'
    backup.write_bytes(original)

    with pytest.raises(RuntimeError, match="different Phase 14.2 namespace"):
        smoke.restore_pending_stage_backups_when_idle(
            "http://127.0.0.1:8000",
            timeout_seconds=1,
        )

    assert backup.read_bytes() == original
    assert stale_namespace_dir.is_dir()



def test_restore_cleans_current_namespace_legacy_empty_directory(
    monkeypatch,
    tmp_path,
):
    namespace = "phase14-2-browser-lifecycle-empty-legacy-r1"
    monkeypatch.setattr(smoke, "RAG_INDEX_NAMESPACE", namespace)
    monkeypatch.setattr(smoke, "BROWSER_TRANSCRIPT_DIRECTORY", tmp_path)

    backup_root = tmp_path / ".phase14-2-restore"
    namespace_dir = backup_root / namespace
    namespace_dir.mkdir(parents=True)

    restored = smoke.restore_pending_stage_backups_when_idle(
        "http://127.0.0.1:8000",
        timeout_seconds=1,
    )

    assert restored == []
    assert not namespace_dir.exists()
    assert not backup_root.exists()



def test_restore_allows_unremovable_empty_foreign_cloud_directory(
    monkeypatch,
    tmp_path,
):
    active_namespace = "phase14-2-browser-lifecycle-active-r2"
    stale_namespace = "phase14-2-browser-lifecycle-stale-r1"
    monkeypatch.setattr(smoke, "RAG_INDEX_NAMESPACE", active_namespace)
    monkeypatch.setattr(smoke, "BROWSER_TRANSCRIPT_DIRECTORY", tmp_path)

    backup_root = tmp_path / ".phase14-2-restore"
    stale_namespace_dir = backup_root / stale_namespace
    stale_namespace_dir.mkdir(parents=True)

    original_rmdir = type(stale_namespace_dir).rmdir

    def deny_cloud_placeholder_removal(path):
        if path == stale_namespace_dir:
            raise PermissionError(5, "Access is denied", str(path))
        return original_rmdir(path)

    monkeypatch.setattr(type(stale_namespace_dir), "rmdir", deny_cloud_placeholder_removal)

    restored = smoke.restore_pending_stage_backups_when_idle(
        "http://127.0.0.1:8000",
        timeout_seconds=1,
    )

    assert restored == []
    # The empty placeholder is deliberately retained; it is not treated as a
    # pending transcript backup and must not block another isolated namespace.
    assert stale_namespace_dir.is_dir()
    assert list(stale_namespace_dir.iterdir()) == []


def test_restore_fails_closed_when_foreign_directory_cannot_be_enumerated(
    monkeypatch,
    tmp_path,
):
    active_namespace = "phase14-2-browser-lifecycle-active-r2"
    stale_namespace = "phase14-2-browser-lifecycle-stale-r1"
    monkeypatch.setattr(smoke, "RAG_INDEX_NAMESPACE", active_namespace)
    monkeypatch.setattr(smoke, "BROWSER_TRANSCRIPT_DIRECTORY", tmp_path)

    stale_namespace_dir = tmp_path / ".phase14-2-restore" / stale_namespace
    stale_namespace_dir.mkdir(parents=True)

    # Exercise the fallback branch: Windows/OneDrive denied rmdir, then the
    # directory scan itself failed and therefore must remain fail-closed.
    original_rmdir = type(stale_namespace_dir).rmdir

    def deny_stale_directory_removal(path):
        if path == stale_namespace_dir:
            raise PermissionError(5, "Access is denied", str(path))
        return original_rmdir(path)

    monkeypatch.setattr(type(stale_namespace_dir), "rmdir", deny_stale_directory_removal)
    monkeypatch.setattr(smoke, "_directory_has_entries", lambda _path: True)

    with pytest.raises(RuntimeError, match="different Phase 14.2 namespace"):
        smoke.restore_pending_stage_backups_when_idle(
            "http://127.0.0.1:8000",
            timeout_seconds=1,
        )

    assert stale_namespace_dir.is_dir()
