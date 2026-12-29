"""Real Chromium/Manifest V3 integration tests for Phase 14.2.

This test uses deterministic YouTube-origin fixtures and the real FastAPI
browser-transcript route. Only the backend's durable index submission/status
functions are replaced, so the test exercises the actual request validation,
FastAPI routing, extension service worker, MAIN-world capture and HTTP upload
without creating or mutating FAISS indexes.
"""

from __future__ import annotations

import json
import re
import shutil
import socket
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs, urlencode, urlsplit

import pytest

playwright_api = pytest.importorskip("playwright.sync_api")
sync_playwright = playwright_api.sync_playwright

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
EXTENSION_SOURCE = REPOSITORY_ROOT / "chrome-extension"

VIDEO_ID = "AbCdEfGhIjK"
OTHER_VIDEO_ID = "ZyXwVuTsRqP"
CAPTURE_QUERY = {
    "ytai_capture_language": "en",
    "ytai_capture_generated": "false",
    "ytai_capture_method": "youtube_player_timedtext",
}
CAPTION_TEXT = "The deterministic browser fixture captured this caption."


def _capture_url(
    video_id: str,
    *,
    acquisition_method: str = "youtube_player_timedtext",
) -> str:
    query = urlencode({
        "v": video_id,
        **CAPTURE_QUERY,
        "ytai_capture_method": acquisition_method,
    })
    return f"https://www.youtube.com/watch?{query}"


def _player_fixture_html(
    video_id: str,
    *,
    capture_delay_ms: int,
    caption_text: str = CAPTION_TEXT,
    include_captions: bool = True,
    playability_status: str = "OK",
    captions_disabled: bool = False,
    include_incomplete_transcript_panel: bool = False,
) -> str:
    timed_text_url = (
        "https://www.youtube.com/api/timedtext?"
        + urlencode({"v": video_id, "lang": "en", "fmt": "json3"})
    )
    player_response = {
        "videoDetails": {
            "videoId": video_id,
            "title": "Phase 14.2 deterministic browser fixture",
            "shortDescription": "A local fixture; no live YouTube content is used.",
        },
        "playabilityStatus": {"status": playability_status},
        "captions": {
            "playerCaptionsTracklistRenderer": {
                "captionsDisabled": captions_disabled,
                "captionTracks": (
                    [
                        {
                            "baseUrl": timed_text_url,
                            "name": {"simpleText": "English"},
                            "vssId": ".en",
                            "languageCode": "en",
                        }
                    ]
                    if include_captions
                    else []
                )
            }
        },
    }
    player_json = json.dumps(player_response, ensure_ascii=False)
    timed_text_json = json.dumps(timed_text_url)
    incomplete_panel_markup = ""
    if include_incomplete_transcript_panel:
        incomplete_panel_markup = """
  <ytd-engagement-panel-section-list-renderer
      target-id="engagement-panel-searchable-transcript"
      visibility="ENGAGEMENT_PANEL_VISIBILITY_EXPANDED"
      style="display:block; visibility:visible; width:640px; height:320px;">
    <div style="display:block; width:640px; height:320px;"></div>
  </ytd-engagement-panel-section-list-renderer>
"""
    return f"""<!doctype html>
<html>
<head><meta charset="utf-8"><title>Phase 14.2 fixture</title></head>
<body>
  <h1>Phase 14.2 deterministic browser fixture</h1>
  {incomplete_panel_markup}
  <div id="movie_player"></div>
  <script>
    const extensionObservedFetch = window.fetch.bind(window);
    window.fetch = (...args) => {{
      const requestUrl = args[0] instanceof Request ? args[0].url : String(args[0]);
      if (!requestUrl.includes("/api/timedtext") || {int(capture_delay_ms)} <= 0) {{
        return Reflect.apply(extensionObservedFetch, window, args);
      }}
      return new Promise((resolve, reject) => {{
        setTimeout(() => {{
          Reflect.apply(extensionObservedFetch, window, args).then(resolve, reject);
        }}, {int(capture_delay_ms)});
      }});
    }};
    window.ytInitialPlayerResponse = {player_json};
    const testPlayer = document.getElementById("movie_player");
    testPlayer.getPlayerResponse = () => window.ytInitialPlayerResponse;
    testPlayer.setOption = (category, option, selectedTrack) => {{
      if (category !== "captions" || option !== "track") return;
      window.__YTAI_TEST_CAPTURE_STARTED = true;
      window.__YTAI_TEST_SELECTED_TRACK = selectedTrack || null;
      fetch({timed_text_json}, {{
        method: "GET",
        credentials: "same-origin",
        cache: "no-store"
      }}).catch(() => {{}});
    }};
  </script>
</body>
</html>"""


def _timed_text_json(caption_text: str = CAPTION_TEXT) -> str:
    return json.dumps(
        {
            "events": [
                {
                    "tStartMs": 0,
                    "dDurationMs": 1200,
                    "segs": [{"utf8": caption_text}],
                },
                {
                    "tStartMs": 1200,
                    "dDurationMs": 900,
                    "segs": [{"utf8": "A second timestamped fixture segment."}],
                },
            ]
        },
        ensure_ascii=False,
    )


def _install_youtube_fixture_routes(
    page,
    video_id: str,
    *,
    capture_delay_ms: int,
    caption_text: str = CAPTION_TEXT,
    include_captions: bool = True,
    playability_status: str = "OK",
    timed_text_status: int = 200,
    captions_disabled: bool = False,
    include_incomplete_transcript_panel: bool = False,
) -> None:
    def handle_route(route) -> None:
        parsed = urlsplit(route.request.url)
        if parsed.path == "/watch":
            route.fulfill(
                status=200,
                content_type="text/html; charset=utf-8",
                body=_player_fixture_html(
                    video_id,
                    capture_delay_ms=capture_delay_ms,
                    caption_text=caption_text,
                    include_captions=include_captions,
                    playability_status=playability_status,
                    captions_disabled=captions_disabled,
                    include_incomplete_transcript_panel=include_incomplete_transcript_panel,
                ),
            )
            return
        if parsed.path == "/api/timedtext":
            query = parse_qs(parsed.query)
            requested_video_id = query.get("v", [""])[0]
            if requested_video_id != video_id:
                route.fulfill(
                    status=409,
                    content_type="application/json",
                    body=json.dumps({"error": "fixture_video_mismatch"}),
                )
                return
            route.fulfill(
                status=timed_text_status,
                content_type="application/json; charset=utf-8",
                body=(
                    _timed_text_json(caption_text)
                    if 200 <= timed_text_status < 300
                    else json.dumps({"error": "fixture_timed_text_unavailable"})
                ),
            )
            return

        # No request made by the fixture page should reach live YouTube.
        route.fulfill(status=204, body="")

    page.route("https://www.youtube.com/**", handle_route)


def _prepare_test_extension(tmp_path: Path, backend_port: int) -> Path:
    extension_dir = tmp_path / "extension-under-test"
    shutil.copytree(EXTENSION_SOURCE, extension_dir)

    config_path = extension_dir / "config.js"
    config_path.write_text(
        f'const BACKEND_BASE_URL = "http://127.0.0.1:{backend_port}";\n',
        encoding="utf-8",
    )

    manifest_path = extension_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["host_permissions"] = [
        permission
        for permission in manifest["host_permissions"]
        if not permission.startswith("http://127.0.0.1:")
    ]
    manifest["host_permissions"].append(
        f"http://127.0.0.1:{backend_port}/*"
    )
    manifest_path.write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    return extension_dir


def _start_real_fastapi_backend(
    monkeypatch,
    *,
    upload_rejection: dict | None = None,
    index_status_failure: dict | None = None,
):
    """Start the repository's FastAPI app on an ephemeral localhost port.

    The HTTP route, Pydantic validation, middleware and response contract are
    real. Only index-job persistence is replaced so the test cannot create a
    vector index or start an embedding worker.
    """
    import uvicorn
    from fastapi import HTTPException

    import Backend.app as app_module
    from Backend.rag_system.browser_transcripts import fingerprint_browser_transcript

    # These fixtures start isolated local FastAPI instances sequentially.
    # Reset only SlowAPI's in-memory test counters so one scenario cannot
    # inherit another scenario's per-IP request count.
    limiter_storage = getattr(getattr(app_module, "limiter", None), "_storage", None)
    reset_limiter_storage = getattr(limiter_storage, "reset", None)
    if callable(reset_limiter_storage):
        reset_limiter_storage()

    recorded_submissions: list[dict] = []
    fallback_index_posts: list[dict] = []
    records_lock = threading.Lock()

    def fake_submit_browser_transcript(submission):
        if upload_rejection is not None:
            raise HTTPException(
                status_code=int(upload_rejection["status_code"]),
                detail=upload_rejection["detail"],
            )
        fingerprint = fingerprint_browser_transcript(submission)
        with records_lock:
            recorded_submissions.append(
                {
                    "submission": submission.model_dump(
                        mode="json",
                        exclude_none=True,
                    ),
                    "fingerprint": fingerprint,
                }
            )
        return SimpleNamespace(
            video_id=submission.video_id,
            state="queued",
            action="create",
            ready=False,
            job_id="phase14-2-browser-fixture-job",
            error_code=None,
            error_message=None,
        )

    def fake_get_index_status(video_id: str):
        with records_lock:
            ready = any(
                item["submission"]["video_id"] == video_id
                for item in recorded_submissions
            )
        if ready and index_status_failure is not None:
            return SimpleNamespace(
                video_id=video_id,
                state="failed",
                action="retry",
                ready=False,
                job_id="phase14-2-browser-fixture-job",
                error_code=index_status_failure["error_code"],
                error_message=index_status_failure["error_message"],
            )
        return SimpleNamespace(
            video_id=video_id,
            state="ready" if ready else "missing",
            action="reuse" if ready else "create",
            ready=ready,
            job_id="phase14-2-browser-fixture-job" if ready else None,
            error_code=None,
            error_message=None,
        )

    def fake_submit_index(video_id: str, languages=None):
        with records_lock:
            fallback_index_posts.append(
                {"video_id": video_id, "languages": languages}
            )
        return SimpleNamespace(
            video_id=video_id,
            state="queued",
            action="create",
            ready=False,
            job_id="phase14-2-unexpected-fallback",
            error_code=None,
            error_message=None,
        )

    monkeypatch.setattr(app_module, "submit_browser_transcript", fake_submit_browser_transcript)
    monkeypatch.setattr(app_module, "get_index_status", fake_get_index_status)
    monkeypatch.setattr(app_module, "get_index_video_metadata", lambda _video_id: None)
    monkeypatch.setattr(app_module, "submit_index", fake_submit_index)
    monkeypatch.setattr(app_module, "recover_index_jobs", lambda: None)
    monkeypatch.setattr(app_module, "recover_chat_jobs", lambda: None)
    monkeypatch.setattr(app_module, "shutdown_index_workers", lambda: None)
    monkeypatch.setattr(app_module, "shutdown_chat_workers", lambda: None)

    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    listener.listen(128)
    backend_port = listener.getsockname()[1]

    server = uvicorn.Server(
        uvicorn.Config(
            app_module.app,
            host="127.0.0.1",
            port=backend_port,
            log_level="error",
            access_log=False,
        )
    )
    server_thread = threading.Thread(
        target=server.run,
        kwargs={"sockets": [listener]},
        name="phase14-2-fastapi-fixture",
        daemon=True,
    )
    server_thread.start()

    deadline = time.monotonic() + 10
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.025)
    if not server.started:
        server.should_exit = True
        server_thread.join(timeout=2)
        listener.close()
        pytest.fail("The real FastAPI fixture did not start.")

    return {
        "port": backend_port,
        "submissions": recorded_submissions,
        "fallback_posts": fallback_index_posts,
        "lock": records_lock,
        "server": server,
        "thread": server_thread,
        "listener": listener,
    }


def test_same_video_two_tabs_have_independent_real_browser_capture_flights(
    tmp_path,
    monkeypatch,
):
    backend = _start_real_fastapi_backend(monkeypatch)
    extension_dir = _prepare_test_extension(tmp_path, backend["port"])
    try:
        with sync_playwright() as playwright:
            context = None
            try:
                context = playwright.chromium.launch_persistent_context(
                    user_data_dir=str(tmp_path / "chromium-profile"),
                    headless=False,
                    viewport={"width": 1280, "height": 900},
                    args=[
                        f"--disable-extensions-except={extension_dir}",
                        f"--load-extension={extension_dir}",
                        "--no-sandbox",
                        "--disable-dev-shm-usage",
                    ],
                )

                if context.service_workers:
                    service_worker = context.service_workers[0]
                else:
                    service_worker = context.wait_for_event(
                        "serviceworker",
                        timeout=15_000,
                    )
                assert service_worker.url.startswith("chrome-extension://")
                background_source = (
                    EXTENSION_SOURCE / "background.js"
                ).read_text(encoding="utf-8")
                expected_build_id = re.search(
                    r'const EXTENSION_BACKGROUND_BUILD_ID = "([^"]+)";',
                    background_source,
                )
                assert expected_build_id is not None
                assert service_worker.evaluate(
                    "() => globalThis.__YTAI_BACKGROUND_BUILD_ID"
                ) == expected_build_id.group(1)

                # Exact-language capture resolves the iOS client version before
                # reading the player. Seed the worker cache so this test remains
                # offline and does not depend on the App Store.
                service_worker.evaluate(
                    """() => {
                        cachedIOSClientVersion = "20.51.40";
                        cachedIOSClientVersionExpiresAt = Date.now() + 60000;
                        return cachedIOSClientVersion;
                    }"""
                )

                delayed_tab = context.new_page()
                _install_youtube_fixture_routes(
                    delayed_tab,
                    VIDEO_ID,
                    capture_delay_ms=2_500,
                )
                delayed_tab.goto(_capture_url(VIDEO_ID), wait_until="domcontentloaded")
                delayed_tab.locator("#youtube-ai-chat-launcher").wait_for(timeout=15_000)
                delayed_tab.locator("#youtube-ai-chat-launcher").click()
                delayed_tab.wait_for_function(
                    "window.__YTAI_TEST_CAPTURE_STARTED === true",
                    timeout=10_000,
                )

                independent_tab = context.new_page()
                _install_youtube_fixture_routes(
                    independent_tab,
                    VIDEO_ID,
                    capture_delay_ms=0,
                )
                independent_tab.goto(_capture_url(VIDEO_ID), wait_until="domcontentloaded")
                independent_tab.locator("#youtube-ai-chat-launcher").wait_for(timeout=15_000)
                independent_tab.locator("#youtube-ai-chat-launcher").click()
                independent_tab.wait_for_function(
                    "window.__YTAI_TEST_CAPTURE_STARTED === true",
                    timeout=5_000,
                )

                # The first tab is still waiting on its delayed player response.
                # Navigate only that tab away; the second tab must continue its
                # same-video capture and upload independently.
                delayed_tab.evaluate(
                    """otherVideoId => {
                        history.pushState({}, "", "/watch?v=" + otherVideoId);
                    }""",
                    OTHER_VIDEO_ID,
                )
                deadline = time.monotonic() + 15
                while time.monotonic() < deadline:
                    with backend["lock"]:
                        if backend["submissions"]:
                            break
                    independent_tab.wait_for_timeout(100)

                with backend["lock"]:
                    submissions = list(backend["submissions"])
                    fallback_posts = list(backend["fallback_posts"])

                assert len(submissions) == 1, (
                    "Only the independent second tab should upload browser captions; "
                    f"observed {len(submissions)} uploads."
                )
                assert fallback_posts == [], (
                    "The exact-track VIDEO_CHANGED case must fail closed instead of "
                    "falling back to a different server-selected transcript."
                )

                submission = submissions[0]["submission"]
                assert submission["video_id"] == VIDEO_ID
                assert submission["language_code"] == "en"
                assert submission["is_generated"] is False
                assert submission["acquisition_method"] == "youtube_player_timedtext"
                assert submission["snippets"][0]["text"] == CAPTION_TEXT
                assert re.fullmatch(r"[0-9a-f]{64}", submissions[0]["fingerprint"])

                # The persisted fingerprint input is stable and the API contract
                # received exactly the selected video/track from the second tab.
                from Backend.rag_system.browser_transcripts import (
                    BrowserTranscriptSubmission,
                    fingerprint_browser_transcript,
                )

                validated = BrowserTranscriptSubmission.model_validate(submission)
                assert fingerprint_browser_transcript(validated) == submissions[0]["fingerprint"]

            finally:
                if context is not None:
                    context.close()
    finally:
        backend["server"].should_exit = True
        try:
            backend["thread"].join(timeout=5)
        finally:
            backend["listener"].close()



def test_different_video_tabs_upload_only_their_own_transcript_identity(
    tmp_path,
    monkeypatch,
):
    """Concurrent tabs must not cross video IDs or caption payloads."""
    backend = _start_real_fastapi_backend(monkeypatch)
    extension_dir = _prepare_test_extension(tmp_path, backend["port"])
    first_caption = "Caption payload that belongs only to the first video."
    second_caption = "A different caption payload belonging only to the second video."

    try:
        with sync_playwright() as playwright:
            context = None
            try:
                context = playwright.chromium.launch_persistent_context(
                    user_data_dir=str(tmp_path / "different-video-chromium-profile"),
                    headless=False,
                    viewport={"width": 1280, "height": 900},
                    args=[
                        f"--disable-extensions-except={extension_dir}",
                        f"--load-extension={extension_dir}",
                        "--no-sandbox",
                        "--disable-dev-shm-usage",
                    ],
                )

                if context.service_workers:
                    service_worker = context.service_workers[0]
                else:
                    service_worker = context.wait_for_event(
                        "serviceworker",
                        timeout=15_000,
                    )
                assert service_worker.url.startswith("chrome-extension://")
                service_worker.evaluate(
                    """() => {
                        cachedIOSClientVersion = "20.51.40";
                        cachedIOSClientVersionExpiresAt = Date.now() + 60000;
                        return cachedIOSClientVersion;
                    }"""
                )

                first_tab = context.new_page()
                _install_youtube_fixture_routes(
                    first_tab,
                    VIDEO_ID,
                    capture_delay_ms=1_500,
                    caption_text=first_caption,
                )
                first_tab.goto(
                    _capture_url(VIDEO_ID),
                    wait_until="domcontentloaded",
                )
                first_tab.locator("#youtube-ai-chat-launcher").wait_for(timeout=15_000)
                first_tab.locator("#youtube-ai-chat-launcher").click()
                first_tab.wait_for_function(
                    "window.__YTAI_TEST_CAPTURE_STARTED === true",
                    timeout=10_000,
                )

                second_tab = context.new_page()
                _install_youtube_fixture_routes(
                    second_tab,
                    OTHER_VIDEO_ID,
                    capture_delay_ms=0,
                    caption_text=second_caption,
                )
                second_tab.goto(
                    _capture_url(OTHER_VIDEO_ID),
                    wait_until="domcontentloaded",
                )
                second_tab.locator("#youtube-ai-chat-launcher").wait_for(timeout=15_000)
                second_tab.locator("#youtube-ai-chat-launcher").click()
                second_tab.wait_for_function(
                    "window.__YTAI_TEST_CAPTURE_STARTED === true",
                    timeout=10_000,
                )

                deadline = time.monotonic() + 20
                while time.monotonic() < deadline:
                    with backend["lock"]:
                        if len(backend["submissions"]) >= 2:
                            break
                    second_tab.wait_for_timeout(100)

                with backend["lock"]:
                    submissions = list(backend["submissions"])
                    fallback_posts = list(backend["fallback_posts"])

                assert fallback_posts == [], (
                    "Exact-track captures must not fall back to a server-selected "
                    "transcript when either tab has a capture problem."
                )
                assert len(submissions) == 2, (
                    "Both different-video tabs should independently upload; "
                    f"observed {len(submissions)} uploads."
                )

                by_video = {
                    item["submission"]["video_id"]: item
                    for item in submissions
                }
                assert set(by_video) == {VIDEO_ID, OTHER_VIDEO_ID}

                expected_captions = {
                    VIDEO_ID: first_caption,
                    OTHER_VIDEO_ID: second_caption,
                }
                from Backend.rag_system.browser_transcripts import (
                    BrowserTranscriptSubmission,
                    fingerprint_browser_transcript,
                )

                for video_id, expected_caption in expected_captions.items():
                    recorded = by_video[video_id]
                    submission = recorded["submission"]
                    assert submission["language_code"] == "en"
                    assert submission["is_generated"] is False
                    assert submission["acquisition_method"] == "youtube_player_timedtext"
                    assert submission["snippets"][0]["text"] == expected_caption

                    validated = BrowserTranscriptSubmission.model_validate(submission)
                    assert (
                        fingerprint_browser_transcript(validated)
                        == recorded["fingerprint"]
                    )
                    assert re.fullmatch(r"[0-9a-f]{64}", recorded["fingerprint"])

            finally:
                if context is not None:
                    context.close()
    finally:
        backend["server"].should_exit = True
        try:
            backend["thread"].join(timeout=5)
        finally:
            backend["listener"].close()



def test_no_caption_track_failure_is_safe_and_exact_track_request_fails_closed(
    tmp_path,
    monkeypatch,
):
    backend = _start_real_fastapi_backend(monkeypatch)
    extension_dir = _prepare_test_extension(tmp_path, backend["port"])
    try:
        with sync_playwright() as playwright:
            context = None
            try:
                context = playwright.chromium.launch_persistent_context(
                    user_data_dir=str(tmp_path / "no-caption-chromium-profile"),
                    headless=False,
                    viewport={"width": 1280, "height": 900},
                    args=[
                        f"--disable-extensions-except={extension_dir}",
                        f"--load-extension={extension_dir}",
                        "--no-sandbox",
                        "--disable-dev-shm-usage",
                    ],
                )
                if context.service_workers:
                    service_worker = context.service_workers[0]
                else:
                    service_worker = context.wait_for_event(
                        "serviceworker",
                        timeout=15_000,
                    )
                assert service_worker.url.startswith("chrome-extension://")
                service_worker.evaluate(
                    """() => {
                        cachedIOSClientVersion = "20.51.40";
                        cachedIOSClientVersionExpiresAt = Date.now() + 60000;
                        return cachedIOSClientVersion;
                    }"""
                )

                page = context.new_page()
                _install_youtube_fixture_routes(
                    page,
                    VIDEO_ID,
                    capture_delay_ms=0,
                    include_captions=False,
                )
                page.goto(
                    _capture_url(VIDEO_ID),
                    wait_until="domcontentloaded",
                )
                page.locator("#youtube-ai-chat-launcher").wait_for(timeout=15_000)
                page.locator("#youtube-ai-chat-launcher").click()

                page.wait_for_function(
                    """() => {
                        const status = document.querySelector("#index-status");
                        return status && /REQUESTED_CAPTION_TRACK_NOT_FOUND|requested browser caption track/i.test(
                            status.textContent || ""
                        );
                    }""",
                    timeout=30_000,
                )

                visible_status = page.locator("#index-status").inner_text()
                assert "REQUESTED_CAPTION_TRACK_NOT_FOUND" in visible_status
                assert "does not expose the requested language and caption type" in visible_status
                assert "C:\\Users" not in visible_status
                assert "Bearer " not in visible_status
                assert "traceback" not in visible_status.lower()

                with backend["lock"]:
                    assert backend["submissions"] == []
                    assert backend["fallback_posts"] == []

            finally:
                if context is not None:
                    context.close()
    finally:
        backend["server"].should_exit = True
        try:
            backend["thread"].join(timeout=5)
        finally:
            backend["listener"].close()



def test_different_video_tab_navigation_does_not_poison_surviving_tab(
    tmp_path,
    monkeypatch,
):
    """Navigating one video tab away must not cancel another video's capture."""
    backend = _start_real_fastapi_backend(monkeypatch)
    extension_dir = _prepare_test_extension(tmp_path, backend["port"])
    surviving_caption = "The surviving second tab keeps its own caption payload."

    try:
        with sync_playwright() as playwright:
            context = None
            try:
                context = playwright.chromium.launch_persistent_context(
                    user_data_dir=str(tmp_path / "different-video-navigation-profile"),
                    headless=False,
                    viewport={"width": 1280, "height": 900},
                    args=[
                        f"--disable-extensions-except={extension_dir}",
                        f"--load-extension={extension_dir}",
                        "--no-sandbox",
                        "--disable-dev-shm-usage",
                    ],
                )
                if context.service_workers:
                    service_worker = context.service_workers[0]
                else:
                    service_worker = context.wait_for_event(
                        "serviceworker",
                        timeout=15_000,
                    )
                assert service_worker.url.startswith("chrome-extension://")
                service_worker.evaluate(
                    """() => {
                        cachedIOSClientVersion = "20.51.40";
                        cachedIOSClientVersionExpiresAt = Date.now() + 60000;
                        return cachedIOSClientVersion;
                    }"""
                )

                navigating_tab = context.new_page()
                _install_youtube_fixture_routes(
                    navigating_tab,
                    VIDEO_ID,
                    capture_delay_ms=8_000,
                    caption_text="This delayed caption belongs to the tab that navigates away.",
                )
                navigating_tab.goto(
                    _capture_url(VIDEO_ID),
                    wait_until="domcontentloaded",
                )
                navigating_tab.locator("#youtube-ai-chat-launcher").wait_for(timeout=15_000)
                navigating_tab.locator("#youtube-ai-chat-launcher").click()
                navigating_tab.wait_for_function(
                    "window.__YTAI_TEST_CAPTURE_STARTED === true",
                    timeout=10_000,
                )

                surviving_tab = context.new_page()
                _install_youtube_fixture_routes(
                    surviving_tab,
                    OTHER_VIDEO_ID,
                    capture_delay_ms=0,
                    caption_text=surviving_caption,
                )
                surviving_tab.goto(
                    _capture_url(OTHER_VIDEO_ID),
                    wait_until="domcontentloaded",
                )
                surviving_tab.locator("#youtube-ai-chat-launcher").wait_for(timeout=15_000)
                surviving_tab.locator("#youtube-ai-chat-launcher").click()
                surviving_tab.wait_for_function(
                    "window.__YTAI_TEST_CAPTURE_STARTED === true",
                    timeout=10_000,
                )

                # The first tab is still waiting for its timed-text response.
                # Navigating it away must not poison the surviving tab's flight.
                navigating_tab.goto("about:blank", wait_until="domcontentloaded")

                deadline = time.monotonic() + 20
                while time.monotonic() < deadline:
                    with backend["lock"]:
                        if backend["submissions"]:
                            break
                    surviving_tab.wait_for_timeout(100)

                with backend["lock"]:
                    submissions = list(backend["submissions"])
                    fallback_posts = list(backend["fallback_posts"])

                assert fallback_posts == []
                assert len(submissions) == 1
                recorded = submissions[0]
                submission = recorded["submission"]
                assert submission["video_id"] == OTHER_VIDEO_ID
                assert submission["language_code"] == "en"
                assert submission["is_generated"] is False
                assert submission["acquisition_method"] == "youtube_player_timedtext"
                assert submission["snippets"][0]["text"] == surviving_caption

                from Backend.rag_system.browser_transcripts import (
                    BrowserTranscriptSubmission,
                    fingerprint_browser_transcript,
                )

                validated = BrowserTranscriptSubmission.model_validate(submission)
                assert recorded["fingerprint"] == fingerprint_browser_transcript(validated)
                assert re.fullmatch(r"[0-9a-f]{64}", recorded["fingerprint"])

            finally:
                if context is not None:
                    context.close()
    finally:
        backend["server"].should_exit = True
        try:
            backend["thread"].join(timeout=5)
        finally:
            backend["listener"].close()


def _launch_browser_fixture_context(
    playwright,
    tmp_path: Path,
    extension_dir: Path,
    profile_name: str,
    *,
    capture_timeout_ms: int | None = None,
):
    context = playwright.chromium.launch_persistent_context(
        user_data_dir=str(tmp_path / profile_name),
        headless=False,
        viewport={"width": 1280, "height": 900},
        args=[
            f"--disable-extensions-except={extension_dir}",
            f"--load-extension={extension_dir}",
            "--no-sandbox",
            "--disable-dev-shm-usage",
        ],
    )
    if context.service_workers:
        service_worker = context.service_workers[0]
    else:
        service_worker = context.wait_for_event("serviceworker", timeout=15_000)
    assert service_worker.url.startswith("chrome-extension://")
    service_worker.evaluate(
        """() => {
            cachedIOSClientVersion = "20.51.40";
            cachedIOSClientVersionExpiresAt = Date.now() + 60000;
            return cachedIOSClientVersion;
        }"""
    )
    if capture_timeout_ms is not None:
        service_worker.evaluate(
            f"() => {{ browserCaptureTimeoutMs = {int(capture_timeout_ms)}; }}"
        )
    return context, service_worker


def _wait_for_visible_browser_error(page, error_code: str, timeout_ms: int = 45_000) -> str:
    page.wait_for_function(
        """expectedCode => {
            const status = document.querySelector("#index-status");
            return status && (status.textContent || "").includes(expectedCode);
        }""",
        arg=error_code,
        timeout=timeout_ms,
    )
    return page.locator("#index-status").inner_text()


def _assert_safe_browser_error(visible_status: str, expected_message: str) -> None:
    assert expected_message.lower() in visible_status.lower()
    for forbidden in (
        "C:\\Users",
        "Bearer secret-value",
        "secret-value",
        "INTERNAL-DIAGNOSTIC-MARKER",
        "provider-private-traceback",
        "response_body",
    ):
        assert forbidden.lower() not in visible_status.lower()


def _assert_no_browser_capture_or_fallback(backend) -> None:
    with backend["lock"]:
        assert backend["submissions"] == []
        assert backend["fallback_posts"] == []


def _stop_real_fastapi_backend(backend) -> None:
    backend["server"].should_exit = True
    try:
        backend["thread"].join(timeout=5)
    finally:
        backend["listener"].close()


def _unused_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        return int(listener.getsockname()[1])


def test_closing_tab_during_pending_capture_does_not_poison_surviving_video_tab(
    tmp_path,
    monkeypatch,
):
    """A closed tab must not upload late captions or block another tab's flight."""
    backend = _start_real_fastapi_backend(monkeypatch)
    extension_dir = _prepare_test_extension(tmp_path, backend["port"])
    closed_tab_caption = "This caption must never upload after its tab is closed."
    surviving_caption = "The surviving tab uploads only its own caption after the other tab closes."

    try:
        with sync_playwright() as playwright:
            context = None
            try:
                context, service_worker = _launch_browser_fixture_context(
                    playwright,
                    tmp_path,
                    extension_dir,
                    "closed-pending-tab-profile",
                    capture_timeout_ms=60_000,
                )

                closed_tab = context.new_page()
                _install_youtube_fixture_routes(
                    closed_tab,
                    VIDEO_ID,
                    capture_delay_ms=8_000,
                    caption_text=closed_tab_caption,
                )
                closed_tab.goto(_capture_url(VIDEO_ID), wait_until="domcontentloaded")
                closed_tab.locator("#youtube-ai-chat-launcher").wait_for(timeout=15_000)
                closed_tab.locator("#youtube-ai-chat-launcher").click()
                closed_tab.wait_for_function(
                    "window.__YTAI_TEST_CAPTURE_STARTED === true",
                    timeout=10_000,
                )

                surviving_tab = context.new_page()
                _install_youtube_fixture_routes(
                    surviving_tab,
                    OTHER_VIDEO_ID,
                    capture_delay_ms=1_000,
                    caption_text=surviving_caption,
                )
                surviving_tab.goto(
                    _capture_url(OTHER_VIDEO_ID),
                    wait_until="domcontentloaded",
                )
                surviving_tab.locator("#youtube-ai-chat-launcher").wait_for(timeout=15_000)
                surviving_tab.locator("#youtube-ai-chat-launcher").click()
                surviving_tab.wait_for_function(
                    "window.__YTAI_TEST_CAPTURE_STARTED === true",
                    timeout=10_000,
                )

                # Both browser captures have started. Confirm both independent
                # flights exist before destroying Tab A during its delayed request.
                assert service_worker.evaluate("() => indexPreparationFlights.size") == 2
                closed_tab.close()

                # Tab A's own service-worker flight must be removed promptly,
                # while Tab B remains the only pending preparation.
                cancellation_deadline = time.monotonic() + 2
                while time.monotonic() < cancellation_deadline:
                    if service_worker.evaluate("() => indexPreparationFlights.size") == 1:
                        break
                    surviving_tab.wait_for_timeout(50)
                assert service_worker.evaluate("() => indexPreparationFlights.size") == 1
                assert service_worker.evaluate("() => indexPreparationFlightStates.size") == 1

                deadline = time.monotonic() + 20
                while time.monotonic() < deadline:
                    with backend["lock"]:
                        if backend["submissions"]:
                            break
                    surviving_tab.wait_for_timeout(100)

                # Wait beyond the closed tab's original response delay. A stale
                # completion must not produce a second browser-transcript upload.
                surviving_tab.wait_for_timeout(7_500)

                with backend["lock"]:
                    submissions = list(backend["submissions"])
                    fallback_posts = list(backend["fallback_posts"])

                assert fallback_posts == []
                assert len(submissions) == 1, (
                    "Closing the pending tab must suppress its late upload while "
                    "the surviving tab uploads exactly once."
                )
                submission = submissions[0]["submission"]
                assert submission["video_id"] == OTHER_VIDEO_ID
                assert submission["language_code"] == "en"
                assert submission["is_generated"] is False
                assert submission["acquisition_method"] == "youtube_player_timedtext"
                assert submission["snippets"][0]["text"] == surviving_caption
                assert closed_tab_caption not in json.dumps(submission)

                from Backend.rag_system.browser_transcripts import (
                    BrowserTranscriptSubmission,
                    fingerprint_browser_transcript,
                )

                validated = BrowserTranscriptSubmission.model_validate(submission)
                assert submissions[0]["fingerprint"] == fingerprint_browser_transcript(validated)
                assert re.fullmatch(r"[0-9a-f]{64}", submissions[0]["fingerprint"])

                deadline = time.monotonic() + 2
                while time.monotonic() < deadline:
                    if service_worker.evaluate("() => indexPreparationFlights.size") == 0:
                        break
                    surviving_tab.wait_for_timeout(100)
                assert service_worker.evaluate("() => indexPreparationFlights.size") == 0
                assert service_worker.evaluate("() => indexPreparationFlightStates.size") == 0

            finally:
                if context is not None:
                    context.close()
    finally:
        _stop_real_fastapi_backend(backend)


@pytest.mark.parametrize(
    (
        "scenario",
        "acquisition_method",
        "expected_code",
        "expected_message",
        "capture_delay_ms",
        "timed_text_status",
        "playability_status",
        "capture_timeout_ms",
        "captions_disabled",
        "include_incomplete_transcript_panel",
    ),
    [
        (
            "captions_disabled",
            "youtube_player_timedtext",
            "TRANSCRIPTS_DISABLED",
            "This video has captions disabled",
            0,
            200,
            "OK",
            None,
            True,
            False,
        ),
        (
            "unavailable_video",
            "youtube_player_timedtext",
            "VIDEO_UNAVAILABLE",
            "This YouTube video is unavailable",
            0,
            200,
            "ERROR",
            None,
            False,
            False,
        ),
        (
            "private_video_login_required",
            "youtube_player_timedtext",
            "VIDEO_UNAVAILABLE",
            "This YouTube video is unavailable",
            0,
            200,
            "LOGIN_REQUIRED",
            None,
            False,
            False,
        ),
        (
            "timedtext_route_unavailable",
            "youtube_player_timedtext",
            "REQUESTED_CAPTURE_METHOD_UNAVAILABLE",
            "will not silently switch routes",
            0,
            503,
            "OK",
            None,
            False,
            False,
        ),
        (
            "transcript_panel_unavailable",
            "youtube_transcript_panel",
            "NO_TRANSCRIPT_CONTROL",
            "did not expose a transcript control",
            0,
            200,
            "OK",
            None,
            False,
            False,
        ),
        (
            "transcript_panel_incomplete",
            "youtube_transcript_panel",
            "TRANSCRIPT_PANEL_INCOMPLETE",
            "did not expose a complete transcript",
            0,
            200,
            "OK",
            None,
            False,
            True,
        ),
        (
            "browser_capture_timeout",
            "youtube_player_timedtext",
            "BROWSER_CAPTURE_TIMEOUT",
            "Caption capture took too long",
            2_000,
            200,
            "OK",
            150,
            False,
            False,
        ),
    ],
)
def test_browser_acquisition_failure_matrix_is_visible_and_fails_closed(
    scenario,
    acquisition_method,
    expected_code,
    expected_message,
    capture_delay_ms,
    timed_text_status,
    playability_status,
    capture_timeout_ms,
    captions_disabled,
    include_incomplete_transcript_panel,
    tmp_path,
    monkeypatch,
):
    backend = _start_real_fastapi_backend(monkeypatch)
    extension_dir = _prepare_test_extension(tmp_path, backend["port"])
    try:
        with sync_playwright() as playwright:
            context = None
            try:
                context, _service_worker = _launch_browser_fixture_context(
                    playwright,
                    tmp_path,
                    extension_dir,
                    f"{scenario}-profile",
                    capture_timeout_ms=capture_timeout_ms,
                )
                page = context.new_page()
                _install_youtube_fixture_routes(
                    page,
                    VIDEO_ID,
                    capture_delay_ms=capture_delay_ms,
                    playability_status=playability_status,
                    timed_text_status=timed_text_status,
                    captions_disabled=captions_disabled,
                    include_incomplete_transcript_panel=include_incomplete_transcript_panel,
                )
                page.goto(
                    _capture_url(VIDEO_ID, acquisition_method=acquisition_method),
                    wait_until="domcontentloaded",
                )
                page.locator("#youtube-ai-chat-launcher").wait_for(timeout=15_000)
                page.locator("#youtube-ai-chat-launcher").click()

                visible_status = _wait_for_visible_browser_error(page, expected_code)
                assert expected_code in visible_status
                _assert_safe_browser_error(visible_status, expected_message)

                if scenario == "browser_capture_timeout":
                    # Let the deliberately delayed page request finish after the
                    # extension has timed out; it must never be uploaded late.
                    page.wait_for_timeout(capture_delay_ms + 250)

                _assert_no_browser_capture_or_fallback(backend)

            finally:
                if context is not None:
                    context.close()
    finally:
        _stop_real_fastapi_backend(backend)


@pytest.mark.parametrize("backend_mode", ["upload_rejected", "backend_offline"])
def test_browser_upload_failures_are_visible_safe_and_never_fallback(
    backend_mode,
    tmp_path,
    monkeypatch,
):
    backend = None
    if backend_mode == "upload_rejected":
        backend = _start_real_fastapi_backend(
            monkeypatch,
            upload_rejection={
                "status_code": 503,
                "detail": {
                    "error": "upload_rejected",
                    "message": (
                        "INTERNAL-DIAGNOSTIC-MARKER C:\\Users\\private\\stage.json "
                        "Bearer secret-value provider-private-traceback"
                    ),
                },
            },
        )
        backend_port = backend["port"]
    else:
        # A closed loopback port models FastAPI being unavailable. The extension
        # still performs its real browser acquisition before the upload fails.
        backend_port = _unused_local_port()

    extension_dir = _prepare_test_extension(tmp_path, backend_port)
    try:
        with sync_playwright() as playwright:
            context = None
            try:
                context, _service_worker = _launch_browser_fixture_context(
                    playwright,
                    tmp_path,
                    extension_dir,
                    f"{backend_mode}-profile",
                )
                page = context.new_page()
                _install_youtube_fixture_routes(
                    page,
                    VIDEO_ID,
                    capture_delay_ms=0,
                )
                page.goto(_capture_url(VIDEO_ID), wait_until="domcontentloaded")
                page.locator("#youtube-ai-chat-launcher").wait_for(timeout=15_000)
                page.locator("#youtube-ai-chat-launcher").click()

                visible_status = _wait_for_visible_browser_error(
                    page,
                    "BROWSER_TRANSCRIPT_UPLOAD_FAILED",
                )
                assert "BROWSER_TRANSCRIPT_UPLOAD_FAILED" in visible_status
                _assert_safe_browser_error(
                    visible_status,
                    "local backend could not accept the browser transcript",
                )

                if backend is not None:
                    _assert_no_browser_capture_or_fallback(backend)

            finally:
                if context is not None:
                    context.close()
    finally:
        if backend is not None:
            _stop_real_fastapi_backend(backend)


def test_index_worker_failure_is_visible_with_stable_safe_code(
    tmp_path,
    monkeypatch,
):
    safe_worker_message = (
        "Video preparation failed unexpectedly. Retry once; if it persists, "
        "try another accessible YouTube video with captions in English, Hindi, Urdu, or Arabic."
    )
    backend = _start_real_fastapi_backend(
        monkeypatch,
        index_status_failure={
            "error_code": "INDEX_PREPARATION_FAILED",
            "error_message": safe_worker_message,
        },
    )
    extension_dir = _prepare_test_extension(tmp_path, backend["port"])
    try:
        with sync_playwright() as playwright:
            context = None
            try:
                context, _service_worker = _launch_browser_fixture_context(
                    playwright,
                    tmp_path,
                    extension_dir,
                    "index-worker-failure-profile",
                )
                page = context.new_page()
                _install_youtube_fixture_routes(
                    page,
                    VIDEO_ID,
                    capture_delay_ms=0,
                )
                page.goto(_capture_url(VIDEO_ID), wait_until="domcontentloaded")
                page.locator("#youtube-ai-chat-launcher").wait_for(timeout=15_000)
                page.locator("#youtube-ai-chat-launcher").click()

                visible_status = _wait_for_visible_browser_error(
                    page,
                    "INDEX_PREPARATION_FAILED",
                )
                assert "INDEX_PREPARATION_FAILED" in visible_status
                _assert_safe_browser_error(
                    visible_status,
                    "Video preparation failed unexpectedly",
                )

                with backend["lock"]:
                    assert len(backend["submissions"]) == 1
                    assert backend["fallback_posts"] == []

            finally:
                if context is not None:
                    context.close()
    finally:
        _stop_real_fastapi_backend(backend)
