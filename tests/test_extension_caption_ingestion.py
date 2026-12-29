import json
import re
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "chrome-extension" / "manifest.json"
BACKGROUND = ROOT / "chrome-extension" / "background.js"
APP = ROOT / "Backend" / "app.py"


def _read_background_build_id(background: str) -> str:
    match = re.search(
        r'^const EXTENSION_BACKGROUND_BUILD_ID = "([^"]+)";$',
        background,
        flags=re.MULTILINE,
    )
    assert match is not None, "Background worker build identity must be declared."
    build_id = match.group(1)
    assert re.fullmatch(r"phase14-\d+-[a-z0-9-]+-r\d+", build_id), build_id
    return build_id


def test_extension_can_read_caption_tracks_in_the_youtube_page_world():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    background = BACKGROUND.read_text(encoding="utf-8")

    assert "scripting" in manifest["permissions"]
    assert "https://www.youtube.com/*" in manifest["host_permissions"]
    assert "https://itunes.apple.com/*" in manifest["host_permissions"]
    assert re.fullmatch(r"\d+\.\d+\.\d+", manifest["version"])
    assert "chrome.scripting.executeScript" in background
    assert 'world: "MAIN"' in background
    assert "playerCaptionsTracklistRenderer" in background
    assert "orderedTracks.slice(0, 6)" in background
    assert 'INDEX_BROWSER_TRANSCRIPT_URL' in background
    assert '/index/browser-transcript' in background


def test_backend_exposes_a_separate_browser_caption_ingestion_route():
    app = APP.read_text(encoding="utf-8")
    assert '"/index/browser-transcript"' in app
    assert "def index_browser_transcript(" in app
    assert "submit_browser_transcript(submission)" in app
    assert "MAX_BROWSER_TRANSCRIPT_BODY_BYTES" in app



@pytest.mark.unit
def test_modern_panel_response_is_parsed_in_worker_from_item_timestamps():
    background=BACKGROUND.read_text(encoding="utf-8")
    parser=(ROOT/"chrome-extension"/"modern_panel_parser.js").read_text(encoding="utf-8")
    assert 'importScripts("modern_panel_parser.js")' in background
    assert "modern_panel_response:responseData" in background
    assert "parseModernPanelTranscript(panelResponse,panelContext)" in background
    assert "timings[index]" not in background
    assert "timelineItemViewModel.timestamp" in parser
    assert "timelineChapterViewModel" in parser
    assert "TIMELINE_VIEW_STYLE_MODERN_INLINE_TIMESTAMPS" in parser
    assert "required_coverage" in parser
    assert "TRANSCRIPT_PANEL_INCOMPLETE" in parser


def test_extension_reconnects_open_youtube_tabs_after_reload():
    background = BACKGROUND.read_text(encoding="utf-8")
    content = (ROOT / "chrome-extension" / "content.js").read_text(encoding="utf-8")

    assert "chrome.runtime.onInstalled.addListener" in background
    assert "reconnectOpenYouTubeTabs" in background
    assert 'type: "extension_ping"' in background
    assert "chrome.scripting.executeScript" in background
    assert 'files: ["content.js"]' in background
    assert 'files: ["timedtext_interceptor.js"]' in background
    assert 'world: "ISOLATED"' in background
    assert "data-youtube-ai-chat-content-version" in content
    assert 'message.type === "extension_ping"' in content
    assert 'version: CONTENT_SCRIPT_VERSION' in content


def test_extension_content_script_is_safe_to_inject_more_than_once():
    content = (ROOT / "chrome-extension" / "content.js").read_text(encoding="utf-8")

    assert "(() => {" in content
    assert 'if (existingVersion === CONTENT_SCRIPT_VERSION)' in content
    assert 'document.getElementById("youtube-ai-chat-launcher")?.remove()' in content
    assert content.rstrip().endswith("})();")


def test_browser_caption_failure_is_visible_when_server_fallback_fails():
    background = BACKGROUND.read_text(encoding="utf-8")

    assert "function buildBrowserCaptureError(capture)" in background
    assert "error.errorCode = errorCode" in background
    assert "const safeBrowserFailure = buildBrowserCaptureError({" in background
    assert "browserFailure = {" in background
    assert "stage: browserFailureStage" in background
    assert "message: safeBrowserFailure.message" in background
    assert "BROWSER_TRANSCRIPT_UPLOAD_FAILED" in background
    assert "browserErrorMessage: browserFailure.message" in background
    assert "JSON.stringify(capture.browser_diagnostic)" not in background

@pytest.mark.unit
def test_browser_capture_uses_youtubes_native_transcript_panel_for_gated_tracks():
    background = BACKGROUND.read_text(encoding="utf-8")

    assert 'baseCaptionUrl.searchParams.get("exp") === "xpe"' in background
    assert "captureTranscriptFromPanel" in background
    assert "if (!panel)" in background
    assert "openedPanel = true" in background
    assert "showTranscriptClickAttempted = true" in background
    assert "clickedShowTranscript = true" in background
    assert "expandedPanels.find(hasTranscriptSegments)" in background
    assert "candidate.querySelector(segmentSelector)" in background
    assert "transcript-segment-view-model" in background
    assert "ytd-transcript-segment-renderer" in background
    assert '"engagement-panel-searchable-transcript"' in background
    assert '"PAmodern_transcript_view"' in background
    assert "const findKnownTranscriptPanel = () =>" in background
    assert "const activateKnownTranscriptPanel = () =>" not in background
    assert 'candidate.setAttribute(' not in background[
        background.index("const captureTranscriptFromPanel = async () =>"):
        background.index("const panelCapture = await captureTranscriptFromPanel();")
    ]
    assert "ENGAGEMENT_PANEL_VISIBILITY_EXPANDED" in background
    assert "panel_inventory:" in background
    assert "known_transcript_panel_count:" in background
    assert "ytd-video-description-transcript-section-renderer" in background
    assert '/transcript|transcription|PAmodern_transcript_view/i.test(identity)' in background
    assert 'candidate.getAttribute("data-target-id")' in background
    assert '"[data-target-id], yt-section-list-renderer[target-id]"' in background
    assert "expandedPanels.find(hasTranscriptSegments)" in background
    assert "expandedPanels.find(hasTranscriptIdentity) || null" in background
    assert "isKnownNonTranscriptPanel" in background
    assert "visibleShowTranscriptButtons" in background
    assert "visibleShowTranscriptButtons()[0] || null" in background
    assert 'nativeTranscriptClickTargetSelector' in background
    assert r"button, [role='button'], tp-yt-paper-button, a" in background
    assert "const nativeTargets = candidates.filter(isNativeTranscriptClickTarget);" in background
    assert "return nativeTargets.length ? nativeTargets : candidates;" in background
    assert "show_transcript_click_target_tag: clickedShowTranscriptButtonTag" in background
    assert "description_expand_controls: descriptionExpanders" in background
    assert "description_expand_click_attempted: descriptionExpandClickAttempted" in background
    assert "structured_description_hidden: structuredDescription" in background
    assert "visible_transcript_section_count: visibleTranscriptSections().length" in background
    assert "show_transcript_click_error: showTranscriptClickError" in background
    assert "const visibleDescriptionExpandButtons = () =>" in background
    assert "ytd-watch-metadata ytd-text-inline-expander#description-inline-expander #expand" in background
    assert "const visibleTranscriptSections = () =>" in background
    panel_capture_start_for_description_poll = background.index(
        "const captureTranscriptFromPanel = async () =>"
    )
    launcher_deadline = background.index(
        "const launcherDeadline = Date.now() + 8000;",
        panel_capture_start_for_description_poll,
    )
    launcher_poll = background.index(
        "while (!showButton && Date.now() < launcherDeadline)",
        launcher_deadline,
    )
    expander_poll = background.index(
        "visibleDescriptionExpandButtons()[0] || null;",
        launcher_poll,
    )
    launcher_recheck = background.index(
        "showButton = findShowTranscriptButton();",
        expander_poll,
    )
    assert launcher_deadline < launcher_poll < expander_poll < launcher_recheck
    assert "if (!descriptionExpandClickAttempted)" in background[
        launcher_poll:expander_poll
    ]
    assert "description_expand_poll_count: descriptionExpandPollCount" in background
    panel_activation_start = background.index(
        "const captureTranscriptFromPanel = async () =>"
    )
    panel_activation_end = background.index(
        "const firstSegmentDeadline", panel_activation_start
    )
    panel_activation_block = background[panel_activation_start:panel_activation_end]
    assert r'replace(/\s+/g, " ")' in panel_activation_block
    assert "elementIsVisible(candidate)" in background
    assert ".some(elementIsVisible)" in background
    assert 'style.display === "none"' in background
    assert "getClientRects().length > 0" in background
    assert "isShowTranscriptLabel" in background
    assert "visible_show_transcript_control_count" in background
    assert "NO_TRANSCRIPT_CONTROL" in background
    assert "TRANSCRIPT_PANEL_NOT_OPENED" in background
    assert "expandedPanels.length === 1 ? expandedPanels[0] : null" not in background
    assert "browser_diagnostic: diagnostic" in background
    assert "Panel discovery diagnostic: " not in background
    assert "message: safeBrowserFailure.message" in background
    assert "ytd-watch-metadata ytd-text-inline-expander#description-inline-expander #expand" in background
    assert "findShowTranscriptButton" in background
    assert "findPanelScroller" in background
    assert "timelineCoverage >= 0.95" in background
    assert "TRANSCRIPT_PANEL_INCOMPLETE" in background
    assert "const readPanelLanguage = (candidate) =>" in background
    assert "const findPanelTrackCandidates = (languageLabel) =>" in background
    assert "const panelTrackConfirmationDeadline = Date.now() + 5000;" in background
    assert "const selectedTrack = requestedLanguage" in background
    assert "panel_language: panelLanguage || null" in background
    assert "const readPanelLanguageEvidence = (candidate) =>" in background
    assert "legacy_transcript_footer_label" in background
    assert "const summarizePanelTrackControls = (candidate) =>" in background
    assert 'panel_target_id: panel?.getAttribute("target-id") || null' in background
    assert "panel_dom_variant:" in background
    assert "panel_language_evidence: readPanelLanguageEvidence(panel)" in background
    assert "panel_language_controls: summarizePanelTrackControls(panel)" in background
    assert "panel_discovery: panelDiscoveryDiagnostic()" in background
    assert "player_set_option_available: playerTrackSetterAvailable" in background
    assert "player_get_option_available: playerTrackGetterAvailable" in background
    assert "player_selection_error: playerTrackSelectionError" in background
    assert "player_available_track_candidates: captionTracks.slice(0, 24).map(" in background
    assert "player_eligible_requested_track_candidates: orderedTracks.slice(0, 24).map(" in background
    assert r'replace(/\s+/g, " ").trim();' in background
    panel_capture_start = background.index("const captureTranscriptFromPanel = async () =>")
    panel_track_check = background.index("const panelTrackConfirmationDeadline", panel_capture_start)
    panel_rows_collection = background.index("const collected = new Map();", panel_capture_start)
    assert panel_track_check < panel_rows_collection
    assert r'replace(/\s+/g, " ").trim();' in background
    assert 'source: "youtube_transcript_panel"' in background
    assert 'source: "youtube_player_timedtext"' in background
    assert 'acquisition_method: capture.source || "youtube_player_timedtext"' in background


@pytest.mark.unit
def test_browser_failure_diagnostic_survives_queued_server_fallback():
    background = BACKGROUND.read_text(encoding="utf-8")
    content = (ROOT / "chrome-extension" / "content.js").read_text(encoding="utf-8")

    assert "browser_diagnostic: browserFailure" in background
    assert "describeBrowserAcquisitionDiagnostic" in content
    assert "indexAcquisitionDiagnosticVideoId === videoId" in content
    assert "Browser transcript " in content



@pytest.mark.unit
def test_modern_panel_discovery_diagnostic_survives_the_exact_track_failure_handoff():
    background = BACKGROUND.read_text(encoding="utf-8")

    assert "browser_diagnostic: panelCapture.browser_diagnostic || null" in background
    assert "error.browserDiagnostic = (" in background
    assert "capture?.browser_diagnostic" in background
    assert "browser_diagnostic: browserFailure" in background
    assert "browser_diagnostic: safeBrowserFailure.browserDiagnostic" in background


@pytest.mark.unit
def test_index_preparation_flights_are_scoped_to_originating_tab():
    background = BACKGROUND.read_text(encoding="utf-8")

    assert "const indexPreparationFlights = new Map()" in background
    assert "function dispatchIndexPreparation(videoId, tabId, pageUrl, messagePreferences, sendResponse)" in background
    assert "dispatchIndexPreparation(" in background
    assert "const indexPreparationFlightStates = new Map()" in background
    assert "function cancelIndexPreparationFlightsForTab(tabId)" in background
    assert "chrome.tabs.onRemoved.addListener(cancelIndexPreparationFlightsForTab)" in background
    assert re.search(
        r"async function handleIndexPreparation\\(\\s*"
        r"videoId,\\s*tabId,\\s*capturePreferences,\\s*sendResponse,\\s*"
        r"flightState\\s*=\\s*null\\s*\\)",
        background,
    )
    assert re.search(
        r"void handleIndexPreparation\\(\\s*videoId,\\s*tabId,\\s*"
        r"capturePreferences,\\s*resolveFlight,\\s*flightState\\s*\\)",
        background,
    )
    assert "flightState.requestController?.abort()" in background
    assert (
        'const flightKey = videoId + ":" + String(tabId) + ":" + '
        'JSON.stringify(capturePreferences)'
    ) in background


def test_index_status_polling_uses_backoff_and_prevents_overlapping_requests():
    content = (ROOT / "chrome-extension" / "content.js").read_text(encoding="utf-8")

    assert "INDEX_POLL_INITIAL_INTERVAL_MS = 3000" in content
    assert "INDEX_POLL_MAX_INTERVAL_MS = 10000" in content
    assert "Math.ceil(delayMs * 1.5)" in content
    assert "indexPollInFlight" in content
    assert "indexPollGeneration" in content
    assert "INDEX_POLL_INTERVAL_MS" not in content



def test_extension_polls_durable_whole_video_chat_jobs():
    background = BACKGROUND.read_text(encoding="utf-8")
    content = (ROOT / "chrome-extension" / "content.js").read_text(encoding="utf-8")

    assert 'message.type === "chat_job_status"' in background
    assert "handleChatJobStatus(jobId, videoId, sendResponse)" in background
    assert 'type: "chat_job_status"' in content
    assert "const pollChatJob = (jobId, delayMs = 5000)" in content
    assert "statusResponse.pending" in content
    assert "handleChatResponse(statusResponse, runtimeError)" in content


def test_browser_caption_capture_includes_video_title_description_and_chapters():
    background = BACKGROUND.read_text(encoding="utf-8")

    assert "extractVideoMetadata" in background
    assert "shortDescription" in background
    assert "chapterRenderer" in background
    assert "video_metadata: capture.video_metadata || undefined" in background


def test_ready_index_without_video_metadata_is_upgraded_from_browser_context():
    background = BACKGROUND.read_text(encoding="utf-8")
    app = APP.read_text(encoding="utf-8")

    assert "current.video_metadata_available === true" in background
    assert "video_metadata_available" in app
    assert "get_index_video_metadata(result.video_id)" in app



@pytest.mark.unit
def test_bulk_intake_can_select_exact_player_caption_language_and_track_type():
    background = BACKGROUND.read_text(encoding="utf-8")

    assert "function parseCaptionCapturePreferences(pageUrl)" in background
    assert "function resolveCaptionCapturePreferences(pageUrl, messagePreferences)" in background
    assert "function normalizeCapturePreferences(value)" in background
    assert "message.capture_preferences" in background
    assert 'url.searchParams.get("ytai_capture_language")' in background
    assert 'url.searchParams.get("ytai_capture_generated")' in background
    assert 'url.searchParams.get("ytai_capture_method")' in background
    assert "requestedCapturePreferences.language" in background
    assert "requestedCapturePreferences.generated" in background
    assert "requestedAcquisitionMethod === \"youtube_transcript_panel\"" in background
    assert "requestedAcquisitionMethod === \"youtube_player_timedtext\"" in background
    assert "REQUESTED_CAPTION_TRACK_NOT_FOUND" in background
    assert "TRANSCRIPT_PANEL_TRACK_MISMATCH" in background
    assert 'player.setOption("captions", "track"' in background
    assert 'player.getOption("captions", "track")' in background


@pytest.mark.unit
def test_bulk_capture_does_not_reuse_an_index_before_requested_track_is_captured():
    background = BACKGROUND.read_text(encoding="utf-8")

    assert "!capturePreferences.language" in background
    assert "if (capturePreferences.language)" in background
    assert "Never fall back to the server API" in background
    assert "server transcript fallback is disabled" in background



@pytest.mark.unit
def test_automated_capture_request_retries_even_when_same_video_is_already_ready():
    content = (ROOT / "chrome-extension" / "content.js").read_text(encoding="utf-8")

    assert "function hasAutomatedCaptureRequest()" in content
    assert "function getAutomatedCapturePreferences()" in content
    assert "capture_preferences: capturePreferences" in content
    assert "writeCapturePreparationDiagnostic" in content
    assert "const hasCurrentUrlParameters = parameterNames.some(" in content
    assert "(name) => pageUrl.searchParams.has(name)" in content
    assert "const automatedCaptureRequested = capturePreferences !== null" in content
    assert "!automatedCaptureRequested" in content



@pytest.mark.unit
def test_phase14_1_automated_intake_records_extension_capture_diagnostics():
    source = (
        ROOT / "scripts" / "phase14_1_automated_intake.py"
    ).read_text(encoding="utf-8")

    assert "def read_page_capture_diagnostic(page: Any)" in source
    assert '"diagnostic": diagnostic' in source
    assert "data-youtube-ai-chat-capture-preparation" in source


def test_bulk_intake_inspection_page_does_not_start_indexing():
    content = (ROOT / "chrome-extension" / "content.js").read_text(encoding="utf-8")

    assert 'searchParams.get("ytai_capture_inspect") === "1"' in content
    assert "if (!automatedInspectionOnly)" in content
    assert "requestIndexPreparation(lastVideoId)" in content
    assert "if (!isAutomatedInspectionOnly())" in content
    assert "requestIndexPreparation(currentVideoId)" in content

@pytest.mark.unit
def test_manifest_installs_timedtext_interceptor_in_main_world_at_document_start():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    entries = manifest["content_scripts"]
    interceptor = next(
        entry for entry in entries
        if "timedtext_interceptor.js" in entry.get("js", [])
    )

    assert interceptor["matches"] == ["https://www.youtube.com/*"]
    assert interceptor["run_at"] == "document_start"
    assert interceptor["world"] == "MAIN"


@pytest.mark.unit
def test_timedtext_interceptor_captures_player_fetch_and_xhr_responses_without_storing_urls():
    interceptor = (
        ROOT / "chrome-extension" / "timedtext_interceptor.js"
    ).read_text(encoding="utf-8")

    assert "const originalFetch = window.fetch" in interceptor
    assert "response.clone()" in interceptor
    assert "clone.text()" in interceptor
    assert "XMLHttpRequest.prototype" not in interceptor
    assert "xhrPrototype.open" in interceptor
    assert "xhrPrototype.send" in interceptor
    assert 'url.pathname.endsWith("/api/timedtext")' in interceptor
    assert "searchParams.get(\"pot\")" in interceptor
    assert "body_length" in interceptor
    assert "stored_body_length" in interceptor
    assert "MAX_TOTAL_BODY_CHARS" in interceptor
    assert "takeLatest(expected)" in interceptor
    assert 'const BUILD_ID = "phase14-1-innertube-ios-timedtext-20261219-r8"' in interceptor
    assert "build_id: BUILD_ID" in interceptor
    assert "rawUrl" not in interceptor.split("return {", 1)[-1]
    assert "console." not in interceptor


@pytest.mark.unit
def test_player_timedtext_capture_uses_original_player_response_instead_of_replaying_po_token_url():
    background = BACKGROUND.read_text(encoding="utf-8")

    capture_start = background.index("async function fetchBrowserTranscriptFromTab(")
    main_world_start = background.index('world: "MAIN"', capture_start)
    main_world_end = background.index("    const mainFrameResult =", main_world_start)
    main_world_capture = background[main_world_start:main_world_end]

    assert "getPlayerTimedTextResponse(track)" in main_world_capture
    assert "window.__YTAI_TIMEDTEXT_CAPTURE_V1__" in main_world_capture
    assert "response.clone" not in main_world_capture
    assert 'fetch(captionUrl.toString()' not in main_world_capture
    assert "isPoTokenGated" in main_world_capture
    assert "empty/unusable responses" in main_world_capture


@pytest.mark.unit
def test_player_timedtext_xml_is_parsed_in_extension_isolated_world():
    background = BACKGROUND.read_text(encoding="utf-8")

    capture_start = background.index("async function fetchBrowserTranscriptFromTab(")
    main_world_start = background.index('world: "MAIN"', capture_start)
    main_world_end = background.index("    const mainFrameResult =", main_world_start)
    main_world_capture = background[main_world_start:main_world_end]

    parser_start = background.index("async function parseCaptionXmlInIsolatedWorld(")
    parser_end = background.index(
        "async function fetchBrowserTranscriptFromTab(",
        parser_start,
    )
    isolated_parser = background[parser_start:parser_end]

    assert "pending_xml_parse: true" in main_world_capture
    assert "xml_payload: xmlPayload" in main_world_capture
    assert 'response.headers.get("content-type")' in main_world_capture
    assert "MAX_XML_RESPONSE_CHARS" in main_world_capture
    assert "CAPTION_RESPONSE_TOO_LARGE" in main_world_capture
    assert "new DOMParser()" not in main_world_capture

    assert 'world: "ISOLATED"' in isolated_parser
    assert 'new DOMParser().parseFromString(' in isolated_parser
    assert '"application/xml"' in isolated_parser
    assert 'querySelector("parsererror")' in isolated_parser
    assert 'getElementsByTagName("*")' in isolated_parser
    assert "CAPTION_XML_PARSE_FAILED" in isolated_parser
    assert "delete capture.xml_payload" in background
    assert "capture.snippets.length > 100000" in background
    assert "totalCharacters > 1500000" in background
    assert "CAPTION_LIMIT_EXCEEDED" in background
    assert "trustedTypes.createPolicy" not in background

@pytest.mark.unit
def test_capture_diagnostic_records_background_worker_build_identity():
    background = BACKGROUND.read_text(encoding="utf-8")
    content = (ROOT / "chrome-extension" / "content.js").read_text(encoding="utf-8")

    assert _read_background_build_id(background)
    assert "globalThis.__YTAI_BACKGROUND_BUILD_ID = EXTENSION_BACKGROUND_BUILD_ID" in background
    assert "background_build_id: EXTENSION_BACKGROUND_BUILD_ID" in background
    assert "background_build_id: response?.background_build_id || null" in content



@pytest.mark.unit
def test_ios_client_version_is_resolved_from_app_store_not_the_watch_page_web_config():
    background = BACKGROUND.read_text(encoding="utf-8")
    capture_start = background.index("async function fetchBrowserTranscriptFromTab(")
    resolver = background[:capture_start]
    main_world_capture = background[
        background.index('world: "MAIN"', capture_start):
        background.index("    const mainFrameResult =", capture_start)
    ]

    assert "https://itunes.apple.com/lookup?id=544007664&country=us" in resolver
    assert 'bundleId === "com.google.ios.youtube"' in resolver
    assert 'credentials: "omit"' in resolver
    assert "IOS_CLIENT_VERSION_CACHE_MS" in resolver
    assert "expectedIOSClientVersion" in main_world_capture
    assert 'readConfig("INNERTUBE_CLIENT_VERSION")' not in main_world_capture
    assert 'readConfig("INNERTUBE_API_KEY")' not in main_world_capture


@pytest.mark.unit
def test_non_gated_direct_timedtext_failure_uses_exact_ios_fallback():
    background = BACKGROUND.read_text(encoding="utf-8")

    capture_start = background.index("async function fetchBrowserTranscriptFromTab(")
    main_world_start = background.index('world: "MAIN"', capture_start)
    main_world_end = background.index("    const mainFrameResult =", main_world_start)
    main_world_capture = background[main_world_start:main_world_end]

    direct_fallback = main_world_capture.index(
        'responseSource = "youtube_timedtext_direct_fallback";'
    )
    ios_fallback = main_world_capture.index(
        "const iosFallback = await fetchInnertubeTimedTextFallback(track);",
        direct_fallback,
    )
    assert ios_fallback > direct_fallback
    assert "directLooksLikeHtml" in main_world_capture
    assert "directLooksLikeJson3" in main_world_capture
    assert "directLooksLikeTimedTextXml" in main_world_capture
    assert "youtube_innertube_ios_timedtext_fallback" in main_world_capture
    assert "languageBase(candidate) !== targetLanguage" in main_world_capture
    assert "(candidate?.kind === \"asr\") !== targetGenerated" in main_world_capture


@pytest.mark.unit
def test_po_token_gated_web_track_falls_back_to_exact_ios_innertube_timedtext_track():
    background = BACKGROUND.read_text(encoding="utf-8")

    capture_start = background.index("async function fetchBrowserTranscriptFromTab(")
    main_world_start = background.index('world: "MAIN"', capture_start)
    main_world_end = background.index("    const mainFrameResult =", main_world_start)
    main_world_capture = background[main_world_start:main_world_end]

    assert "const fetchInnertubeTimedTextFallback = async (track) =>" in main_world_capture
    assert "expectedIOSClientVersion" in main_world_capture
    assert 'readConfig("INNERTUBE_API_KEY")' not in main_world_capture
    assert 'readConfig("INNERTUBE_CLIENT_VERSION")' not in main_world_capture
    assert 'clientName: "IOS"' in main_world_capture
    assert '"X-YouTube-Client-Name": "5"' in main_world_capture
    assert '"X-YouTube-Client-Version": clientVersion' in main_world_capture
    assert 'credentials: "omit"' in main_world_capture
    assert "contentCheckOk: true" in main_world_capture
    assert "racyCheckOk: true" in main_world_capture
    assert '"/youtubei/v1/player"' in main_world_capture
    assert 'timedTextUrl.searchParams.set("fmt", "json3")' in main_world_capture
    assert 'candidateUrl.searchParams.get("tlang")' in main_world_capture
    assert '(candidate?.kind === "asr") !== targetGenerated' in main_world_capture
    assert "const matchingTrackCandidates = alternateTracks.filter(" in main_world_capture
    assert "const exactVssCandidates = matchingTrackCandidates.filter(" in main_world_capture
    assert "candidate.vssId === track.vssId" in main_world_capture
    assert "matchingTrackCandidates.length === 1" in main_world_capture
    assert "const withIOSFallback = async (result) =>" in main_world_capture
    assert "Try the alternate exact-track client after any unsuccessful" in main_world_capture
    assert "if (requirePoToken) {" in main_world_capture
    assert "fallbackDiagnostic" in main_world_capture
    # The IOS timed-text fallback must not reuse or construct WEB get_panel/player params.
    # The modern transcript-panel route has its own explicit, exact-vssId params contract.
    fallback_start = main_world_capture.index(
        "const fetchInnertubeTimedTextFallback = async (track) =>"
    )
    fallback_end = main_world_capture.index(
        "let panelTrackWitness = null;",
        fallback_start,
    )
    ios_fallback = main_world_capture[fallback_start:fallback_end]
    assert "params:" not in ios_fallback
    assert 'source: "youtube_player_timedtext"' in main_world_capture


@pytest.mark.unit
def test_po_token_fallback_runs_when_no_matching_tokenized_response_arrives():
    background = BACKGROUND.read_text(encoding="utf-8")
    capture_start = background.index("async function fetchBrowserTranscriptFromTab(")
    main_world_start = background.index('world: "MAIN"', capture_start)
    main_world_end = background.index("    const mainFrameResult =", main_world_start)
    main_world_capture = background[main_world_start:main_world_end]

    deadline = main_world_capture.index(
        "const deadline = Date.now() + (requirePoToken ? 9500 : 4000);"
    )
    fallback_branch = main_world_capture.index(
        "// Try the alternate exact-track client after any unsuccessful",
        deadline,
    )
    assert fallback_branch > deadline
    fallback_gate = main_world_capture.rfind(
        "if (requirePoToken) {",
        deadline,
        fallback_branch,
    )
    assert deadline < fallback_gate < fallback_branch
    fallback_return = main_world_capture.index(
        "return await withIOSFallback({",
        fallback_branch,
    )
    assert fallback_return > fallback_branch
    assert "return await withIOSFallback(unavailable);" in main_world_capture
    assert "if (requirePoToken && emptyResponses > 0) {\n                    const fallback" not in main_world_capture

    helper_start = main_world_capture.index(
        "const withIOSFallback = async (result) =>"
    )
    helper_end = main_world_capture.index("\n                };", helper_start) + len("\n                };")
    fallback_helper = main_world_capture[helper_start:helper_end]

    # This is a source-contract test, not a JavaScript-runtime test. Keep the
    # unit suite independent of Node.js while verifying the fallback's guards
    # and the exact-track fallback call.
    guard_start = fallback_helper.index("if (")
    guard_return = fallback_helper.index("return result;", guard_start)
    fallback_call = fallback_helper.index(
        "const fallback = await fetchInnertubeTimedTextFallback(track);"
    )
    assert guard_start < guard_return < fallback_call

    guard = fallback_helper[guard_start:fallback_call]
    assert "!requirePoToken" in guard
    assert "result.response" in guard
    assert "result.error" in guard
    assert "result.videoChanged" in guard

    assert "...result" in fallback_helper
    assert "fallback.diagnostic" in fallback_helper
    assert "if (fallback.response) enriched.response = fallback.response;" in fallback_helper
    assert "if (fallback.error) enriched.error = fallback.error;" in fallback_helper
    assert "return enriched;" in fallback_helper



@pytest.mark.unit
def test_timedtext_interceptor_build_identity_is_passed_into_the_injected_main_world_function():
    background = BACKGROUND.read_text(encoding="utf-8")
    interceptor = (
        ROOT / "chrome-extension" / "timedtext_interceptor.js"
    ).read_text(encoding="utf-8")

    expected_interceptor_build = "phase14-1-innertube-ios-timedtext-20261219-r8"
    capture_start = background.index("async function fetchBrowserTranscriptFromTab(")
    main_world_start = background.index("    const results = await chrome.scripting.executeScript({", capture_start)
    main_world_end = background.index("    const mainFrameResult =", main_world_start)
    injected_capture = background[main_world_start:main_world_end]

    assert f'const TIMEDTEXT_INTERCEPTOR_BUILD_ID = "{expected_interceptor_build}"' in background
    assert f'const BUILD_ID = "{expected_interceptor_build}"' in interceptor
    assert "iosClientVersion" in background
    assert "iosClientVersionLookupError" in background
    assert "args: [" in injected_capture
    assert "TIMEDTEXT_INTERCEPTOR_BUILD_ID," in injected_capture
    assert "iosClientVersion," in injected_capture
    assert "iosClientVersionLookupError" in injected_capture
    assert 'expectedInterceptorBuildId = ""' in injected_capture
    assert "interceptor.build_id !== expectedInterceptorBuildId" in injected_capture
    assert "interceptor.build_id !== TIMEDTEXT_INTERCEPTOR_BUILD_ID" not in injected_capture




@pytest.mark.unit
def test_exact_track_request_is_snapshotted_before_youtube_rewrites_the_watch_url():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    bootstrap = (
        ROOT / "chrome-extension" / "capture_request_bootstrap.js"
    ).read_text(encoding="utf-8")
    content = (
        ROOT / "chrome-extension" / "content.js"
    ).read_text(encoding="utf-8")

    bootstrap_entry = next(
        entry for entry in manifest["content_scripts"]
        if "capture_request_bootstrap.js" in entry.get("js", [])
    )
    content_entry = next(
        entry for entry in manifest["content_scripts"]
        if "content.js" in entry.get("js", [])
    )

    assert bootstrap_entry["matches"] == ["https://www.youtube.com/*"]
    assert bootstrap_entry["run_at"] == "document_start"
    assert bootstrap_entry["world"] == "ISOLATED"
    assert content_entry.get("run_at", "document_idle") == "document_idle"

    for parameter in (
        "ytai_capture_language",
        "ytai_capture_generated",
        "ytai_capture_method",
    ):
        assert parameter in bootstrap

    assert "new URL(window.location.href)" in bootstrap
    assert 'status: "captured"' in bootstrap
    assert 'status: "no_capture_parameters"' in bootstrap
    assert "data-youtube-ai-chat-early-capture-request" in bootstrap
    assert "MutationObserver" in bootstrap
    assert "document_start_bootstrap" in content
    assert "const currentVideoId = getVideoId();" in content
    assert "earlyRequest.video_id === currentVideoId" in content
    assert "removeAttribute(EARLY_CAPTURE_REQUEST_ATTRIBUTE)" in content
    assert "capture_request_source: captureRequestSourceForRequest" in content


@pytest.mark.unit
def test_capture_request_diagnostic_distinguishes_early_snapshot_from_live_url():
    content = (
        ROOT / "chrome-extension" / "content.js"
    ).read_text(encoding="utf-8")

    assert 'captureRequestSource = "current_url"' in content
    assert 'captureRequestSource = "document_start_bootstrap"' in content
    assert 'captureRequestSource = "document_start_no_capture_parameters"' in content
    assert 'captureRequestSource = "document_start_bootstrap_missing"' in content
    assert "capture_request_source: captureRequestSourceForRequest" in content



@pytest.mark.unit
def test_early_exact_track_preferences_are_retained_for_same_video_retries_only():
    content = (
        ROOT / "chrome-extension" / "content.js"
    ).read_text(encoding="utf-8")

    assert "let retainedAutomatedCaptureRequest = null" in content
    assert "retainedAutomatedCaptureRequest.video_id !== currentVideoId" in content
    assert "retainedAutomatedCaptureRequest.video_id === currentVideoId" in content
    assert 'retainedAutomatedCaptureRequest.source === "document_start_bootstrap"' in content
    assert '"document_start_bootstrap_reused"' in content
    assert '"current_url_reused"' in content

@pytest.mark.unit
def test_transcript_panel_track_mismatch_reports_panel_and_player_evidence_without_relaxing_gate():
    background = BACKGROUND.read_text(encoding="utf-8")
    panel_capture_start = background.index("const captureTranscriptFromPanel = async () =>")
    mismatch_start = background.index('code: "TRANSCRIPT_PANEL_TRACK_MISMATCH"', panel_capture_start)
    rows_collection_start = background.index("const collected = new Map();", panel_capture_start)
    mismatch_block = background[mismatch_start:rows_collection_start]

    assert "panel_target_id:" in mismatch_block
    assert "panel_data_target_id:" in mismatch_block
    assert "panel_dom_variant:" in mismatch_block
    assert "panel_language_evidence:" in mismatch_block
    assert "panel_language_controls:" in mismatch_block
    assert "panel_discovery:" in mismatch_block
    assert "player_set_option_available:" in mismatch_block
    assert "player_get_option_available:" in mismatch_block
    assert "player_selection_error:" in mismatch_block
    assert "player_selected_track:" in mismatch_block
    assert "requested_track:" in mismatch_block
    assert "player_available_track_candidates:" in mismatch_block
    assert "player_eligible_requested_track_candidates:" in mismatch_block

    # A player's CC selection is diagnostic evidence only. The requested-panel
    # check must continue to run before any transcript rows are collected.
    track_check_start = background.index(
        "const panelTrackConfirmationDeadline", panel_capture_start
    )
    track_gate_start = background.index(
        "if (\n                    requestedLanguage &&", track_check_start
    )
    assert track_gate_start < rows_collection_start
    assert "panelConfirmsRequestedTrack()" in background[track_check_start:rows_collection_start]
    assert "const selectedTrack = requestedLanguage" in background[panel_capture_start:rows_collection_start]

@pytest.mark.unit
def test_exact_panel_variant_resolution_uses_full_track_inventory_and_rejects_ambiguous_labels():
    background = BACKGROUND.read_text(encoding="utf-8")
    panel_capture_start = background.index("const captureTranscriptFromPanel = async () =>")
    matcher_start = background.index(
        "const findPanelTrackCandidates = (languageLabel) =>",
        panel_capture_start,
    )
    matcher_end = background.index("let panel = expandedPanel();", matcher_start)
    matcher = background[matcher_start:matcher_end]

    # The panel label is resolved against all player tracks, not the request-
    # filtered orderedTracks list.
    assert "return captionTracks.filter((track) => {" in matcher
    assert r'replace(/\s+/g, " ")' in matcher
    assert "orderedTracks.find(" not in matcher
    assert "normalizedLabel.includes(trackLabel)" in matcher
    assert "trackLabel.includes(normalizedLabel)" in matcher

    verification_start = background.index(
        "let panelLanguage = readPanelLanguage(panel);", panel_capture_start
    )
    collection_start = background.index("const collected = new Map();", panel_capture_start)
    verification = background[verification_start:collection_start]
    assert "panelTrackMatches.length === 1" in verification
    assert "panelTrackMatches.length > 1" not in verification or (
        "panelTrackMatches.length === 1" in verification
    )
    assert "panel_track_match_count: panelTrackMatches.length" in background
    assert "panel_track_match_ambiguous: panelTrackMatches.length > 1" in background
    assert "panel_track_match_candidates: panelTrackMatches.slice(0, 12).map(" in background
    assert "panelConfirmsRequestedTrack()" in verification
    assert verification.index("panelConfirmsRequestedTrack()") < collection_start - verification_start

@pytest.mark.unit
def test_modern_transcript_panel_api_uses_native_params_and_verifies_response_track_metadata():
    background = BACKGROUND.read_text(encoding="utf-8")
    panel_capture_start = background.index("const captureTranscriptFromPanel = async () =>")
    api_start = background.index(
        "const captureModernPanelViaGetPanel = async () =>",
        panel_capture_start,
    )
    api_end = background.index(
        "const findPanelTrackCandidates = (languageLabel) =>",
        api_start,
    )
    api = background[api_start:api_end]

    assert 'panelId: "PAmodern_transcript_view"' in api
    assert '"/youtubei/v1/get_panel?prettyPrint=false"' in api
    assert "INNERTUBE_CLIENT_VERSION" in api
    assert 'credentials: "omit"' in api
    assert "encodeBytesField(6, encoder.encode(requestedTrack.vssId))" in api
    assert "selectedTrackId = decodeTextField(selectedParams, 6)" in api
    assert "0x18, 0x02" in api
    assert re.search(r"encodeBytesField\(\s*149,", api)
    assert "collectSelectedTrackEvidence" in api
    assert "selectedLanguageCode" in api
    assert "selectedTrackKind" in api
    assert "node.selected === true || node.isSelected === true" in api
    assert "const selectedTrackMetadataProven = (" in api
    assert "uniqueMetadataResolvedTracks[0].vssId === requestedTrack.vssId" in api
    assert "track_witness:selectedTrackMetadataProven ? null : (panelTrackWitness || null)" in api
    assert "requestedTrack.languageCode" in api
    assert "selectedVideoId !== expectedVideoId" in api
    assert "selectedTrackEvidence.length === 1" in api
    assert "uniqueMetadataResolvedTracks[0].vssId === requestedTrack.vssId" in api
    assert "modern_panel_response:responseData" in api
    assert "pending_modern_panel_parse:true" in api
    assert re.search(r'source\s*:\s*"youtube_transcript_panel"', api)
    assert 'clientVersion = "2.20261020.01.00"' not in api

    # The requested player track is selected before get_panel is requested.
    player_selection = background.index(
        'player.setOption("captions", "track", {',
        panel_capture_start,
    )
    invocation = background.index(
        "const modernPanelCapture = await captureModernPanelViaGetPanel();",
        panel_capture_start,
    )
    assert player_selection < invocation
    assert "const selectionDeadline = Date.now() + 3000;" in background[player_selection:invocation]
    assert "playerSelectionConfirmed = true" in background[player_selection:invocation]
    dom_fallback = background.index("if (!panel) {", invocation)
    assert invocation < dom_fallback
    assert "if (modernPanelCapture.stop)" in background[invocation:dom_fallback]
    assert "pending_modern_panel_parse:true" in api
    assert "parseModernPanelTranscript(panelResponse,panelContext)" in background


@pytest.mark.unit
def test_modern_panel_params_include_exact_requested_vssid_and_keep_ios_request_separate():
    background = BACKGROUND.read_text(encoding="utf-8")
    panel_capture_start = background.index("const captureTranscriptFromPanel = async () =>")
    api_start = background.index(
        "const captureModernPanelViaGetPanel = async () =>",
        panel_capture_start,
    )
    api_end = background.index(
        "const findPanelTrackCandidates = (languageLabel) =>",
        api_start,
    )
    modern_api = background[api_start:api_end]

    assert re.search(r"encodeBytesField\(\s*149,", modern_api)
    assert "encodeBytesField(1, encoder.encode(expectedVideoId))" in modern_api
    assert "0x18, 0x02" in modern_api
    assert "encodeBytesField(6, encoder.encode(requestedTrack.vssId))" in modern_api
    assert "params: encodedParams" in modern_api

    capture_start = background.index("async function fetchBrowserTranscriptFromTab(")
    main_world_start = background.index('world: "MAIN"', capture_start)
    main_world_end = background.index("    const mainFrameResult =", main_world_start)
    main_world = background[main_world_start:main_world_end]
    fallback_start = main_world.index(
        "const fetchInnertubeTimedTextFallback = async (track) =>"
    )
    fallback_end = main_world.index(
        "let panelTrackWitness = null;",
        fallback_start,
    )
    ios_fallback = main_world[fallback_start:fallback_end]
    assert "params:" not in ios_fallback


@pytest.mark.unit
def test_modern_panel_missing_track_echo_requires_exact_player_witness_and_explicit_mismatches_reject():
    background = BACKGROUND.read_text(encoding="utf-8")
    panel_capture_start = background.index("const captureTranscriptFromPanel = async () =>")
    api_start = background.index("const captureModernPanelViaGetPanel = async () =>", panel_capture_start)
    api_end = background.index("const findPanelTrackCandidates = (languageLabel) =>", api_start)
    api = background[api_start:api_end]

    assert "continuationCommand?.request !==" in api
    assert '"CONTINUATION_REQUEST_TYPE_GET_PANEL"' in api
    assert api.index("continuationCommand?.request !==") < api.index("const token = continuationCommand?.token")

    # A missing video echo is still unverified and cannot be accepted.
    video_missing_start = api.index("if (!selectedVideoId)")
    video_mismatch_start = api.index("if (selectedVideoId !== expectedVideoId)", video_missing_start)
    video_missing = api[video_missing_start:video_mismatch_start]
    assert 'reason: "modern_panel_video_selection_unverifiable"' in video_missing
    assert 'fallback: "strict_dom"' in video_missing
    assert "stop: true" not in video_missing

    # An echoed continuation VSSID is not panel-owned track proof. Metadata can
    # bypass the witness only when exactly one panel-owned language/kind record
    # maps to the exact requested player-track VSSID.
    assert "const selectedTrackMetadataProven = (" in api
    assert "selectedTrackEvidence.length === 1" in api
    assert "uniqueMetadataResolvedTracks[0].vssId === requestedTrack.vssId" in api
    assert "const continuationResolvedTracks" not in api
    assert "!selectedTrackMetadataProven" in api
    assert "!panelTrackWitness || !panelWitnessEligible" in api
    assert 'reason: "modern_panel_track_selection_unverifiable"' in api
    assert 'exact_player_track_witness_available: Boolean(' in api
    assert "uniqueMetadataResolvedTracks.length !== 1" in api
    assert "selectedTrackEvidence.length > 1" in api
    assert 'fallback: "strict_dom"' in api
    assert "if (selectedTrackEvidence.length === 1 &&" in api

    # A conflicting continuation identity remains terminal.
    continuation_mismatch_start = api.index(
        "if (selectedTrackId && selectedTrackId !== requestedTrack.vssId)"
    )
    continuation_mismatch_end = api.index(
        "if (\n                        selectedTrackEvidence.length > 1 ||",
        continuation_mismatch_start
    )
    continuation_mismatch = api[continuation_mismatch_start:continuation_mismatch_end]
    assert "stop: true" in continuation_mismatch
    assert 'code: "TRANSCRIPT_PANEL_TRACK_MISMATCH"' in continuation_mismatch
    track_mismatch_start = api.index(
        "if (selectedTrackEvidence.length === 1 &&\n                        !selectedTrackMetadataProven)"
    )
    track_mismatch_end = api.index("if (!selectedTrackMetadataProven &&", track_mismatch_start)
    track_mismatch = api[track_mismatch_start:track_mismatch_end]
    assert "stop: true" in track_mismatch
    assert 'code: "TRANSCRIPT_PANEL_TRACK_MISMATCH"' in track_mismatch

    # The witness is transient, compared outside the page MAIN world, and does
    # not change the indexed acquisition route.
    witness_loop = background.index("const attempts = panelRouteRequested")
    panel_invocation = background.index("const panelCapture = await captureTranscriptFromPanel();")
    assert witness_loop < panel_invocation
    assert "track_witness:selectedTrackMetadataProven ? null : (panelTrackWitness || null)" in api
    validation_start = background.index("const trackWitness = capture.track_witness || null;")
    validation_end = background.index("// Apply the same indexing limits after either parser", validation_start)
    outer_validation = background[validation_start:validation_end]
    assert "delete capture.track_witness" in outer_validation
    assert "orderedTextAlignmentMatches" in outer_validation
    assert "ordered_5gram_lcs_alignment" in outer_validation
    assert "REQUIRED_ORDERED_SHINGLE_COVERAGE = 0.995" in outer_validation
    assert "matched_ordered_shingle_count" in outer_validation
    assert 'error.errorCode = "TRANSCRIPT_PANEL_TRACK_MISMATCH"' in outer_validation
    assert "error.browserDiagnostic = {" in outer_validation
    assert "exact_normalized_text_matches" in outer_validation
    assert "ordered_text_alignment_matches: orderedTextAlignmentMatches" in outer_validation
    assert "terminal_timestamp_within_tolerance" in outer_validation
    assert "panel_api_attempt: modernPanelApiDiagnostic" in background
    assert "panel_track_confirmed_by_dom: panelConfirmsRequestedTrack()" in background
    assert "panel_track_identity_source" in outer_validation
    assert r".match(/[\p{L}\p{N}]+/gu)" in background
    assert re.search(r'source\s*:\s*"youtube_transcript_panel"', api)
    assert 'acquisition_method: capture.source || "youtube_player_timedtext"' in background

@pytest.mark.unit
def test_ios_version_lookup_runs_for_exact_language_capture_even_without_route_pin():
    background = BACKGROUND.read_text(encoding="utf-8")
    start = background.index('let iosClientVersion = "";')
    end = background.index("const results = await chrome.scripting.executeScript({", start)
    lookup_guard = background[start:end]
    assert "if (capturePreferences?.language)" in lookup_guard
    assert "capturePreferences?.acquisition_method" not in lookup_guard


@pytest.mark.unit
def test_exact_track_selection_rejects_unknown_manual_kind_and_ambiguous_candidates():
    background = BACKGROUND.read_text(encoding="utf-8")
    start = background.index('const languagePriority = ["en", "hi", "ur", "ar"]')
    end = background.index("const captionText = (track) =>", start)
    selector = background[start:end]
    assert "const trackMatchesVariant = (track, generated) =>" in selector
    assert 'return kind === undefined || kind === "";' in selector
    assert 'typeof kind === "string" && kind.trim().toLowerCase() === "asr"' in selector
    assert "const trackHasExactIdentity = (track) =>" in selector
    assert "const trackHasTimedTextUrl = (track) =>" in selector
    assert 'requestedAcquisitionMethod !== "youtube_player_timedtext"' in selector
    assert "trackHasTimedTextUrl(track)" in selector
    assert "REQUESTED_CAPTION_TRACK_AMBIGUOUS" in selector
    assert "preferredEligibleTracks.length > 1" in selector
