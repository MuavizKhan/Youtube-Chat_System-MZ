/**
 * background.js
 *
 * Manifest V3 service worker.
 *
 * Responsibilities:
 * 1. Toggle the YouTube AI chat panel when the extension icon
 *    is clicked.
 * 2. Forward chat requests from content.js to FastAPI.
 * 3. Validate requests and video identity.
 * 4. Handle backend/network errors.
 * 5. Return the complete RAG response, including sources.
 */

importScripts("config.js");
importScripts("modern_panel_parser.js");

// ============================================================
// CONFIGURATION
// ============================================================


const EXTENSION_BACKGROUND_BUILD_ID = "phase14-2-final-acceptance-20261229-r2";
const TIMEDTEXT_INTERCEPTOR_BUILD_ID = "phase14-1-innertube-ios-timedtext-20261219-r8";
// Exposed only in the extension service-worker global so the automation
// runner can verify that Chromium actually loaded this checkout's worker.
globalThis.__YTAI_BACKGROUND_BUILD_ID = EXTENSION_BACKGROUND_BUILD_ID;

// The watch page exposes its WEB client version, which must not be reused for
// an IOS InnerTube request. Resolve the public YouTube iOS app version instead.
const IOS_CLIENT_VERSION_LOOKUP_URL =
    "https://itunes.apple.com/lookup?id=544007664&country=us";
const IOS_CLIENT_VERSION_CACHE_MS = 6 * 60 * 60 * 1000;
let cachedIOSClientVersion = "";
let cachedIOSClientVersionExpiresAt = 0;
let iosClientVersionLookupPromise = null;

async function resolveCurrentIOSClientVersion() {
    if (
        cachedIOSClientVersion &&
        Date.now() < cachedIOSClientVersionExpiresAt
    ) {
        return cachedIOSClientVersion;
    }
    if (iosClientVersionLookupPromise) {
        return iosClientVersionLookupPromise;
    }

    iosClientVersionLookupPromise = (async () => {
        const controller = new AbortController();
        const timeoutId = setTimeout(() => controller.abort(), 8000);
        try {
            const response = await fetch(IOS_CLIENT_VERSION_LOOKUP_URL, {
                method: "GET",
                credentials: "omit",
                cache: "no-store",
                headers: { "Accept": "application/json" },
                signal: controller.signal
            });
            if (!response.ok) {
                throw new Error(
                    "Apple App Store lookup returned HTTP " + response.status + "."
                );
            }

            const payload = await response.json();
            const app = Array.isArray(payload?.results)
                ? payload.results.find((item) =>
                    item?.bundleId === "com.google.ios.youtube"
                )
                : null;
            const version = String(app?.version || "").trim();
            if (!/^\d+(?:\.\d+){1,3}$/.test(version)) {
                throw new Error(
                    "Apple App Store lookup did not return a valid YouTube iOS version."
                );
            }

            cachedIOSClientVersion = version;
            cachedIOSClientVersionExpiresAt =
                Date.now() + IOS_CLIENT_VERSION_CACHE_MS;
            return version;
        } finally {
            clearTimeout(timeoutId);
        }
    })();

    try {
        return await iosClientVersionLookupPromise;
    } finally {
        iosClientVersionLookupPromise = null;
    }
}

const BACKEND_URL =
    `${BACKEND_BASE_URL}/chat`;

const CHAT_JOB_STATUS_URL =
    `${BACKEND_BASE_URL}/chat/jobs`;

const INDEX_URL =
    `${BACKEND_BASE_URL}/index`;

const INDEX_STATUS_URL =
    `${BACKEND_BASE_URL}/index`;

const INDEX_BROWSER_TRANSCRIPT_URL =
    `${BACKEND_BASE_URL}/index/browser-transcript`;

const FEEDBACK_URL =
    `${BACKEND_BASE_URL}/feedback`;

const REQUEST_TIMEOUT_MS =
    15000;

// Targeted chat requests remain synchronous. Whole-video jobs return quickly
// and are polled separately by the content script through short-lived messages.
const CHAT_REQUEST_TIMEOUT_MS =
    240000;

const CONTENT_SCRIPT_MARKER =
    "data-youtube-ai-chat-content-version";

// Keep capture flights isolated to their originating tab. Two tabs can show
// the same video and request the same track while having independent player
// navigation lifecycles; one tab's VIDEO_CHANGED failure must not be returned
// to another tab. The backend still coalesces durable indexing by video and
// reconciles identical transcript fingerprints.
const indexPreparationFlights = new Map();
const indexPreparationFlightStates = new Map();

function cancelIndexPreparationFlightsForTab(tabId) {
    for (const [flightKey, flightState] of indexPreparationFlightStates.entries()) {
        if (flightState.tabId !== tabId || flightState.cancelled) {
            continue;
        }

        flightState.cancelled = true;
        flightState.requestController?.abort();
        flightState.resolveFlight({
            success: false,
            error_code: "BROWSER_TAB_CLOSED",
            error: "This YouTube tab was closed before caption preparation finished."
        });
    }
}

chrome.tabs.onRemoved.addListener(cancelIndexPreparationFlightsForTab);

// Bound the browser-side player/panel capture so a stuck page script cannot
// leave a preparation flight pending indefinitely. Tests lower this value in
// the service worker to exercise the same timeout path without long sleeps.
let browserCaptureTimeoutMs = 75_000;

async function injectFreshYouTubeContentScript(tabId) {
    if (typeof tabId !== "number" || !chrome.scripting?.executeScript) {
        return false;
    }

    try {
        // Remove only this extension's old UI and marker. An orphaned content
        // script cannot reconnect to a newly loaded extension runtime.
        await chrome.scripting.executeScript({
            target: { tabId },
            world: "ISOLATED",
            func: (markerName) => {
                document.documentElement?.removeAttribute(markerName);
                document.getElementById("youtube-ai-chat-launcher")?.remove();
                document.getElementById("youtube-ai-chat")?.remove();
            },
            args: [CONTENT_SCRIPT_MARKER]
        });

        await chrome.scripting.insertCSS({
            target: { tabId },
            files: ["style.css"]
        });

        // document_start injection is unavailable for an already-open tab, so
        // install the same page-world request observer during lifecycle recovery.
        await chrome.scripting.executeScript({
            target: { tabId },
            world: "MAIN",
            files: ["timedtext_interceptor.js"]
        });

        await chrome.scripting.executeScript({
            target: { tabId },
            world: "ISOLATED",
            files: ["content.js"]
        });

        console.info(
            "YouTube AI content script reattached after extension lifecycle change.",
            { tabId }
        );
        return true;
    } catch (error) {
        console.warn(
            "Could not reattach the YouTube AI content script.",
            { tabId, error: String(error?.message || error) }
        );
        return false;
    }
}

async function ensureYouTubeContentScript(tabId) {
    try {
        const response = await chrome.tabs.sendMessage(tabId, {
            type: "extension_ping"
        });
        if (response?.success === true) {
            return true;
        }
    } catch (_error) {
        // No live content script is listening; inject a fresh isolated world.
    }

    return injectFreshYouTubeContentScript(tabId);
}

async function reconnectOpenYouTubeTabs() {
    const tabs = await chrome.tabs.query({
        url: ["https://www.youtube.com/*"]
    });

    await Promise.all(
        tabs
            .filter((tab) => typeof tab.id === "number")
            .map((tab) => ensureYouTubeContentScript(tab.id))
    );
}

// Chrome leaves an already-injected content script orphaned when an
// extension is reloaded or updated. Reattach a current script to open
// YouTube tabs so users do not have to guess which page needs refreshing.
chrome.runtime.onInstalled.addListener((details) => {
    if (details.reason !== "install" && details.reason !== "update") {
        return;
    }

    void reconnectOpenYouTubeTabs().catch((error) => {
        console.warn(
            "Could not reconnect existing YouTube tabs after extension update.",
            error
        );
    });
});

// Chrome 157+ also reports manual reloads and re-enables through this event.
// Keep it optional so older supported Chrome versions retain onInstalled
// recovery without referencing an unavailable API.
if (chrome.runtime.onExtensionLoaded?.addListener) {
    chrome.runtime.onExtensionLoaded.addListener(() => {
        void reconnectOpenYouTubeTabs().catch((error) => {
            console.warn(
                "Could not reconnect YouTube tabs after the extension was loaded.",
                error
            );
        });
    });
}



// ============================================================
// 1. EXTENSION ACTION → TOGGLE CHAT
// ============================================================

chrome.action.onClicked.addListener(
    async (tab) => {

        const tabId =
            tab?.id;

        if (
            typeof tabId !== "number"
        ) {
            return;
        }

        const tabUrl =
            tab?.url || "";

        // Only operate on YouTube pages.
        if (
            !isYouTubeUrl(tabUrl)
        ) {
            return;
        }

        let ping = null;
        try {
            ping = await chrome.tabs.sendMessage(tabId, {
                type: "extension_ping"
            });
        } catch (_error) {
            // The tab may still have a content script from an invalidated
            // extension context.
        }

        if (ping?.success !== true) {
            const recovered = await injectFreshYouTubeContentScript(tabId);
            if (!recovered) {
                return;
            }
        }

        try {
            await chrome.tabs.sendMessage(tabId, {
                type: "toggle_chat"
            });
        } catch (error) {
            console.warn(
                "YouTube AI content script did not respond after recovery.",
                error
            );
        }
    }
);


// ============================================================
// 2. CONTENT SCRIPT → BACKEND
// ============================================================

chrome.runtime.onMessage.addListener(
    (
        message,
        sender,
        sendResponse
    ) => {

        if (!message) {
            return;
        }

        if (message.type === "prepare_index") {
            const videoId = normalizeString(message.video_id);
            const senderUrl = sender?.tab?.url || "";
            const pageVideoId = extractVideoIdFromUrl(senderUrl);

            if (!isYouTubeUrl(senderUrl) || !videoId || pageVideoId !== videoId) {
                sendResponse({
                    success: false,
                    error: "Index preparation must originate from the current YouTube video."
                });
                return;
            }

            dispatchIndexPreparation(
                videoId,
                sender?.tab?.id,
                senderUrl,
                message.capture_preferences,
                sendResponse
            );
            return true;
        }

        if (message.type === "index_status") {
            const videoId = normalizeString(message.video_id);
            const senderUrl = sender?.tab?.url || "";
            const pageVideoId = extractVideoIdFromUrl(senderUrl);

            if (!isYouTubeUrl(senderUrl) || !videoId || pageVideoId !== videoId) {
                sendResponse({
                    success: false,
                    error: "Index status requests must originate from the current YouTube video."
                });
                return;
            }

            handleIndexStatus(videoId, sendResponse);
            return true;
        }

        if (message.type === "chat_job_status") {
            const videoId = normalizeString(message.video_id);
            const jobId = normalizeString(message.job_id);
            const senderUrl = sender?.tab?.url || "";
            const pageVideoId = extractVideoIdFromUrl(senderUrl);

            if (
                !isYouTubeUrl(senderUrl) ||
                !videoId ||
                pageVideoId !== videoId ||
                !/^[a-f0-9]{32}$/i.test(jobId)
            ) {
                sendResponse({
                    success: false,
                    error: "Video-summary status requests must originate from the matching YouTube video."
                });
                return;
            }

            handleChatJobStatus(jobId, videoId, sendResponse);
            return true;
        }

        if (message.type === "feedback") {
            const senderUrl = sender?.tab?.url || "";
            const feedback = message.feedback && typeof message.feedback === "object"
                ? message.feedback
                : null;
            const videoId = normalizeString(feedback?.video_id);
            const pageVideoId = extractVideoIdFromUrl(senderUrl);

            if (!isYouTubeUrl(senderUrl) || !feedback || !videoId || pageVideoId !== videoId) {
                sendResponse({
                    success: false,
                    error: "Feedback must originate from the YouTube video being rated."
                });
                return;
            }

            handleFeedbackSubmission(feedback, sendResponse);
            return true;
        }

        if (message.type !== "chat") {
            return;
        }

        const videoId =
            normalizeString(
                message.video_id
            );

        const question =
            normalizeString(
                message.question
            );

        const history =
            normalizeConversationHistory(
                message.history
            );

        // ----------------------------------------------------
        // Sender information
        // ----------------------------------------------------

        const senderUrl =
            sender?.tab?.url || "";

        // ----------------------------------------------------
        // Validate sender
        // ----------------------------------------------------

        if (
            !isYouTubeUrl(senderUrl)
        ) {

            sendResponse({
                success: false,
                error:
                    "Chat requests must originate from a YouTube page."
            });

            return;
        }

        // ----------------------------------------------------
        // Validate request
        // ----------------------------------------------------

        if (!videoId) {

            sendResponse({
                success: false,
                error:
                    "No YouTube video ID was found."
            });

            return;
        }

        if (!question) {

            sendResponse({
                success: false,
                error:
                    "Question cannot be empty."
            });

            return;
        }

        // ----------------------------------------------------
        // Verify the video has not changed
        // ----------------------------------------------------

        const pageVideoId =
            extractVideoIdFromUrl(
                senderUrl
            );

        if (
            pageVideoId &&
            pageVideoId !== videoId
        ) {

            sendResponse({
                success: false,
                error:
                    "The video changed before the request was processed."
            });

            return;
        }

        // ----------------------------------------------------
        // Run async backend request
        // ----------------------------------------------------

        handleChatRequest(
            {
                videoId,
                question,
                history
            },
            sendResponse
        );

        // Important:
        // Keep the message channel open while the async
        // FastAPI request is running.
        return true;
    }
);


// ============================================================
 // 3. PREPARE VIDEO INDEX
 // ============================================================

const MAX_CAPTION_XML_RESPONSE_CHARS = 8000000;

// The timed-text request must run in YouTube's MAIN world so it can reuse the
// player's authenticated request and proof-of-origin token. XML parsing is
// deliberately separate: page CSP/Trusted Types must not control extension
// parsing, and the response body must never enter diagnostics or persistence.
async function parseCaptionXmlInIsolatedWorld(tabId, videoId, rawXml) {
    if (
        typeof rawXml !== "string" ||
        !rawXml.trim() ||
        rawXml.length > MAX_CAPTION_XML_RESPONSE_CHARS
    ) {
        const error = new Error("The caption XML response is empty or exceeds the parsing safety limit.");
        error.errorCode = "CAPTION_RESPONSE_TOO_LARGE";
        throw error;
    }

    let parseResults;
    try {
        parseResults = await chrome.scripting.executeScript({
            target: { tabId },
            world: "ISOLATED",
            args: [videoId, rawXml],
            func: (expectedVideoId, raw) => {
                const currentVideoId = () => {
                    try {
                        const pageUrl = new URL(window.location.href);
                        const queryId = pageUrl.searchParams.get("v");
                        if (queryId) {
                            return queryId;
                        }
                        const pathMatch = pageUrl.pathname.match(
                            /\/(?:shorts|embed)\/([A-Za-z0-9_-]{11})/
                        );
                        return pathMatch ? pathMatch[1] : null;
                    } catch (_error) {
                        return null;
                    }
                };

                if (currentVideoId() !== expectedVideoId) {
                    return {
                        ok: false,
                        code: "VIDEO_CHANGED",
                        message: "The YouTube video changed before caption XML could be parsed."
                    };
                }

                const normalizedXml = String(raw || "")
                    .replace(/^\uFEFF/, "")
                    .trim();
                if (
                    !/^(?:<\?xml\b[\s\S]*?\?>\s*)?<(?:transcript|timedtext)(?:\s|>)/i.test(
                        normalizedXml
                    )
                ) {
                    return {
                        ok: false,
                        code: "CAPTION_RESPONSE_NOT_XML",
                        message: "The caption response did not contain a recognized timed-text XML document."
                    };
                }

                let documentNode;
                try {
                    documentNode = new DOMParser().parseFromString(
                        normalizedXml,
                        "application/xml"
                    );
                } catch (_error) {
                    return {
                        ok: false,
                        code: "CAPTION_XML_PARSE_FAILED",
                        message: "The timed-text XML could not be parsed in the extension isolated world."
                    };
                }

                if (documentNode.querySelector("parsererror")) {
                    return {
                        ok: false,
                        code: "CAPTION_XML_PARSE_FAILED",
                        message: "The timed-text endpoint returned malformed XML."
                    };
                }

                const root = documentNode.documentElement;
                const rootName = String(root?.localName || root?.nodeName || "")
                    .split(":")
                    .pop()
                    .toLowerCase();
                if (!root || !["transcript", "timedtext"].includes(rootName)) {
                    return {
                        ok: false,
                        code: "CAPTION_RESPONSE_NOT_XML",
                        message: "The XML root element was not a recognized YouTube timed-text document."
                    };
                }

                const textNodes = Array.from(root.getElementsByTagName("*"))
                    .filter((node) =>
                        String(node.localName || node.nodeName)
                            .split(":")
                            .pop()
                            .toLowerCase() === "text"
                    );
                const snippets = textNodes
                    .map((node) => ({
                        text: (node.textContent || "").replace(/\s+/g, " ").trim(),
                        start: Number(node.getAttribute("start")),
                        duration: Number(node.getAttribute("dur") || 0)
                    }))
                    .filter((item) =>
                        item.text &&
                        Number.isFinite(item.start) &&
                        item.start >= 0 &&
                        Number.isFinite(item.duration) &&
                        item.duration >= 0
                    );

                if (!snippets.length) {
                    return {
                        ok: false,
                        code: "CAPTION_XML_NO_SEGMENTS",
                        message: "The timed-text XML document contained no valid caption segments."
                    };
                }

                if (currentVideoId() !== expectedVideoId) {
                    return {
                        ok: false,
                        code: "VIDEO_CHANGED",
                        message: "The YouTube video changed while caption XML was being parsed."
                    };
                }

                return { ok: true, snippets };
            }
        });
    } catch (_error) {
        const error = new Error("The caption XML parser could not run in the extension isolated world.");
        error.errorCode = "CAPTION_XML_ISOLATED_PARSE_FAILED";
        throw error;
    }

    const frameResult = parseResults?.find((entry) => entry.frameId === 0) || parseResults?.[0];
    if (!frameResult) {
        const error = new Error("Chrome did not return a result from the isolated-world caption XML parser.");
        error.errorCode = "CAPTION_XML_ISOLATED_PARSE_FAILED";
        throw error;
    }
    if (frameResult.error) {
        const error = new Error("The isolated-world caption XML parser did not complete.");
        error.errorCode = "CAPTION_XML_ISOLATED_PARSE_FAILED";
        throw error;
    }

    const parsed = frameResult.result;
    if (!parsed || parsed.ok !== true || !Array.isArray(parsed.snippets)) {
        const error = new Error(
            parsed?.message || "The timed-text XML could not be parsed."
        );
        error.errorCode = parsed?.code || "CAPTION_XML_PARSE_FAILED";
        throw error;
    }

    return parsed.snippets;
}

function buildBrowserCaptureError(capture) {
    const suppliedCode = String(capture?.code || "");
    const errorCode = /^[A-Z][A-Z0-9_]{0,63}$/.test(suppliedCode)
        ? suppliedCode
        : "BROWSER_CAPTURE_FAILED";

    const publicMessages = {
        NO_CAPTION_TRACKS:
            "No usable YouTube caption track was exposed for this video. Choose a video with captions and retry.",
        REQUESTED_CAPTION_TRACK_NOT_FOUND:
            "This video does not expose the requested language and caption type. Choose a video with that exact caption track and retry.",
        TRANSCRIPT_PANEL_NOT_FOUND:
            "The YouTube transcript panel was unavailable. Retry once or use a video with an accessible caption track.",
        CAPTION_FETCH_FAILED:
            "YouTube did not return the selected caption track. Retry once or choose another video.",
        BROWSER_CAPTURE_TIMEOUT:
            "Caption capture took too long. Retry once; if the problem continues, choose another video.",
        BROWSER_TRANSCRIPT_UPLOAD_FAILED:
            "The local backend could not accept the browser transcript. Check backend availability and retry.",
        BROWSER_TRANSCRIPT_UPLOAD_TIMEOUT:
            "The browser transcript upload timed out while contacting the local backend. Check that FastAPI is running, then retry.",
        BROWSER_TRANSCRIPT_UPLOAD_RATE_LIMITED:
            "The local backend is temporarily rate-limiting transcript uploads. Wait briefly, then retry.",
        TRANSCRIPTS_DISABLED:
            "This video has captions disabled. Enable captions or choose another video with captions.",
        NO_SUPPORTED_TRANSCRIPT:
            "No supported caption track was available for this video. Choose a video with an accessible caption track.",
        VIDEO_UNAVAILABLE:
            "This YouTube video is unavailable. Check its visibility or choose another accessible video.",
        INVALID_VIDEO_ID:
            "The YouTube video link is invalid. Open a valid video and retry.",
        YOUTUBE_IP_BLOCKED:
            "YouTube blocked server-side transcript access. Keep the video open and retry browser caption capture.",
        INDEX_PREPARATION_FAILED:
            "Video indexing could not be completed. Retry once; if the problem continues, try another video.",
        INDEX_REQUEST_FAILED:
            "The local index service could not accept the request. Check that FastAPI is running and retry.",
        INDEX_REQUEST_TIMEOUT:
            "The local index service did not respond in time. Check that FastAPI is running, then retry.",
        INDEX_RATE_LIMITED:
            "The local index service is temporarily rate-limiting requests. Wait briefly, then retry.",
        INDEX_STATUS_FAILED:
            "The local index service could not report video readiness. Check that FastAPI is running and retry.",
        INDEX_STATUS_TIMEOUT:
            "Checking video readiness timed out. Check the local backend connection and retry.",
        VIDEO_CHANGED:
            "The YouTube video changed during caption capture. Return to the intended video and retry.",
        REQUESTED_CAPTION_TRACK_AMBIGUOUS:
            "The requested caption track could not be selected unambiguously. Choose a video with one matching track and retry.",
        TRANSCRIPT_PANEL_TRACK_MISMATCH:
            "The transcript panel could not be verified against the selected caption track. Retry or use another video.",
        TRANSCRIPT_PANEL_PARSE_FAILED:
            "The YouTube transcript panel could not be read completely. Retry or use another video.",
        TRANSCRIPT_PANEL_DURATION_UNKNOWN:
            "YouTube did not provide enough video-duration information to verify transcript coverage.",
        CAPTION_LIMIT_EXCEEDED:
            "This caption track exceeds the current indexing limit. Try a shorter video.",
        CAPTION_XML_NO_SEGMENTS:
            "The selected caption track did not contain usable timestamped captions.",
        CAPTION_RESPONSE_NOT_XML:
            "YouTube returned an unsupported caption response. Retry or use another video.",
        CAPTION_XML_PARSE_FAILED:
            "The selected caption track could not be parsed. Retry or use another video.",
        CAPTION_RESPONSE_TOO_LARGE:
            "The selected caption response exceeds the current safety limit. Try another video.",
        AUTOMATED_CAPTURE_PREFERENCES_INVALID:
            "The automatic caption request is invalid or conflicts with this page. Reload the intended YouTube video and retry.",
        REQUESTED_CAPTURE_METHOD_INVALID:
            "The requested caption acquisition method is unsupported. Reload the YouTube page and retry.",
        REQUESTED_CAPTURE_METHOD_UNAVAILABLE:
            "The requested caption acquisition route is unavailable for this video. The extension will not silently switch routes; choose another available caption route or video.",
        TRANSCRIPT_PANEL_INCOMPLETE:
            "YouTube's transcript panel did not expose a complete transcript. Retry once or choose another video.",
        TRANSCRIPT_PANEL_INCONSISTENT:
            "YouTube's transcript panel returned inconsistent timestamps. Retry or choose another video.",
        TRANSCRIPT_PANEL_NOT_OPENED:
            "YouTube did not open the transcript panel. Confirm captions are available and retry.",
        NO_TRANSCRIPT_CONTROL:
            "YouTube did not expose a transcript control or open transcript panel. Try another video with accessible captions.",
        CAPTION_XML_ISOLATED_PARSE_FAILED:
            "The extension could not safely parse the selected caption response. Reload the YouTube page and retry.",
        BROWSER_SCRIPT_EXECUTION_FAILED:
            "The extension could not run its caption-capture script. Reload the YouTube page and retry.",
        BROWSER_SCRIPT_NOT_EXECUTED:
            "The extension did not return a caption-capture result. Reload the YouTube page and retry.",
        BROWSER_VIDEO_ID_MISMATCH:
            "The returned captions did not match the requested video. Reload the intended video and retry.",
    };

    const error = new Error(
        publicMessages[errorCode] ||
        "The requested browser caption track could not be captured. Confirm that captions are available and retry."
    );
    error.errorCode = errorCode;
    // Keep structured capture evidence separate from the public error string.
    // The content script displays only the stable code and safe message.
    error.browserDiagnostic = (
        capture?.browser_diagnostic &&
        typeof capture.browser_diagnostic === "object"
    )
        ? capture.browser_diagnostic
        : null;
    return error;
}


async function fetchBrowserTranscriptFromTab(tabId, videoId, capturePreferences = {}) {
    if (typeof tabId !== "number" || !chrome.scripting?.executeScript) {
        throw new Error("Browser caption capture is unavailable in this extension context.");
    }

    let iosClientVersion = "";
    let iosClientVersionLookupError = "";
    // The route can be unpinned after its per-language quotas are met.
    // Exact-language captures still need the IOS client context when the
    // selected exp=xpe timed-text response is empty or unusable.
    if (capturePreferences?.language) {
        try {
            iosClientVersion = await resolveCurrentIOSClientVersion();
        } catch (error) {
            iosClientVersionLookupError =
                String(error?.message || error).replace(/\s+/g, " ").slice(0, 180);
        }
    }

    const results = await chrome.scripting.executeScript({
        target: { tabId },
        world: "MAIN",
        args: [
            videoId,
            capturePreferences,
            TIMEDTEXT_INTERCEPTOR_BUILD_ID,
            iosClientVersion,
            iosClientVersionLookupError
        ],
        func: async (
            expectedVideoId,
            requestedCapturePreferences = {},
            expectedInterceptorBuildId = "",
            expectedIOSClientVersion = "",
            iosClientVersionLookupError = ""
        ) => {
            const currentVideoId = () => {
                try {
                    const pageUrl = new URL(window.location.href);
                    const queryId = pageUrl.searchParams.get("v");
                    if (queryId) {
                        return queryId;
                    }
                    const pathMatch = pageUrl.pathname.match(/\/(?:shorts|embed)\/([A-Za-z0-9_-]{11})/);
                    return pathMatch ? pathMatch[1] : null;
                } catch (_error) {
                    return null;
                }
            };

            const MAX_XML_RESPONSE_CHARS = 8000000;

            if (currentVideoId() !== expectedVideoId) {
                return {
                    ok: false,
                    code: "VIDEO_CHANGED",
                    message: "The YouTube video changed before captions could be read."
                };
            }

            const parsePlayerResponse = (candidate) => {
                if (!candidate) {
                    return null;
                }
                if (typeof candidate === "string") {
                    try {
                        candidate = JSON.parse(candidate);
                    } catch (_error) {
                        return null;
                    }
                }
                if (typeof candidate !== "object") {
                    return null;
                }
                const playerVideoId = candidate.videoDetails?.videoId;
                if (playerVideoId && playerVideoId !== expectedVideoId) {
                    return null;
                }
                return candidate;
            };

            const readPlayerResponse = () => {
                const candidates = [];
                try {
                    const player = document.getElementById("movie_player");
                    if (player && typeof player.getPlayerResponse === "function") {
                        candidates.push(player.getPlayerResponse());
                    }
                } catch (_error) {
                    // Use the global player response fallback.
                }
                candidates.push(window.ytInitialPlayerResponse);
                try {
                    if (window.ytcfg && typeof window.ytcfg.get === "function") {
                        candidates.push(window.ytcfg.get("PLAYER_RESPONSE"));
                    }
                } catch (_error) {
                    // Some YouTube builds do not expose PLAYER_RESPONSE through ytcfg.
                }
                candidates.push(window.ytcfg?.data_?.PLAYER_RESPONSE);
                candidates.push(window.ytplayer?.config?.args?.player_response);

                for (const candidate of candidates) {
                    const parsed = parsePlayerResponse(candidate);
                    if (parsed) {
                        return parsed;
                    }
                }
                return null;
            };

            let playerResponse = null;
            let captionTracks = [];
            for (let attempt = 0; attempt < 12; attempt += 1) {
                playerResponse = readPlayerResponse();
                const playabilityStatus = String(
                    playerResponse?.playabilityStatus?.status || ""
                ).trim().toUpperCase();
                if (playabilityStatus && playabilityStatus !== "OK") {
                    return {
                        ok: false,
                        code: "VIDEO_UNAVAILABLE",
                        message: "YouTube reported that this video cannot currently be played."
                    };
                }
                const captionTracklistRenderer = playerResponse?.captions
                    ?.playerCaptionsTracklistRenderer;
                if (captionTracklistRenderer?.captionsDisabled === true) {
                    return {
                        ok: false,
                        code: "TRANSCRIPTS_DISABLED",
                        message: "YouTube explicitly reports that captions are disabled for this video."
                    };
                }
                captionTracks = captionTracklistRenderer?.captionTracks || [];
                if (captionTracks.length > 0) {
                    break;
                }
                await new Promise((resolve) => setTimeout(resolve, 400));
            }

            if (currentVideoId() !== expectedVideoId) {
                return {
                    ok: false,
                    code: "VIDEO_CHANGED",
                    message: "The YouTube video changed while captions were loading."
                };
            }

            const languagePriority = ["en", "hi", "ur", "ar"];
            const languageBase = (track) =>
                String(track.languageCode || "").toLowerCase().split("-")[0];
            // YouTube marks generated tracks with kind:'asr'; publisher-uploaded
            // tracks have an absent/empty kind. Unknown non-empty kinds are not
            // silently classified as publisher-uploaded captions.
            const trackMatchesVariant = (track, generated) => {
                const kind = track?.kind;
                if (generated) return typeof kind === "string" && kind.trim().toLowerCase() === "asr";
                return kind === undefined || kind === "";
            };
            const trackHasExactIdentity = (track) => (
                typeof track?.vssId === "string" && Boolean(track.vssId.trim())
            );
            const trackHasTimedTextUrl = (track) => (
                typeof track?.baseUrl === "string" && Boolean(track.baseUrl.trim())
            );
            const requestedLanguage = String(
                requestedCapturePreferences.language || ""
            ).trim().toLowerCase().split("-", 1)[0];
            const requestedGenerated = typeof requestedCapturePreferences.generated === "boolean"
                ? requestedCapturePreferences.generated
                : null;
            const requestedAcquisitionMethod = String(
                requestedCapturePreferences.acquisition_method || ""
            ).trim();
            const allowedAcquisitionMethods = new Set([
                "youtube_player_timedtext",
                "youtube_transcript_panel"
            ]);
            if (
                requestedAcquisitionMethod &&
                !allowedAcquisitionMethods.has(requestedAcquisitionMethod)
            ) {
                return {
                    ok: false,
                    code: "REQUESTED_CAPTURE_METHOD_INVALID",
                    message: "The requested browser caption acquisition method is unsupported."
                };
            }
            const eligibleTracks = captionTracks.filter((track) => {
                const languageMatches = !requestedLanguage ||
                    languageBase(track) === requestedLanguage;
                const generatedMatches = requestedGenerated === null ||
                    trackMatchesVariant(track, requestedGenerated);
                const exactIdentityMatches = !requestedLanguage ||
                    trackHasExactIdentity(track);
                const routeUsabilityMatches = requestedAcquisitionMethod !== "youtube_player_timedtext" ||
                    trackHasTimedTextUrl(track);
                return languageMatches && generatedMatches && exactIdentityMatches && routeUsabilityMatches;
            });
            const exactLanguageTracks = requestedLanguage
                ? eligibleTracks.filter((track) =>
                    String(track.languageCode || "").trim().toLowerCase() === requestedLanguage
                )
                : [];
            const preferredEligibleTracks = exactLanguageTracks.length
                ? exactLanguageTracks
                : eligibleTracks;
            if (requestedLanguage && preferredEligibleTracks.length === 0) {
                return {
                    ok: false,
                    code: "REQUESTED_CAPTION_TRACK_NOT_FOUND",
                    message: "The player does not expose a usable " + requestedLanguage +
                        " caption track and variant with an exact VSS ID."
                };
            }
            if (requestedLanguage && preferredEligibleTracks.length > 1) {
                return {
                    ok: false,
                    code: "REQUESTED_CAPTION_TRACK_AMBIGUOUS",
                    message: "The player exposes multiple tracks for the requested language and variant; refusing to choose one arbitrarily.",
                    browser_diagnostic: {
                        requested_language: requestedLanguage,
                        requested_generated: requestedGenerated,
                        exact_language_match_count: exactLanguageTracks.length,
                        preferred_candidate_count: preferredEligibleTracks.length,
                        candidates: preferredEligibleTracks.slice(0, 12).map((track) => ({
                            language_code: track.languageCode || null,
                            kind: track.kind || null,
                            vss_id: track.vssId || null
                        }))
                    }
                };
            }
            const tracksForCapture = requestedLanguage
                ? preferredEligibleTracks
                : captionTracks;
            const orderedTracks = [...tracksForCapture].sort((first, second) => {
                const firstLanguage = languagePriority.indexOf(languageBase(first));
                const secondLanguage = languagePriority.indexOf(languageBase(second));
                const firstRank = firstLanguage < 0 ? languagePriority.length : firstLanguage;
                const secondRank = secondLanguage < 0 ? languagePriority.length : secondLanguage;
                if (firstRank !== secondRank) {
                    return firstRank - secondRank;
                }
                const firstGenerated = first.kind === "asr" ? 1 : 0;
                const secondGenerated = second.kind === "asr" ? 1 : 0;
                return firstGenerated - secondGenerated;
            });

            const captionText = (track) => {
                const name = track.name;
                if (typeof name === "string") {
                    return name;
                }
                if (name?.simpleText) {
                    return name.simpleText;
                }
                if (Array.isArray(name?.runs)) {
                    return name.runs.map((run) => run.text || "").join("");
                }
                return track.languageCode || "Unknown";
            };

            const readMetadataText = (value) => {
                if (typeof value === "string") {
                    return value.trim();
                }
                if (value?.simpleText) {
                    return String(value.simpleText).trim();
                }
                if (Array.isArray(value?.runs)) {
                    return value.runs.map((run) => run?.text || "").join("").trim();
                }
                return "";
            };

            const extractVideoMetadata = () => {
                const details = playerResponse?.videoDetails || {};
                const title = String(
                    details.title ||
                    document.querySelector("h1.ytd-watch-metadata")?.textContent ||
                    document.querySelector("h1")?.textContent ||
                    ""
                ).replace(/\s+/g, " ").trim().slice(0, 1000);
                const description = String(
                    details.shortDescription ||
                    document.querySelector("#description-inline-expander")?.textContent ||
                    ""
                ).trim().slice(0, 50000);
                const chaptersByStart = new Map();

                const addChapter = (chapterTitle, startSeconds, source) => {
                    const cleanedTitle = String(chapterTitle || "")
                        .replace(/\s+/g, " ")
                        .trim()
                        .slice(0, 500);
                    if (
                        !cleanedTitle ||
                        !Number.isFinite(startSeconds) ||
                        startSeconds < 0 ||
                        startSeconds > 86400
                    ) {
                        return;
                    }
                    const key = String(Math.round(startSeconds * 1000));
                    const existing = chaptersByStart.get(key);
                    if (!existing || source === "player_chapters") {
                        chaptersByStart.set(key, {
                            title: cleanedTitle,
                            start_seconds: startSeconds,
                            source
                        });
                    }
                };

                const visited = new WeakSet();
                let visitedCount = 0;
                const visitChapterData = (value, depth = 0) => {
                    if (
                        !value ||
                        typeof value !== "object" ||
                        depth > 24 ||
                        visited.has(value) ||
                        visitedCount >= 30000
                    ) {
                        return;
                    }
                    visited.add(value);
                    visitedCount += 1;
                    if (Array.isArray(value)) {
                        for (const child of value) {
                            visitChapterData(child, depth + 1);
                        }
                        return;
                    }

                    const chapterTitle = readMetadataText(value.title);
                    const startValue = value.timeRangeStartMillis ??
                        value.startMillis ??
                        value.startTimeMillis;
                    const startSeconds = Number.isFinite(Number(startValue))
                        ? Number(startValue) / 1000
                        : null;
                    if (
                        chapterTitle &&
                        startSeconds !== null &&
                        (value.chapterRenderer || value.timeRangeStartMillis !== undefined)
                    ) {
                        addChapter(chapterTitle, startSeconds, "player_chapters");
                    }
                    for (const child of Object.values(value)) {
                        visitChapterData(child, depth + 1);
                    }
                };

                visitChapterData(playerResponse?.playerOverlays);

                const timestampPattern =
                    /^\s*((?:\d{1,2}:)?\d{1,2}:\d{2})\s+(.+?)\s*$/;
                const parseDescriptionTime = (value) => {
                    const parts = value.split(":").map(Number);
                    if (parts.length === 2) {
                        return parts[0] * 60 + parts[1];
                    }
                    if (parts.length === 3) {
                        return parts[0] * 3600 + parts[1] * 60 + parts[2];
                    }
                    return null;
                };
                for (const line of description.split(/\r?\n/)) {
                    const match = line.match(timestampPattern);
                    if (!match) {
                        continue;
                    }
                    const seconds = parseDescriptionTime(match[1]);
                    if (seconds !== null) {
                        addChapter(match[2], seconds, "description_timestamps");
                    }
                }

                const chapters = Array.from(chaptersByStart.values())
                    .sort((first, second) => first.start_seconds - second.start_seconds)
                    .slice(0, 500);
                const metadata = {};
                if (title) {
                    metadata.title = title;
                }
                if (description) {
                    metadata.description = description;
                }
                if (chapters.length) {
                    metadata.chapters = chapters;
                }
                return Object.keys(metadata).length ? metadata : null;
            };

            const parseJson3 = (payload) => {
                if (!Array.isArray(payload?.events)) {
                    return [];
                }
                const snippets = [];
                for (const event of payload.events) {
                    if (!Array.isArray(event.segs)) {
                        continue;
                    }
                    const text = event.segs
                        .map((segment) => segment?.utf8 || "")
                        .join("")
                        .replace(/\s+/g, " ")
                        .trim();
                    const startMs = Number(event.tStartMs);
                    const durationMs = Number(event.dDurationMs || 0);
                    if (!text || !Number.isFinite(startMs) || startMs < 0) {
                        continue;
                    }
                    snippets.push({
                        text,
                        start: startMs / 1000,
                        duration: Number.isFinite(durationMs) && durationMs > 0
                            ? durationMs / 1000
                            : 0
                    });
                }
                return snippets;
            };

            // YouTube may not deliver a usable exp=xpe response to the browser
            // interceptor, including when no token-bearing request is observed. Ask
            // the page's own InnerTube endpoint for the same player track using its
            // current IOS client context, then fetch the matching clean timed-text URL.
            const fetchInnertubeTimedTextFallback = async (track) => {
                const readConfig = (key) => {
                    try {
                        const configured = window.ytcfg?.get?.(key);
                        if (configured !== undefined && configured !== null) {
                            return configured;
                        }
                    } catch (_error) {
                        // Older YouTube builds may expose only ytcfg.data_.
                    }
                    return window.ytcfg?.data_?.[key] ?? "";
                };

                const clientVersion = String(expectedIOSClientVersion || "").trim();
                if (!clientVersion) {
                    return {
                        response: null,
                        diagnostic: iosClientVersionLookupError ||
                            "The current YouTube iOS client version could not be resolved."
                    };
                }

                const targetLanguage = languageBase(track);
                const targetGenerated = track?.kind === "asr";
                let targetTranslatedLanguage = "";
                try {
                    targetTranslatedLanguage = new URL(
                        track.baseUrl,
                        window.location.origin
                    ).searchParams.get("tlang") || "";
                } catch (_error) {
                    return {
                        response: null,
                        diagnostic: "The selected WEB caption track URL could not be parsed."
                    };
                }

                const playerApiUrl = new URL(
                    "/youtubei/v1/player",
                    window.location.origin
                );
                playerApiUrl.searchParams.set("prettyPrint", "false");

                const playerController = new AbortController();
                const playerTimeout = setTimeout(
                    () => playerController.abort(),
                    5000
                );
                let alternatePlayerResponse;
                try {
                    const response = await fetch(playerApiUrl.toString(), {
                        method: "POST",
                        credentials: "omit",
                        cache: "no-store",
                        headers: {
                            "Content-Type": "application/json",
                            "Accept": "application/json",
                            "X-YouTube-Client-Name": "5",
                            "X-YouTube-Client-Version": clientVersion
                        },
                        body: JSON.stringify({
                            videoId: expectedVideoId,
                            context: {
                                client: {
                                    clientName: "IOS",
                                    clientVersion,
                                    hl: String(readConfig("HL") || "en"),
                                    gl: String(readConfig("GL") || "US")
                                }
                            },
                            contentCheckOk: true,
                            racyCheckOk: true
                        }),
                        signal: playerController.signal
                    });
                    if (!response.ok) {
                        let apiError = "";
                        try {
                            const errorPayload = await response.json();
                            const status = String(errorPayload?.error?.status || "").trim();
                            const message = String(errorPayload?.error?.message || "")
                                .replace(/\s+/g, " ")
                                .slice(0, 120);
                            apiError = [status, message].filter(Boolean).join(": ");
                        } catch (_error) {
                            // Some edge responses are not JSON; never log full response bodies.
                        }
                        return {
                            response: null,
                            diagnostic: "IOS InnerTube player request returned HTTP " +
                                response.status + (apiError ? " (" + apiError + ")" : "") + "."
                        };
                    }
                    alternatePlayerResponse = await response.json();
                } catch (error) {
                    return {
                        response: null,
                        diagnostic: "IOS InnerTube player request failed: " +
                            (error?.name === "AbortError"
                                ? "timed out"
                                : String(error?.message || error))
                    };
                } finally {
                    clearTimeout(playerTimeout);
                }

                const returnedVideoId =
                    alternatePlayerResponse?.videoDetails?.videoId ||
                    alternatePlayerResponse?.videoId ||
                    "";
                if (returnedVideoId && returnedVideoId !== expectedVideoId) {
                    return {
                        response: null,
                        diagnostic: "IOS InnerTube returned player metadata for a different video."
                    };
                }

                const playability = String(
                    alternatePlayerResponse?.playabilityStatus?.status || ""
                );
                if (playability && playability !== "OK") {
                    const reason = String(
                        alternatePlayerResponse?.playabilityStatus?.reason || playability
                    ).replace(/\s+/g, " ").slice(0, 120);
                    return {
                        response: null,
                        diagnostic: "IOS InnerTube player status was " +
                            playability + (reason ? " (" + reason + ")" : "") + "."
                    };
                }

                const alternateTracks = alternatePlayerResponse?.captions
                    ?.playerCaptionsTracklistRenderer?.captionTracks || [];
                const matchingTrackCandidates = alternateTracks.filter((candidate) => {
                    if (
                        languageBase(candidate) !== targetLanguage ||
                        (candidate?.kind === "asr") !== targetGenerated ||
                        !candidate?.baseUrl
                    ) {
                        return false;
                    }
                    try {
                        const candidateUrl = new URL(
                            candidate.baseUrl,
                            window.location.origin
                        );
                        return (
                            (candidateUrl.searchParams.get("tlang") || "") ===
                            targetTranslatedLanguage
                        );
                    } catch (_error) {
                        return false;
                    }
                });
                const exactVssCandidates = matchingTrackCandidates.filter(
                    (candidate) => candidate.vssId === track.vssId
                );
                const matchingTrack = exactVssCandidates.length === 1
                    ? exactVssCandidates[0]
                    : (
                        exactVssCandidates.length === 0 &&
                        matchingTrackCandidates.length === 1 &&
                        !matchingTrackCandidates[0]?.vssId
                    )
                        ? matchingTrackCandidates[0]
                        : null;
                if (!matchingTrack) {
                    return {
                        response: null,
                        diagnostic: "IOS InnerTube returned " + alternateTracks.length +
                            " caption tracks but no unique exact-track match was available for the requested language, vssId and generated/manual variant."
                    };
                }

                let timedTextUrl;
                try {
                    timedTextUrl = new URL(
                        matchingTrack.baseUrl,
                        window.location.origin
                    );
                } catch (_error) {
                    return {
                        response: null,
                        diagnostic: "The IOS caption timed-text URL could not be parsed."
                    };
                }
                if (
                    timedTextUrl.origin !== window.location.origin ||
                    !timedTextUrl.pathname.endsWith("/api/timedtext") ||
                    timedTextUrl.searchParams.get("v") !== expectedVideoId
                ) {
                    return {
                        response: null,
                        diagnostic: "The IOS caption track did not provide a same-origin timed-text URL for the requested video."
                    };
                }
                timedTextUrl.searchParams.set("fmt", "json3");

                const captionController = new AbortController();
                const captionTimeout = setTimeout(
                    () => captionController.abort(),
                    7000
                );
                try {
                    const response = await fetch(timedTextUrl.toString(), {
                        method: "GET",
                        credentials: "same-origin",
                        cache: "no-store",
                        signal: captionController.signal
                    });
                    const contentType = String(
                        response.headers.get("content-type") || ""
                    ).split(";", 1)[0].trim().toLowerCase().slice(0, 80);
                    if (!response.ok) {
                        return {
                            response: null,
                            diagnostic: "IOS timed-text request returned HTTP " +
                                response.status + " (" + (contentType || "unknown content type") + ")."
                        };
                    }
                    const body = await response.text();
                    if (!body) {
                        return {
                            response: null,
                            diagnostic: "IOS timed-text request returned an empty HTTP " +
                                response.status + " response (" +
                                (contentType || "unknown content type") + ")."
                        };
                    }
                    if (body.length > MAX_XML_RESPONSE_CHARS) {
                        return {
                            response: null,
                            error: {
                                code: "CAPTION_RESPONSE_TOO_LARGE",
                                message: "The IOS timed-text response exceeded the browser parsing safety limit."
                            }
                        };
                    }
                    return {
                        response: {
                            body,
                            contentType,
                            status: response.status,
                            transport: "innertube_ios_timedtext",
                            hasPoToken: false,
                            format: "json3"
                        },
                        diagnostic: "IOS InnerTube timed-text fallback succeeded."
                    };
                } catch (error) {
                    return {
                        response: null,
                        diagnostic: "IOS timed-text request failed: " +
                            (error?.name === "AbortError"
                                ? "timed out"
                                : String(error?.message || error))
                    };
                } finally {
                    clearTimeout(captionTimeout);
                }
            };

            // Capture the response to the player's own timed-text request. If
            // the WEB client remains gated, use the clean same-track IOS InnerTube URL.
            const getPlayerTimedTextResponse = async (track) => {
                if (!track?.baseUrl) {
                    return {
                        response: null,
                        matchedResponses: 0,
                        emptyResponses: 0,
                        lastStatus: 0,
                        lastContentType: ""
                    };
                }

                let baseUrl;
                try {
                    baseUrl = new URL(track.baseUrl, window.location.origin);
                } catch (_error) {
                    return {
                        response: null,
                        matchedResponses: 0,
                        emptyResponses: 0,
                        lastStatus: 0,
                        lastContentType: ""
                    };
                }

                const requirePoToken = baseUrl.searchParams.get("exp") === "xpe";
                const expectedTrack = {
                    video_id: expectedVideoId,
                    language: baseUrl.searchParams.get("lang") || track.languageCode || "",
                    caps: baseUrl.searchParams.get("caps") || "",
                    translated_language: baseUrl.searchParams.get("tlang") || "",
                    require_po_token: requirePoToken
                };
                const interceptor = window.__YTAI_TIMEDTEXT_CAPTURE_V1__;
                const withIOSFallback = async (result) => {
                    if (
                        !requirePoToken ||
                        result.response ||
                        result.error ||
                        result.videoChanged
                    ) {
                        return result;
                    }

                    // The interceptor intentionally ignores token-less xpe requests.
                    // Therefore, no matching response can arrive without an empty
                    // response being recorded. A gated track still gets the exact-track
                    // IOS fallback after its bounded player-capture attempt.
                    const fallback = await fetchInnertubeTimedTextFallback(track);
                    const enriched = {
                        ...result,
                        fallbackDiagnostic: fallback.diagnostic
                    };
                    if (fallback.response) enriched.response = fallback.response;
                    if (fallback.error) enriched.error = fallback.error;
                    return enriched;
                };
                if (
                    !interceptor ||
                    interceptor.version !== 1 ||
                    interceptor.build_id !== expectedInterceptorBuildId ||
                    typeof interceptor.takeLatest !== "function"
                ) {
                    const unavailable = {
                        response: null,
                        matchedResponses: 0,
                        emptyResponses: 0,
                        lastStatus: 0,
                        lastContentType: "",
                        interceptorAvailable: false
                    };
                    return await withIOSFallback(unavailable);
                }

                let matchedResponses = 0;
                let emptyResponses = 0;
                let lastStatus = 0;
                let lastContentType = "";

                const takeResponse = () => {
                    const result = interceptor.takeLatest(expectedTrack);
                    if (!result) {
                        return null;
                    }
                    matchedResponses += 1;
                    lastStatus = Number(result.status) || 0;
                    lastContentType = String(result.content_type || "").slice(0, 80);
                    if (result.too_large) {
                        return {
                            error: {
                                code: "CAPTION_RESPONSE_TOO_LARGE",
                                message: "The YouTube player caption response exceeded the browser parsing safety limit."
                            }
                        };
                    }
                    if (result.body_read_failed) {
                        emptyResponses += 1;
                        return null;
                    }
                    if (typeof result.body !== "string" || result.body.length === 0) {
                        emptyResponses += 1;
                        return null;
                    }
                    if (lastStatus < 200 || lastStatus >= 300) {
                        emptyResponses += 1;
                        return null;
                    }
                    return {
                        body: result.body,
                        contentType: lastContentType,
                        status: lastStatus,
                        transport: result.transport || "unknown",
                        hasPoToken: result.has_po_token === true,
                        format: result.format || ""
                    };
                };

                const alreadyCaptured = takeResponse();
                if (alreadyCaptured?.error) {
                    return {
                        response: null,
                        matchedResponses,
                        emptyResponses,
                        lastStatus,
                        lastContentType,
                        error: alreadyCaptured.error,
                        interceptorAvailable: true
                    };
                }
                if (alreadyCaptured) {
                    return {
                        response: alreadyCaptured,
                        matchedResponses,
                        emptyResponses,
                        lastStatus,
                        lastContentType,
                        interceptorAvailable: true
                    };
                }

                try {
                    const player = document.getElementById("movie_player");
                    if (player && typeof player.setOption === "function") {
                        player.setOption("captions", "track", {
                            languageCode: track.languageCode,
                            kind: track.kind,
                            vssId: track.vssId
                        });
                    }
                } catch (_error) {
                    // The captions button below may still trigger the selected track.
                }

                const deadline = Date.now() + (requirePoToken ? 9500 : 4000);
                let lastToggleAt = 0;
                while (Date.now() < deadline) {
                    if (currentVideoId() !== expectedVideoId) {
                        return {
                            response: null,
                            matchedResponses,
                            emptyResponses,
                            lastStatus,
                            lastContentType,
                            videoChanged: true,
                            interceptorAvailable: true
                        };
                    }

                    const captured = takeResponse();
                    if (captured?.error) {
                        return {
                            response: null,
                            matchedResponses,
                            emptyResponses,
                            lastStatus,
                            lastContentType,
                            error: captured.error,
                            interceptorAvailable: true
                        };
                    }
                    if (captured) {
                        return {
                            response: captured,
                            matchedResponses,
                            emptyResponses,
                            lastStatus,
                            lastContentType,
                            interceptorAvailable: true
                        };
                    }
                    if (requirePoToken && emptyResponses > 0) {
                        break;
                    }

                    // The first caption request may precede BotGuard's PO-token
                    // issuance. Re-toggle captions so the player emits a fresh
                    // request; the interceptor ignores token-less xpe requests.
                    if (Date.now() - lastToggleAt >= 1300) {
                        const captionsButton = document.querySelector(".ytp-subtitles-button");
                        if (captionsButton) {
                            if (captionsButton.getAttribute("aria-pressed") === "true") {
                                captionsButton.click();
                                await new Promise((resolve) => setTimeout(resolve, 160));
                            }
                            captionsButton.click();
                            lastToggleAt = Date.now();
                        }
                    }

                    await new Promise((resolve) => setTimeout(resolve, 180));
                }

                if (requirePoToken) {
                    // Try the alternate exact-track client after any unsuccessful
                    // gated capture, including zero matching tokenized responses.
                    return await withIOSFallback({
                        response: null,
                        matchedResponses,
                        emptyResponses,
                        lastStatus,
                        lastContentType,
                        interceptorAvailable: true
                    });
                }

                return {
                    response: null,
                    matchedResponses,
                    emptyResponses,
                    lastStatus,
                    lastContentType,
                    interceptorAvailable: true
                };
            };

            // When get_panel omits its selected-track echo, the panel transcript
            // must be cross-checked against the exact player timed-text track. This
            // witness is transient and is never staged or logged.
            let panelTrackWitness = null;
            let panelWitnessEligible = false;
            const captureTranscriptFromPanel = async () => {
                const segmentSelector =
                    "transcript-segment-view-model, ytd-transcript-segment-renderer";
                // YouTube changed its transcript engagement-panel target during
                // 2026. Activate only these known transcript targets; never infer
                // transcript identity from an arbitrary hidden/expanded panel.
                const knownTranscriptPanelTargetIds = new Set([
                    "engagement-panel-searchable-transcript",
                    "PAmodern_transcript_view"
                ]);
                const transcriptSectionSelector = [
                    "ytd-video-description-transcript-section-renderer",
                    "yt-video-description-transcript-section-view-model"
                ].join(", ");
                const isShowTranscriptLabel = (label) =>
                    /(?:show|view|open)\s+(?:the\s+)?transcript|(?:show|view|open)\s+(?:the\s+)?transcription|(?:عرض|إظهار)\s+النص|字幕を表示|文字起こしを表示|자막\s*(?:보기|표시)|प्रतिलेख\s*(?:देखें|दिखाएं)/i.test(
                        String(label || "").replace(/\s+/g, " ").trim()
                    );
                const elementIsVisible = (element) => {
                    if (!element || typeof element.getBoundingClientRect !== "function") {
                        return false;
                    }
                    for (let ancestor = element; ancestor && ancestor.nodeType === 1;
                        ancestor = ancestor.parentElement) {
                        if (
                            ancestor.hasAttribute("hidden") ||
                            ancestor.getAttribute("aria-hidden") === "true"
                        ) {
                            return false;
                        }
                        const style = getComputedStyle(ancestor);
                        if (style.display === "none" || style.visibility === "hidden") {
                            return false;
                        }
                        if (
                            ancestor.matches("ytd-engagement-panel-section-list-renderer") &&
                            ancestor.getAttribute("visibility") ===
                                "ENGAGEMENT_PANEL_VISIBILITY_HIDDEN"
                        ) {
                            return false;
                        }
                    }
                    const rect = element.getBoundingClientRect();
                    return rect.width > 0 && rect.height > 0 &&
                        element.getClientRects().length > 0;
                };
                const transcriptControlElements = (section) =>
                    Array.from(section.querySelectorAll(
                        "button, [role='button'], tp-yt-paper-button, " +
                        "yt-button-shape, ytd-button-renderer, a"
                    ));
                const nativeTranscriptClickTargetSelector =
                    "button, [role='button'], tp-yt-paper-button, a";
                const isNativeTranscriptClickTarget = (element) =>
                    element.matches(nativeTranscriptClickTargetSelector);
                // The Show transcript section is often rendered inside
                // #structured-description, which YouTube keeps hidden until the
                // primary watch-metadata description's own "more" control is used.
                // Scope this lookup to that primary description; a broad #expand
                // query can select a hidden duplicate in a structured-description
                // or engagement-panel subtree.
                const descriptionExpandSelector = [
                    "ytd-watch-metadata ytd-text-inline-expander#description-inline-expander #expand",
                    "ytd-watch-metadata ytd-text-inline-expander#description-inline-expander [id='expand']",
                    "ytd-watch-metadata #description #expand"
                ].join(", ");
                const visibleDescriptionExpandButtons = () =>
                    Array.from(document.querySelectorAll(descriptionExpandSelector))
                        .filter(elementIsVisible)
                        .filter((element) =>
                            !element.closest("ytd-engagement-panel-section-list-renderer")
                        );
                const visibleTranscriptSections = () =>
                    Array.from(document.querySelectorAll(transcriptSectionSelector))
                        .filter(elementIsVisible);
                const visibleShowTranscriptButtons = () => {
                    const candidates = Array.from(
                        document.querySelectorAll(transcriptSectionSelector)
                    )
                        .filter(elementIsVisible)
                        .flatMap((section) => transcriptControlElements(section))
                        .filter((element) =>
                            isShowTranscriptLabel(
                                (element.getAttribute("aria-label") || "") + " " +
                                (element.getAttribute("title") || "") + " " +
                                (element.textContent || "")
                            ) && elementIsVisible(element)
                        );

                    // YouTube nests the actionable <button> inside yt-button-shape
                    // and ytd-button-renderer wrappers. Calling click() on the outer
                    // custom-element wrapper dispatches at the wrong node, so prefer
                    // actual native/role-based controls when they are available.
                    const nativeTargets = candidates.filter(isNativeTranscriptClickTarget);
                    return nativeTargets.length ? nativeTargets : candidates;
                };
                const findKnownTranscriptPanel = () =>
                    Array.from(document.querySelectorAll(
                        "ytd-engagement-panel-section-list-renderer"
                    )).find((candidate) => knownTranscriptPanelTargetIds.has(
                        candidate.getAttribute("target-id") ||
                        candidate.getAttribute("data-target-id")
                    )) || null;
                const expandedPanel = () => {
                    const expandedPanels = Array.from(
                        document.querySelectorAll("ytd-engagement-panel-section-list-renderer")
                    ).filter((candidate) =>
                        candidate.getAttribute("visibility") === "ENGAGEMENT_PANEL_VISIBILITY_EXPANDED" &&
                        elementIsVisible(candidate)
                    );
                    const hasTranscriptSegments = (candidate) =>
                        Boolean(candidate.querySelector(segmentSelector));
                    const isKnownNonTranscriptPanel = (candidate) => {
                        const panelIds = [
                            candidate.getAttribute("target-id"),
                            candidate.getAttribute("data-target-id")
                        ].filter(Boolean).join(" ");
                        return /(?:^|[\s_-])(?:ads?|comments?|structured-description|macro-markers?|auto-chapters?)(?:$|[\s_-])|search[_-]preview/i.test(
                            panelIds
                        );
                    };
                    const hasTranscriptIdentity = (candidate) => {
                        if (isKnownNonTranscriptPanel(candidate)) return false;
                        const nestedTargets = Array.from(candidate.querySelectorAll(
                            "[data-target-id], yt-section-list-renderer[target-id]"
                        )).slice(0, 8);
                        const header = candidate.querySelector(
                            "ytd-engagement-panel-title-header-renderer"
                        );
                        const identity = [
                            candidate.getAttribute("target-id"),
                            candidate.getAttribute("data-target-id"),
                            candidate.getAttribute("aria-label"),
                            ...nestedTargets.flatMap((element) => [
                                element.getAttribute("data-target-id"),
                                element.getAttribute("target-id")
                            ]),
                            header?.textContent || ""
                        ].filter(Boolean).join(" ");
                        return /transcript|transcription|PAmodern_transcript_view/i.test(identity);
                    };
                    // Never infer transcript identity from "the only expanded panel".
                    // Description, ads, comments and chapters can be expanded independently.
                    return expandedPanels.find(hasTranscriptSegments) ||
                        expandedPanels.find(hasTranscriptIdentity) || null;
                };
                let descriptionExpandClickAttempted = false;
                let descriptionExpandPollCount = 0;
                let descriptionExpandClickTargetTag = null;
                let descriptionExpandClickError = null;
                let showTranscriptClickAttempted = false;
                let showTranscriptClickError = null;
                let clickedShowTranscriptButtonTag = null;
                const panelDiscoveryDiagnostic = () => {
                    const allPanels = Array.from(document.querySelectorAll(
                        "ytd-engagement-panel-section-list-renderer"
                    ));
                    const expandedPanels = allPanels.filter((candidate) =>
                        candidate.getAttribute("visibility") === "ENGAGEMENT_PANEL_VISIBILITY_EXPANDED"
                    );
                    const allTranscriptControls = Array.from(document.querySelectorAll(
                        "button, [role='button'], tp-yt-paper-button, yt-button-shape, ytd-button-renderer"
                    )).map((element) => {
                        const label = (
                            (element.getAttribute("aria-label") || "") + " " +
                            (element.getAttribute("title") || "") + " " +
                            (element.textContent || "")
                        ).replace(/\s+/g, " ").trim();
                        return {
                            tag: element.tagName.toLowerCase(),
                            label: label.slice(0, 160),
                            visible: elementIsVisible(element)
                        };
                    }).filter((item) => /transcript|transcription/i.test(item.label))
                      .slice(0, 16);
                    const transcriptSections = Array.from(
                        document.querySelectorAll(transcriptSectionSelector)
                    ).slice(0, 6).map((section) => {
                        const controls = transcriptControlElements(section);
                        let hiddenAncestor = null;
                        for (
                            let ancestor = section;
                            ancestor && ancestor.nodeType === 1;
                            ancestor = ancestor.parentElement
                        ) {
                            const style = getComputedStyle(ancestor);
                            if (
                                ancestor.hasAttribute("hidden") ||
                                ancestor.getAttribute("aria-hidden") === "true" ||
                                style.display === "none" ||
                                style.visibility === "hidden"
                            ) {
                                hiddenAncestor = {
                                    tag: ancestor.tagName.toLowerCase(),
                                    id: ancestor.id || null,
                                    hidden_attribute: ancestor.hasAttribute("hidden"),
                                    aria_hidden: ancestor.getAttribute("aria-hidden"),
                                    display: style.display,
                                    visibility: style.visibility
                                };
                                break;
                            }
                        }
                        return {
                            tag: section.tagName.toLowerCase(),
                            visible: elementIsVisible(section),
                            hidden_ancestor: hiddenAncestor,
                            control_count: controls.length,
                            visible_show_transcript_control_count: controls.filter((element) =>
                                isShowTranscriptLabel(
                                    (element.getAttribute("aria-label") || "") + " " +
                                    (element.getAttribute("title") || "") + " " +
                                    (element.textContent || "")
                                ) && elementIsVisible(element)
                            ).length,
                            parent_panel_target_id: section.closest(
                                "ytd-engagement-panel-section-list-renderer"
                            )?.getAttribute("target-id") || null
                        };
                    });
                    const structuredDescription = document.querySelector(
                        "ytd-watch-metadata ytd-structured-description-content-renderer#structured-description"
                    );
                    const descriptionExpanders = Array.from(
                        document.querySelectorAll(descriptionExpandSelector)
                    ).slice(0, 6).map((element) => ({
                        tag: element.tagName.toLowerCase(),
                        id: element.id || null,
                        label: String(
                            element.getAttribute("aria-label") || element.textContent || ""
                        ).replace(/\s+/g, " ").trim().slice(0, 100),
                        visible: elementIsVisible(element),
                        disabled: Boolean(element.disabled || element.getAttribute("aria-disabled") === "true")
                    }));
                    return {
                        engagement_panel_count: allPanels.length,
                        expanded_panel_count: expandedPanels.length,
                        expanded_panels: expandedPanels.slice(0, 8).map((candidate) => ({
                            target_id: candidate.getAttribute("target-id"),
                            data_target_id: candidate.getAttribute("data-target-id"),
                            aria_label: candidate.getAttribute("aria-label"),
                            visible: elementIsVisible(candidate),
                            segment_count: candidate.querySelectorAll(segmentSelector).length
                        })),
                        panel_inventory: allPanels.slice(0, 12).map((candidate) => ({
                            target_id: candidate.getAttribute("target-id"),
                            data_target_id: candidate.getAttribute("data-target-id"),
                            visibility: candidate.getAttribute("visibility"),
                            has_transcript_identity: knownTranscriptPanelTargetIds.has(
                                candidate.getAttribute("target-id") ||
                                candidate.getAttribute("data-target-id")
                            ),
                            segment_count: candidate.querySelectorAll(segmentSelector).length
                        })),
                        known_transcript_panel_count: allPanels.filter((candidate) =>
                            knownTranscriptPanelTargetIds.has(
                                candidate.getAttribute("target-id") ||
                                candidate.getAttribute("data-target-id")
                            )
                        ).length,
                        global_segment_count: document.querySelectorAll(segmentSelector).length,
                        modern_segment_count: document.querySelectorAll(
                            "transcript-segment-view-model"
                        ).length,
                        legacy_segment_count: document.querySelectorAll(
                            "ytd-transcript-segment-renderer"
                        ).length,
                        transcript_section_count: document.querySelectorAll(
                            transcriptSectionSelector
                        ).length,
                        visible_show_transcript_control_count:
                            visibleShowTranscriptButtons().length,
                        description_expand_controls: descriptionExpanders,
                        visible_description_expand_control_count:
                            visibleDescriptionExpandButtons().length,
                        description_expand_poll_count: descriptionExpandPollCount,
                        description_expand_click_attempted: descriptionExpandClickAttempted,
                        description_expand_click_target_tag: descriptionExpandClickTargetTag,
                        description_expand_click_error: descriptionExpandClickError,
                        visible_transcript_section_count: visibleTranscriptSections().length,
                        show_transcript_click_error: showTranscriptClickError,
                        structured_description_hidden: structuredDescription
                            ? structuredDescription.hasAttribute("hidden")
                            : null,
                        structured_description_visible: structuredDescription
                            ? elementIsVisible(structuredDescription)
                            : false,
                        show_transcript_click_attempted: showTranscriptClickAttempted,
                        show_transcript_click_target_tag: clickedShowTranscriptButtonTag,
                        transcript_sections: transcriptSections,
                        transcript_controls: allTranscriptControls,
                        modern_panel_api: modernPanelApiDiagnostic
                    };
                };
                const panelHasSegments = (candidate) =>
                    Boolean(
                        candidate &&
                        elementIsVisible(candidate) &&
                        Array.from(candidate.querySelectorAll(segmentSelector))
                            .some(elementIsVisible)
                    );
                const pageStillMatches = () => {
                    if (currentVideoId() !== expectedVideoId) return false;
                    const renderedId = document.querySelector("ytd-watch-flexy")
                        ?.getAttribute("video-id");
                    return !renderedId || renderedId === expectedVideoId;
                };
                const delay = (milliseconds) =>
                    new Promise((resolve) => setTimeout(resolve, milliseconds));
                const parseTimestampSeconds = (value) => {
                    const text = String(value || "").trim();
                    const hours = text.match(/(\d+)\s*(?:h|hours?)/i);
                    const minutes = text.match(/(\d+)\s*(?:m|min|minutes?)/i);
                    const seconds = text.match(/(\d+)\s*(?:s|sec|seconds?)/i);
                    if (hours || minutes || seconds) {
                        return Number(hours?.[1] || 0) * 3600 +
                            Number(minutes?.[1] || 0) * 60 +
                            Number(seconds?.[1] || 0);
                    }
                    const clock = text.match(/\d+(?::\d{1,2}){1,2}/);
                    if (!clock) return null;
                    const parts = clock[0].split(":").map(Number);
                    if (parts.some((part) => !Number.isFinite(part))) return null;
                    return parts.length === 3
                        ? parts[0] * 3600 + parts[1] * 60 + parts[2]
                        : parts[0] * 60 + parts[1];
                };
                const readSegment = (segment) => {
                    const timestampElement = segment.querySelector(
                        ".ytwTranscriptSegmentViewModelTimestamp, .segment-timestamp, [class*='Timestamp']"
                    );
                    const textElement = segment.querySelector(
                        ".segment-text, .ytAttributedStringHost, [role='text'], yt-formatted-string"
                    );
                    let text = "";
                    if (textElement) {
                        text = textElement.textContent || "";
                    } else {
                        const clone = segment.cloneNode(true);
                        clone.querySelectorAll(
                            "script, style, template, [class*='Timestamp'], .ytwTranscriptSegmentViewModelTimestampA11yLabel"
                        ).forEach((element) => element.remove());
                        text = clone.textContent || "";
                    }
                    const timestampText = timestampElement
                        ? (timestampElement.textContent || timestampElement.getAttribute("aria-label") || "")
                        : "";
                    return {
                        text: String(text).replace(/\s+/g, " ").trim(),
                        start: parseTimestampSeconds(timestampText)
                    };
                };
                const findShowTranscriptButton = () =>
                    visibleShowTranscriptButtons()[0] || null;
                const findPanelScroller = (candidate) => {
                    if (!candidate) return null;
                    const scrollable = [
                        candidate,
                        ...Array.from(candidate.querySelectorAll("*"))
                    ].filter((element) =>
                        element.clientHeight > 80 &&
                        element.scrollHeight > element.clientHeight + 40
                    );
                    scrollable.sort((first, second) =>
                        (second.scrollHeight - second.clientHeight) -
                        (first.scrollHeight - first.clientHeight)
                    );
                    return scrollable[0] || null;
                };

                // The player selection alone does not prove that the visible
                // transcript rows have switched to that track. Read the
                // transcript panel's own language indicator before accepting
                // an exact-track capture.
                // Keep the legacy panel label as the only current acceptance
                // signal. The modern panel may expose a different control model;
                // r20 records its evidence instead of guessing a selector or
                // treating the player's CC setting as proof of panel identity.
                const readPanelLanguageEvidence = (candidate) => {
                    const indicators = [
                        {
                            source: "legacy_transcript_footer_label",
                            selector: "ytd-transcript-footer-renderer #label-text"
                        },
                        {
                            source: "transcript_language_aria_label",
                            selector: "[aria-label*='transcript language' i]"
                        }
                    ];
                    for (const item of indicators) {
                        const indicator = candidate?.querySelector(item.selector);
                        if (!indicator) continue;
                        const label = String(
                            indicator.textContent ||
                            indicator.getAttribute("aria-label") ||
                            indicator.getAttribute("title") ||
                            ""
                        ).replace(/\s+/g, " ").trim();
                        if (!label) continue;
                        return {
                            label,
                            source: item.source,
                            tag: String(indicator.tagName || "").toLowerCase() || null,
                            id: indicator.id || null,
                            role: indicator.getAttribute("role"),
                            aria_label: indicator.getAttribute("aria-label"),
                            title: indicator.getAttribute("title"),
                            visible: elementIsVisible(indicator)
                        };
                    }
                    return { label: "", source: null };
                };
                const readPanelLanguage = (candidate) =>
                    readPanelLanguageEvidence(candidate).label;
                const summarizePanelTrackControls = (candidate) => {
                    const selector = [
                        "ytd-transcript-footer-renderer",
                        "[aria-label*='transcript language' i]",
                        "[aria-label*='language' i]",
                        "[title*='language' i]",
                        "[role='combobox']",
                        "[aria-haspopup='listbox']",
                        "tp-yt-paper-menu-button",
                        "yt-dropdown-menu"
                    ].join(", ");
                    return Array.from(candidate?.querySelectorAll(selector) || [])
                        .slice(0, 20)
                        .map((element) => {
                            const isMenuControl = element.matches(
                                "[role='combobox'], [aria-haspopup='listbox'], " +
                                "tp-yt-paper-menu-button, yt-dropdown-menu"
                            );
                            return {
                                tag: String(element.tagName || "").toLowerCase() || null,
                                id: element.id || null,
                                role: element.getAttribute("role"),
                                aria_label: element.getAttribute("aria-label"),
                                title: element.getAttribute("title"),
                                aria_expanded: element.getAttribute("aria-expanded"),
                                aria_haspopup: element.getAttribute("aria-haspopup"),
                                visible: elementIsVisible(element),
                                menu_label: isMenuControl
                                    ? String(element.textContent || "")
                                        .replace(/\s+/g, " ").trim().slice(0, 120)
                                    : null
                            };
                        });
                };
                // Resolve the panel label against the COMPLETE player track
                // inventory. Never search orderedTracks here: for an exact request,
                // orderedTracks has already been filtered by the requested variant
                // and would make the manual/generated check circular.
                const captureModernPanelViaGetPanel = async () => {
                    // This is the modern transcript panel's own data endpoint.
                    // The native request params identify the video/panel, while the
                    // response must independently identify the selected language
                    // and generated/manual kind before any rows can be accepted.
                    if (!requestedLanguage || requestedGenerated === null) {
                        return { attempted: false };
                    }

                    const requestedTrack = orderedTracks[0] || null;
                    if (!requestedTrack || !requestedTrack.vssId) {
                        return {
                            attempted: true,
                            ok: false,
                            diagnostic: {
                                reason: "requested_track_vss_id_unavailable",
                                requested_language: requestedLanguage,
                                requested_generated: requestedGenerated
                            }
                        };
                    }
                    const exactTrackEntries = captionTracks.filter((track) =>
                        track.vssId === requestedTrack.vssId
                    );
                    if (
                        exactTrackEntries.length !== 1 ||
                        languageBase(exactTrackEntries[0]) !== requestedLanguage ||
                        (exactTrackEntries[0].kind === "asr") !== requestedGenerated
                    ) {
                        return {
                            attempted: true,
                            ok: false,
                            stop: true,
                            code: "TRANSCRIPT_PANEL_TRACK_MISMATCH",
                            message: "The requested player track ID is missing or ambiguous in the current video metadata.",
                            browser_diagnostic: {
                                reason: "requested_track_vss_id_not_unique",
                                requested_language: requestedLanguage,
                                requested_generated: requestedGenerated,
                                requested_track_vss_id: requestedTrack.vssId,
                                matching_track_count: exactTrackEntries.length
                            }
                        };
                    }

                    const readYtConfig = (key) => {
                        try {
                            const configured = window.ytcfg?.get?.(key);
                            if (configured !== undefined && configured !== null) {
                                return configured;
                            }
                        } catch (_error) {
                            // Older YouTube builds may expose only ytcfg.data_.
                        }
                        return window.ytcfg?.data_?.[key] ?? null;
                    };
                    const pageContext = readYtConfig("INNERTUBE_CONTEXT");
                    const pageClient = pageContext?.client;
                    const clientName = String(
                        pageClient?.clientName ||
                        readYtConfig("INNERTUBE_CLIENT_NAME") ||
                        "WEB"
                    ).toUpperCase();
                    const clientVersion = String(
                        readYtConfig("INNERTUBE_CLIENT_VERSION") ||
                        pageClient?.clientVersion ||
                        ""
                    ).trim();
                    if (clientName !== "WEB" || !clientVersion) {
                        return {
                            attempted: true,
                            ok: false,
                            diagnostic: {
                                reason: "dynamic_web_client_context_unavailable",
                                page_client_name: clientName || null,
                                client_version_available: Boolean(clientVersion)
                            }
                        };
                    }

                    const encodeVarint = (value) => {
                        if (!Number.isSafeInteger(value) || value < 0) {
                            throw new Error("Invalid protobuf integer.");
                        }
                        const output = [];
                        let remaining = value;
                        while (remaining > 127) {
                            output.push((remaining % 128) | 128);
                            remaining = Math.floor(remaining / 128);
                        }
                        output.push(remaining);
                        return output;
                    };
                    const encodeBytesField = (fieldNumber, bytes) => [
                        ...encodeVarint(fieldNumber * 8 + 2),
                        ...encodeVarint(bytes.length),
                        ...Array.from(bytes)
                    ];
                    const encoder = new TextEncoder();
                    // Preserve the exact player-provided caption vssId in optional
                    // protobuf field 6. YouTube's modern panel accepts this explicit
                    // track selector and echoes the selected vssId in the continuation.
                    // Never synthesize a track ID from language or generated/manual kind.
                    const innerMessage = [
                        ...encodeBytesField(1, encoder.encode(expectedVideoId)),
                        0x18, 0x02,
                        ...encodeBytesField(6, encoder.encode(requestedTrack.vssId))
                    ];
                    const encodedPanelMessage = encodeBytesField(
                        149,
                        new Uint8Array(innerMessage)
                    );
                    const encodedParams = encodeURIComponent(
                        btoa(String.fromCharCode(...encodedPanelMessage))
                    );
                    const panelContext = {
                        client: {
                            clientName: "WEB",
                            clientVersion,
                            // get_panel silently falls back to the default language
                            // when its requested language is unavailable. Ask for the
                            // exact selected track language, then independently verify
                            // the returned content against the player timed-text witness.
                            hl: String(
                                requestedTrack.languageCode ||
                                pageClient?.hl ||
                                readYtConfig("HL") ||
                                "en"
                            ),
                            gl: String(pageClient?.gl || readYtConfig("GL") || "US")
                        }
                    };
                    const endpoint = new URL(
                        "/youtubei/v1/get_panel?prettyPrint=false",
                        window.location.origin
                    );
                    const controller = new AbortController();
                    const timeoutId = setTimeout(() => controller.abort(), 15000);
                    let response;
                    let responseData;
                    try {
                        response = await fetch(endpoint.toString(), {
                            method: "POST",
                            credentials: "omit",
                            cache: "no-store",
                            headers: {
                                "Content-Type": "application/json",
                                "Accept": "application/json"
                            },
                            body: JSON.stringify({
                                context: panelContext,
                                panelId: "PAmodern_transcript_view",
                                params: encodedParams
                            }),
                            signal: controller.signal
                        });
                        const contentLength = Number(
                            response.headers.get("content-length") || 0
                        );
                        if (contentLength > 20000000) {
                            return {
                                attempted: true,
                                ok: false,
                                diagnostic: {
                                    reason: "modern_panel_response_too_large",
                                    http_status: response.status,
                                    content_length: contentLength
                                }
                            };
                        }
                        const responseText = await response.text();
                        if (responseText.length > 20000000) {
                            return {
                                attempted: true,
                                ok: false,
                                diagnostic: {
                                    reason: "modern_panel_response_too_large",
                                    http_status: response.status,
                                    response_characters: responseText.length
                                }
                            };
                        }
                        if (!response.ok) {
                            return {
                                attempted: true,
                                ok: false,
                                diagnostic: {
                                    reason: "modern_panel_http_error",
                                    http_status: response.status
                                }
                            };
                        }
                        try {
                            responseData = JSON.parse(responseText);
                        } catch (_error) {
                            return {
                                attempted: true,
                                ok: false,
                                diagnostic: {
                                    reason: "modern_panel_invalid_json",
                                    http_status: response.status
                                }
                            };
                        }
                    } catch (error) {
                        return {
                            attempted: true,
                            ok: false,
                            diagnostic: {
                                reason: "modern_panel_fetch_failed",
                                error: String(error?.message || error)
                                    .replace(/\s+/g, " ").slice(0, 160)
                            }
                        };
                    } finally {
                        clearTimeout(timeoutId);
                    }

                    const decodeBase64Bytes = (value) => {
                        let normalized = decodeURIComponent(String(value || ""))
                            .replace(/-/g, "+")
                            .replace(/_/g, "/")
                            .replace(/\s+/g, "");
                        normalized += "=".repeat((4 - normalized.length % 4) % 4);
                        const binary = atob(normalized);
                        const bytes = new Uint8Array(binary.length);
                        for (let index = 0; index < binary.length; index += 1) {
                            bytes[index] = binary.charCodeAt(index);
                        }
                        return bytes;
                    };
                    const decodeProtoFields = (bytes) => {
                        if (!(bytes instanceof Uint8Array)) {
                            throw new Error("Expected protobuf bytes.");
                        }
                        let offset = 0;
                        const readVarint = () => {
                            let value = 0;
                            let multiplier = 1;
                            for (let index = 0; index < 10; index += 1) {
                                if (offset >= bytes.length) {
                                    throw new Error("Truncated protobuf varint.");
                                }
                                const byte = bytes[offset];
                                offset += 1;
                                value += (byte & 127) * multiplier;
                                if (byte < 128) {
                                    if (!Number.isSafeInteger(value)) {
                                        throw new Error("Unsafe protobuf integer.");
                                    }
                                    return value;
                                }
                                multiplier *= 128;
                            }
                            throw new Error("Invalid protobuf varint.");
                        };
                        const fields = new Map();
                        while (offset < bytes.length) {
                            const tag = readVarint();
                            const fieldNumber = Math.floor(tag / 8);
                            const wireType = tag % 8;
                            if (fieldNumber < 1 || fields.has(fieldNumber)) {
                                throw new Error("Repeated or invalid protobuf field.");
                            }
                            let value;
                            if (wireType === 0) {
                                value = readVarint();
                            } else if (wireType === 1 || wireType === 5) {
                                const length = wireType === 1 ? 8 : 4;
                                if (length > bytes.length - offset) {
                                    throw new Error("Truncated protobuf fixed-width field.");
                                }
                                value = bytes.slice(offset, offset + length);
                                offset += length;
                            } else if (wireType === 2) {
                                const length = readVarint();
                                if (length > bytes.length - offset) {
                                    throw new Error("Truncated protobuf bytes field.");
                                }
                                value = bytes.slice(offset, offset + length);
                                offset += length;
                            } else {
                                throw new Error("Unsupported protobuf wire type.");
                            }
                            fields.set(fieldNumber, value);
                        }
                        return fields;
                    };
                    const decodeTextField = (fields, fieldNumber) => {
                        const value = fields.get(fieldNumber);
                        if (!(value instanceof Uint8Array)) return null;
                        return new TextDecoder().decode(value);
                    };
                    const collectSelectedTrackEvidence = (panelRoot, sectionListRoot) => {
                        const records = [];
                        const add = (languageCode, kind, source) => {
                            if (typeof languageCode !== "string" || !languageCode.trim()) return;
                            if (typeof kind !== "string" || !kind.trim()) return;
                            const normalizedKind = kind.trim().toLowerCase();
                            if (!["asr", "standard", "automatic", "manual"].includes(normalizedKind)) return;
                            const key = languageCode.trim().toLowerCase() + "|" + normalizedKind;
                            if (records.some((item) => item.key === key)) return;
                            records.push({
                                key,
                                language_code: languageCode.trim(),
                                track_kind: normalizedKind,
                                source
                            });
                        };
                        const stack = [panelRoot];
                        const visited = new Set();
                        let inspected = 0;
                        while (stack.length && inspected < 20000) {
                            const node = stack.pop();
                            if (!node || typeof node !== "object" || visited.has(node)) continue;
                            visited.add(node);
                            inspected += 1;
                            if (Array.isArray(node)) {
                                for (const child of node) stack.push(child);
                                continue;
                            }
                            if (
                                (node.selected === true || node.isSelected === true) &&
                                typeof node.languageCode === "string"
                            ) {
                                add(
                                    node.languageCode,
                                    node.trackKind || node.kind,
                                    "selected_track_node"
                                );
                            }
                            for (const [key, value] of Object.entries(node)) {
                                if (value && typeof value === "object") stack.push(value);
                            }
                        }
                        for (const [node, source] of [
                            [panelRoot, "panel_selected_fields"],
                            [sectionListRoot, "section_selected_fields"]
                        ]) {
                            add(
                                node?.selectedLanguageCode,
                                node?.selectedTrackKind || node?.trackKind,
                                source
                            );
                        }
                        return records.map(({key, ...record}) => record);
                    };

                    let selectedVideoId;
                    let selectedTrackId;
                    try {
                        const panel = responseData?.content?.engagementPanelSectionListRenderer;
                        const sectionList = panel?.content?.sectionListRenderer;
                        const continuationCommand = sectionList?.header?.searchInputViewModel
                            ?.onInputAction?.command?.innertubeCommand
                            ?.continuationCommand;
                        if (
                            continuationCommand?.request !==
                            "CONTINUATION_REQUEST_TYPE_GET_PANEL"
                        ) {
                            throw new Error("Modern transcript continuation route is missing or unexpected.");
                        }
                        const token = continuationCommand?.token;
                        if (!token) {
                            throw new Error("Modern transcript continuation token is missing.");
                        }
                        const outerFields = decodeProtoFields(decodeBase64Bytes(token));
                        const continuationBytes = outerFields.get(377091426);
                        if (!(continuationBytes instanceof Uint8Array)) {
                            throw new Error("Modern transcript selection continuation is missing.");
                        }
                        const continuationFields = decodeProtoFields(continuationBytes);
                        if (decodeTextField(continuationFields, 2) !== "PAmodern_transcript_view") {
                            throw new Error("Modern transcript continuation identifies another panel.");
                        }
                        const encodedSelectionParams = decodeTextField(continuationFields, 3);
                        if (!encodedSelectionParams) {
                            throw new Error("Modern transcript selected-track parameters are missing.");
                        }
                        const outerParams = decodeProtoFields(
                            decodeBase64Bytes(encodedSelectionParams)
                        );
                        const modernParamsBytes = outerParams.get(149);
                        if (!(modernParamsBytes instanceof Uint8Array)) {
                            throw new Error("Modern transcript selected-track metadata is missing.");
                        }
                        const selectedParams = decodeProtoFields(modernParamsBytes);
                        selectedVideoId = decodeTextField(selectedParams, 1);
                        selectedTrackId = decodeTextField(selectedParams, 6);
                    } catch (error) {
                        return {
                            attempted: true,
                            ok: false,
                            diagnostic: {
                                reason: "modern_panel_selection_unverifiable",
                                error: String(error?.message || error)
                                    .replace(/\s+/g, " ").slice(0, 180),
                                requested_track_vss_id: requestedTrack.vssId,
                                fallback: "strict_dom"
                            }
                        };
                    }

                    // An absent identity is not evidence of a wrong identity.
                    // Never consume modern API segments without both server echoes;
                    // let the independently verified DOM path decide whether it
                    // can prove the requested panel language and track variant.
                    if (!selectedVideoId) {
                        return {
                            attempted: true,
                            ok: false,
                            diagnostic: {
                                reason: "modern_panel_video_selection_unverifiable",
                                selected_video_id: null,
                                expected_video_id: expectedVideoId,
                                requested_track_vss_id: requestedTrack.vssId,
                                fallback: "strict_dom"
                            }
                        };
                    }
                    if (selectedVideoId !== expectedVideoId) {
                        return {
                            attempted: true,
                            ok: false,
                            stop: true,
                            code: "VIDEO_CHANGED",
                            message: "The modern transcript panel response belongs to a different video.",
                            browser_diagnostic: {
                                reason: "modern_panel_video_mismatch",
                                selected_video_id: selectedVideoId,
                                expected_video_id: expectedVideoId
                            }
                        };
                    }
                    const panelRoot = responseData?.content?.engagementPanelSectionListRenderer;
                    const sectionListRoot = panelRoot?.content?.sectionListRenderer;
                    const selectedTrackEvidence = collectSelectedTrackEvidence(
                        panelRoot,
                        sectionListRoot
                    );
                    const metadataResolvedTracks = selectedTrackEvidence.flatMap((evidence) => {
                        const generated = ["asr", "automatic"].includes(evidence.track_kind)
                            ? true
                            : ["standard", "manual"].includes(evidence.track_kind)
                                ? false
                                : null;
                        if (generated === null) return [];
                        return captionTracks.filter((track) =>
                            languageBase(track) === languageBase({
                                languageCode: evidence.language_code
                            }) &&
                            (track.kind === "asr") === generated
                        );
                    });
                    const uniqueMetadataResolvedTracks = Array.from(
                        new Map(metadataResolvedTracks.map((track) => [
                            String(track.vssId || ""), track
                        ])).values()
                    );
                    if (selectedTrackId && selectedTrackId !== requestedTrack.vssId) {
                        return {
                            attempted: true, ok: false, stop: true,
                            code: "TRANSCRIPT_PANEL_TRACK_MISMATCH",
                            message: "The modern transcript panel continuation identified a different caption track.",
                            browser_diagnostic: {
                                reason: "modern_panel_selected_track_mismatch",
                                selected_track_vss_id: selectedTrackId,
                                requested_track_vss_id: requestedTrack.vssId,
                                selected_track_evidence: selectedTrackEvidence,
                                requested_language: requestedLanguage,
                                requested_generated: requestedGenerated
                            }
                        };
                    }
                    if (
                        selectedTrackEvidence.length > 1 ||
                        (
                            selectedTrackEvidence.length === 1 &&
                            uniqueMetadataResolvedTracks.length !== 1
                        )
                    ) {
                        return {
                            attempted: true, ok: false,
                            diagnostic: {
                                reason: selectedTrackEvidence.length > 1 ||
                                    uniqueMetadataResolvedTracks.length > 1
                                    ? "modern_panel_selected_track_evidence_ambiguous"
                                    : "modern_panel_selected_track_evidence_unresolvable",
                                selected_track_evidence: selectedTrackEvidence,
                                selected_track_evidence_count: selectedTrackEvidence.length,
                                resolved_track_count: uniqueMetadataResolvedTracks.length,
                                requested_track_vss_id: requestedTrack.vssId,
                                fallback: "strict_dom"
                            }
                        };
                    }
                    const selectedTrackMetadataProven = (
                        selectedTrackEvidence.length === 1 &&
                        uniqueMetadataResolvedTracks.length === 1 &&
                        uniqueMetadataResolvedTracks[0].vssId === requestedTrack.vssId
                    );
                    if (selectedTrackEvidence.length === 1 &&
                        !selectedTrackMetadataProven) {
                        return {
                            attempted: true, ok: false, stop: true,
                            code: "TRANSCRIPT_PANEL_TRACK_MISMATCH",
                            message: "The modern transcript panel's own selected language/variant evidence does not match the requested player track.",
                            browser_diagnostic: {
                                reason: "modern_panel_selected_track_mismatch",
                                selected_track_evidence: selectedTrackEvidence,
                                requested_track_vss_id: requestedTrack.vssId,
                                requested_language: requestedLanguage,
                                requested_generated: requestedGenerated
                            }
                        };
                    }
                    if (!selectedTrackMetadataProven &&
                        (!panelTrackWitness || !panelWitnessEligible)) {
                        return {
                            attempted: true, ok: false,
                            diagnostic: {
                                reason: "modern_panel_track_selection_unverifiable",
                                selected_video_id: selectedVideoId,
                                selected_track_vss_id: selectedTrackId || null,
                                selected_track_evidence: selectedTrackEvidence,
                                requested_track_vss_id: requestedTrack.vssId,
                                requested_language: requestedLanguage,
                                requested_generated: requestedGenerated,
                                player_selection_confirmed: playerSelectionConfirmed,
                                player_selected_track: playerSelectedTrack ? {
                                    language_code: playerSelectedTrack.languageCode || null,
                                    kind: playerSelectedTrack.kind || null,
                                    vss_id: playerSelectedTrack.vssId || null
                                } : null,
                                exact_player_track_witness_available: Boolean(
                                    panelTrackWitness && panelWitnessEligible
                                ),
                                fallback: "strict_dom"
                            }
                        };
                    }

                    const videoDurationSeconds = Number(playerResponse?.videoDetails?.lengthSeconds || 0);
                    if (!Number.isFinite(videoDurationSeconds) || videoDurationSeconds <= 0) {
                        return {attempted:true,ok:false,diagnostic:{
                            reason:"modern_panel_video_duration_unknown",
                            selected_video_id:selectedVideoId,
                            selected_track_vss_id:selectedTrackId || null
                        }};
                    }
                    return {
                        attempted:true,
                        ok:true,
                        capture:{
                            ok:true,video_id:expectedVideoId,
                            language:captionText(requestedTrack),
                            language_code:requestedTrack.languageCode,
                            is_generated:requestedTrack.kind==="asr",
                            snippets:[],
                            pending_modern_panel_parse:true,
                            modern_panel_response:responseData,
                            modern_panel_parse_context:{
                                expected_video_id:expectedVideoId,
                                selected_video_id:selectedVideoId,
                                selected_track_vss_id:selectedTrackId || null,
                                selected_track_evidence:selectedTrackEvidence,
                                selected_track_metadata_proven:selectedTrackMetadataProven,
                                requested_track:{
                                    language_code:requestedTrack.languageCode,
                                    kind:requestedTrack.kind || "",
                                    vss_id:requestedTrack.vssId
                                },
                                video_duration_seconds:videoDurationSeconds
                            },
                            video_metadata:extractVideoMetadata(),
                            source:"youtube_transcript_panel",
                            track_witness:selectedTrackMetadataProven ? null : (panelTrackWitness || null),
                            browser_diagnostic:{
                                panel_api:"youtubei/v1/get_panel",
                                selected_video_id:selectedVideoId,
                                selected_track_vss_id:selectedTrackId || null,
                                selected_track_evidence:selectedTrackEvidence,
                                track_identity_source:selectedTrackMetadataProven
                                    ? "modern_panel_response"
                                    : "exact_player_timedtext_content_witness_required",
                                player_selection_confirmed:playerSelectionConfirmed,
                                parser_pending:true
                            }
                        }
                    };
                };

                const findPanelTrackCandidates = (languageLabel) => {
                    const normalizedLabel = String(languageLabel || "")
                        .replace(/\s+/g, " ")
                        .trim()
                        .toLowerCase();
                    if (!normalizedLabel) return [];
                    return captionTracks.filter((track) => {
                        const trackLabel = captionText(track)
                            .replace(/\s+/g, " ")
                            .trim()
                            .toLowerCase();
                        return Boolean(
                            trackLabel &&
                            (
                                normalizedLabel.includes(trackLabel) ||
                                trackLabel.includes(normalizedLabel)
                            )
                        );
                    });
                };

                let panel = expandedPanel();
                let openedPanel = false;
                let clickedShowTranscript = false;
                let playerSelectedTrack = null;
                let playerTrackSelectionAttempted = false;
                let playerTrackSetterAvailable = false;
                let playerTrackGetterAvailable = false;
                let playerTrackSelectionError = null;
                let playerSelectionConfirmed = false;
                if (requestedLanguage && orderedTracks.length) {
                    try {
                        const player = document.getElementById("movie_player");
                        const requestedTrack = orderedTracks[0];
                        playerTrackSetterAvailable = Boolean(
                            player && typeof player.setOption === "function"
                        );
                        playerTrackGetterAvailable = Boolean(
                            player && typeof player.getOption === "function"
                        );
                        if (playerTrackSetterAvailable) {
                            playerTrackSelectionAttempted = true;
                            player.setOption("captions", "track", {
                                languageCode: requestedTrack.languageCode,
                                kind: requestedTrack.kind,
                                vssId: requestedTrack.vssId
                            });
                            if (playerTrackGetterAvailable) {
                                const selectionDeadline = Date.now() + 3000;
                                while (Date.now() < selectionDeadline) {
                                    playerSelectedTrack = player.getOption("captions", "track");
                                    const sameVariantTrackCount = captionTracks.filter((candidate) =>
                                        languageBase(candidate) === requestedLanguage &&
                                        trackMatchesVariant(candidate, requestedGenerated)
                                    ).length;
                                    if (
                                        playerSelectedTrack &&
                                        languageBase(playerSelectedTrack) === requestedLanguage &&
                                        (playerSelectedTrack.kind === "asr") === requestedGenerated &&
                                        (
                                            playerSelectedTrack.vssId === requestedTrack.vssId ||
                                            (!playerSelectedTrack.vssId && sameVariantTrackCount === 1)
                                        )
                                    ) {
                                        playerSelectionConfirmed = true;
                                        break;
                                    }
                                    await delay(150);
                                }
                            } else {
                                await delay(350);
                            }
                        }
                    } catch (error) {
                        playerTrackSelectionError = String(error?.message || error)
                            .replace(/\s+/g, " ").slice(0, 180);
                        // The player state is diagnostic only. The modern panel
                        // response or strict panel-owned DOM must prove the track.
                    }
                    panel = expandedPanel();
                }

                // Select the requested player track before asking the modern panel
                // for content. The prior ordering queried get_panel first, while
                // YouTube still had the default English player track selected.
                let modernPanelApiDiagnostic = null;
                const modernPanelCapture = await captureModernPanelViaGetPanel();
                if (modernPanelCapture?.attempted) {
                    if (modernPanelCapture.ok) {
                        return modernPanelCapture.capture;
                    }
                    modernPanelApiDiagnostic =
                        modernPanelCapture.browser_diagnostic ||
                        modernPanelCapture.diagnostic ||
                        null;
                    if (modernPanelCapture.stop) {
                        return {
                            ok: false,
                            code: modernPanelCapture.code || "TRANSCRIPT_PANEL_TRACK_MISMATCH",
                            message: modernPanelCapture.message ||
                                "The modern transcript panel failed exact track verification.",
                            browser_diagnostic: {
                                modern_panel_api: modernPanelApiDiagnostic
                            }
                        };
                    }
                }

                if (!panel) {
                    // The transcript section is inside YouTube's structured
                    // description on the current watch layout. That subtree can
                    // remain hidden until the PRIMARY watch-metadata "more" button
                    // is activated. Never select a duplicate #expand inside a
                    // hidden transcript panel or unrelated description component.
                    let showButton = findShowTranscriptButton();
                    if (!showButton) {
                        // The primary watch-metadata description expander may appear
                        // after the initial DOM probe. Poll for it throughout the
                        // launcher window instead of checking it only once.
                        const launcherDeadline = Date.now() + 8000;
                        while (!showButton && Date.now() < launcherDeadline) {
                            if (!pageStillMatches()) {
                                return {
                                    ok: false,
                                    code: "VIDEO_CHANGED",
                                    message: "The YouTube page changed while expanding its description."
                                };
                            }

                            descriptionExpandPollCount += 1;
                            if (!descriptionExpandClickAttempted) {
                                const expandButton =
                                    visibleDescriptionExpandButtons()[0] || null;
                                if (expandButton) {
                                    descriptionExpandClickAttempted = true;
                                    descriptionExpandClickTargetTag =
                                        String(expandButton.tagName || "").toLowerCase() || null;
                                    try {
                                        expandButton.click();
                                    } catch (error) {
                                        descriptionExpandClickError =
                                            String(error?.message || error)
                                                .replace(/\s+/g, " ")
                                                .slice(0, 180);
                                    }
                                }
                            }

                            await delay(200);
                            showButton = findShowTranscriptButton();
                        }
                    }

                    // If the page already had a visible transcript launcher, use it
                    // directly. Clicking a launcher is the only supported way to
                    // change YouTube's own engagement-panel state.
                    if (showButton) {
                        showTranscriptClickAttempted = true;
                        clickedShowTranscriptButtonTag =
                            String(showButton.tagName || "").toLowerCase() || null;
                        try {
                            showButton.click();
                            openedPanel = true;
                            clickedShowTranscript = true;
                        } catch (error) {
                            showTranscriptClickError =
                                String(error?.message || error).replace(/\s+/g, " ").slice(0, 180);
                        }
                    }
                }

                const firstSegmentDeadline = Date.now() + 20000;
                let sawPanel = Boolean(panel);
                while (Date.now() < firstSegmentDeadline && !panelHasSegments(panel)) {
                    await delay(250);
                    if (!pageStillMatches()) {
                        return {
                            ok: false,
                            code: "VIDEO_CHANGED",
                            message: "The YouTube page changed while its transcript panel was loading."
                        };
                    }
                    panel = expandedPanel() || panel;
                    if (panel) sawPanel = true;
                }
                if (!panelHasSegments(panel)) {
                    const diagnostic = panelDiscoveryDiagnostic();
                    const failureCode = sawPanel
                        ? "TRANSCRIPT_PANEL_INCOMPLETE"
                        : showTranscriptClickAttempted
                            ? "TRANSCRIPT_PANEL_NOT_OPENED"
                            : "NO_TRANSCRIPT_CONTROL";
                    return {
                        ok: false,
                        code: failureCode,
                        message: failureCode === "NO_TRANSCRIPT_CONTROL"
                            ? "No visible Show transcript control or already-open transcript panel was available after checking the watch-metadata description expander."
                            : failureCode === "TRANSCRIPT_PANEL_NOT_OPENED"
                                ? "The visible Show transcript control was activated, but YouTube did not open a transcript panel."
                                : "YouTube exposed a transcript panel but did not render timestamped caption rows.",
                        browser_diagnostic: diagnostic
                    };
                }

                const videoDurationSeconds = Number(
                    playerResponse?.videoDetails?.lengthSeconds || 0
                );
                if (!Number.isFinite(videoDurationSeconds) || videoDurationSeconds <= 0) {
                    return {
                        ok: false,
                        code: "TRANSCRIPT_PANEL_DURATION_UNKNOWN",
                        message: "The player did not expose a valid video duration for transcript coverage verification."
                    };
                }

                let panelLanguage = readPanelLanguage(panel);
                let panelTrackMatches = findPanelTrackCandidates(panelLanguage);
                let panelSelectedTrack = panelTrackMatches.length === 1
                    ? panelTrackMatches[0]
                    : null;
                const panelConfirmsRequestedTrack = () => Boolean(
                    panelLanguage &&
                    panelTrackMatches.length === 1 &&
                    panelSelectedTrack &&
                    languageBase(panelSelectedTrack) === requestedLanguage &&
                    (
                        requestedGenerated === null ||
                        (panelSelectedTrack.kind === "asr") === requestedGenerated
                    )
                );

                // The panel may still be rendering the previous transcript
                // after the player caption option changes. Allow its own
                // language indicator time to catch up, but never substitute
                // the player's selected-track state for panel confirmation.
                const panelTrackConfirmationDeadline = Date.now() + 5000;
                while (
                    requestedLanguage &&
                    !panelConfirmsRequestedTrack() &&
                    !(panelTrackWitness && panelWitnessEligible) &&
                    Date.now() < panelTrackConfirmationDeadline
                ) {
                    await delay(250);
                    panel = expandedPanel() || panel;
                    panelLanguage = readPanelLanguage(panel);
                    panelTrackMatches = findPanelTrackCandidates(panelLanguage);
                    panelSelectedTrack = panelTrackMatches.length === 1
                        ? panelTrackMatches[0]
                        : null;
                }

                const playerSelectedMatch = playerSelectedTrack &&
                    orderedTracks.find((track) =>
                        playerSelectedTrack.languageCode === track.languageCode &&
                        (
                            !playerSelectedTrack.kind ||
                            (playerSelectedTrack.kind || "") === (track.kind || "")
                        ) &&
                        (
                            !playerSelectedTrack.vssId ||
                            playerSelectedTrack.vssId === track.vssId
                        )
                    );
                const selectedTrack = requestedLanguage
                    ? (
                        panelSelectedTrack ||
                        (
                            panelTrackWitness && panelWitnessEligible
                                ? orderedTracks[0]
                                : null
                        )
                    )
                    : panelSelectedTrack || playerSelectedMatch || orderedTracks[0] || null;

                if (
                    requestedLanguage &&
                    (
                        (
                            !panelConfirmsRequestedTrack() &&
                            !(panelTrackWitness && panelWitnessEligible)
                        ) ||
                        !selectedTrack ||
                        languageBase(selectedTrack) !== requestedLanguage ||
                        (
                            requestedGenerated !== null &&
                            (selectedTrack.kind === "asr") !== requestedGenerated
                        )
                    )
                ) {
                    return {
                        ok: false,
                        code: "TRANSCRIPT_PANEL_TRACK_MISMATCH",
                        message: panelLanguage
                            ? "The transcript panel reported '" + panelLanguage +
                                "' and did not confirm the requested caption language and variant."
                            : "The transcript panel did not expose a language label to confirm the requested caption language and variant.",
                        browser_diagnostic: {
                            // Preserve the r13 summary fields for existing log readers.
                            panel_language: panelLanguage || null,
                            requested_language: requestedLanguage,
                            requested_generated: requestedGenerated,
                            panel_track_label_match: Boolean(panelSelectedTrack),
                            panel_track_match_count: panelTrackMatches.length,
                            panel_track_match_ambiguous: panelTrackMatches.length > 1,
                            panel_track_match_candidates: panelTrackMatches.slice(0, 12).map(
                                (track) => ({
                                    language_code: track.languageCode || null,
                                    kind: track.kind || null,
                                    vss_id: track.vssId || null,
                                    label: captionText(track).slice(0, 120)
                                })
                            ),
                            modern_panel_api: modernPanelApiDiagnostic,
                            player_selected_language_code:
                                playerSelectedMatch?.languageCode || null,
                            player_selected_kind: playerSelectedMatch?.kind || null,
                            // r20 adds the missing evidence needed to distinguish a
                            // modern panel with no language control from a selector
                            // regression or a player-track selection failure.
                            panel_target_id: panel?.getAttribute("target-id") || null,
                            panel_data_target_id: panel?.getAttribute("data-target-id") || null,
                            panel_dom_variant:
                                (panel?.getAttribute("target-id") ||
                                    panel?.getAttribute("data-target-id")) ===
                                    "PAmodern_transcript_view"
                                    ? "modern"
                                    : (panel?.getAttribute("target-id") ||
                                        panel?.getAttribute("data-target-id")) ===
                                        "engagement-panel-searchable-transcript"
                                        ? "legacy"
                                        : "unknown",
                            panel_visible: elementIsVisible(panel),
                            panel_segment_counts: {
                                modern: panel?.querySelectorAll(
                                    "transcript-segment-view-model"
                                ).length || 0,
                                legacy: panel?.querySelectorAll(
                                    "ytd-transcript-segment-renderer"
                                ).length || 0
                            },
                            panel_language_evidence: readPanelLanguageEvidence(panel),
                            panel_language_controls: summarizePanelTrackControls(panel),
                            panel_discovery: panelDiscoveryDiagnostic(),
                            player_set_option_available: playerTrackSetterAvailable,
                            player_get_option_available: playerTrackGetterAvailable,
                            player_selection_attempted: playerTrackSelectionAttempted,
                            player_selection_error: playerTrackSelectionError,
                            player_selected_track: playerSelectedTrack ? {
                                language_code: playerSelectedTrack.languageCode || null,
                                kind: playerSelectedTrack.kind || null,
                                vss_id: playerSelectedTrack.vssId || null
                            } : null,
                            player_selected_track_match: playerSelectedMatch ? {
                                language_code: playerSelectedMatch.languageCode || null,
                                kind: playerSelectedMatch.kind || null,
                                vss_id: playerSelectedMatch.vssId || null,
                                label: captionText(playerSelectedMatch).slice(0, 120)
                            } : null,
                            requested_track: orderedTracks[0] ? {
                                language_code: orderedTracks[0].languageCode || null,
                                kind: orderedTracks[0].kind || null,
                                vss_id: orderedTracks[0].vssId || null,
                                label: captionText(orderedTracks[0]).slice(0, 120)
                            } : null,
                            player_available_track_candidates: captionTracks.slice(0, 24).map(
                                (track) => ({
                                    language_code: track.languageCode || null,
                                    kind: track.kind || null,
                                    vss_id: track.vssId || null,
                                    label: captionText(track).slice(0, 120)
                                })
                            ),
                            player_eligible_requested_track_candidates: orderedTracks.slice(0, 24).map(
                                (track) => ({
                                    language_code: track.languageCode || null,
                                    kind: track.kind || null,
                                    vss_id: track.vssId || null,
                                    label: captionText(track).slice(0, 120)
                                })
                            )
                        }
                    };
                }

                const collected = new Map();
                let scroller = findPanelScroller(panel);
                const savedScrollTop = scroller ? scroller.scrollTop : 0;
                const collectionBudgetMs = Math.min(
                    240000,
                    Math.max(20000, 15000 + videoDurationSeconds * 60)
                );
                const collectionDeadline = Date.now() + collectionBudgetMs;
                let idleChecks = 0;
                let maxCaptionStart = 0;
                const harvestSegments = () => {
                    const elements = Array.from(panel.querySelectorAll(segmentSelector));
                    for (const element of elements) {
                        const segment = readSegment(element);
                        if (!segment.text || !Number.isFinite(segment.start) || segment.start < 0) {
                            continue;
                        }
                        const key = String(segment.start) + "|" + segment.text;
                        if (!collected.has(key)) collected.set(key, segment);
                        maxCaptionStart = Math.max(maxCaptionStart, segment.start);
                    }
                };

                try {
                    while (Date.now() < collectionDeadline) {
                        if (!pageStillMatches()) {
                            return {
                                ok: false,
                                code: "VIDEO_CHANGED",
                                message: "The YouTube page changed while its transcript panel was being collected."
                            };
                        }
                        panel = expandedPanel() || panel;
                        scroller = findPanelScroller(panel) || scroller;
                        const previousCount = collected.size;
                        harvestSegments();
                        idleChecks = collected.size === previousCount ? idleChecks + 1 : 0;

                        const atBottom = !scroller ||
                            (scroller.scrollHeight - scroller.clientHeight - scroller.scrollTop) < 8;
                        const timelineCoverage = maxCaptionStart / videoDurationSeconds;
                        if (atBottom && idleChecks >= 6 && timelineCoverage >= 0.95) break;
                        if (atBottom && idleChecks >= 40) break;
                        if (scroller && !atBottom) {
                            scroller.scrollTop += Math.max(160, scroller.clientHeight * 0.75);
                        }
                        await delay(scroller && !atBottom ? 120 : 200);
                    }
                    harvestSegments();
                } finally {
                    if (scroller) {
                        try {
                            scroller.scrollTop = savedScrollTop;
                        } catch (_error) {
                            // Restoring the reader's scroll position is best-effort.
                        }
                    }
                    if (openedPanel) {
                        const closeButton = panel?.querySelector(
                            "yt-icon-button#visibility-button button, " +
                            "button[aria-label*='Close' i], [role='button'][aria-label*='Close' i]"
                        );
                        if (closeButton) closeButton.click();
                    }
                }

                const segments = Array.from(collected.values()).sort(
                    (first, second) => first.start - second.start
                );
                const lastSegment = segments[segments.length - 1];
                const finalCoverage = lastSegment
                    ? lastSegment.start / videoDurationSeconds
                    : 0;
                if (!segments.length || finalCoverage < 0.95) {
                    return {
                        ok: false,
                        code: "TRANSCRIPT_PANEL_INCOMPLETE",
                        message: (
                            "The rendered transcript panel did not cover enough of the video timeline " +
                            "(" + (finalCoverage * 100).toFixed(1) + "% observed; at least 95% required)."
                        )
                    };
                }
                for (let index = 1; index < segments.length; index += 1) {
                    if (segments[index].start < segments[index - 1].start) {
                        return {
                            ok: false,
                            code: "TRANSCRIPT_PANEL_INCONSISTENT",
                            message: "YouTube's transcript panel returned timestamps out of order."
                        };
                    }
                }

                const totalCharacters = segments.reduce(
                    (total, item) => total + item.text.length,
                    0
                );
                if (segments.length > 100000 || totalCharacters > 1500000) {
                    return {
                        ok: false,
                        code: "CAPTION_LIMIT_EXCEEDED",
                        message: "This video's transcript exceeds the current indexing limit."
                    };
                }

                const snippets = segments.map((segment, index) => ({
                    text: segment.text,
                    start: segment.start,
                    duration: index + 1 < segments.length
                        ? Math.max(0, segments[index + 1].start - segment.start)
                        : 0
                }));


                return {
                    ok: true,
                    video_id: expectedVideoId,
                    language: panelLanguage ||
                        (selectedTrack ? captionText(selectedTrack) : "YouTube transcript"),
                    language_code: selectedTrack?.languageCode || "und",
                    is_generated: selectedTrack?.kind === "asr",
                    snippets,
                    video_metadata: extractVideoMetadata(),
                    source: "youtube_transcript_panel",
                    track_witness: panelTrackWitness || null,
                    browser_diagnostic: {
                        panel_api_attempt: modernPanelApiDiagnostic,
                        panel_target_id: panel?.getAttribute("target-id") || null,
                        panel_data_target_id: panel?.getAttribute("data-target-id") || null,
                        panel_language_evidence: readPanelLanguageEvidence(panel),
                        panel_track_label_match: Boolean(panelSelectedTrack),
                        panel_track_match_count: panelTrackMatches.length,
                        panel_track_match_ambiguous: panelTrackMatches.length > 1,
                        panel_track_confirmed_by_dom: panelConfirmsRequestedTrack(),
                        track_identity_source: panelConfirmsRequestedTrack()
                            ? "panel_dom_label"
                            : "exact_player_timedtext_content_witness_required",
                        panel_segment_count: snippets.length,
                        panel_final_coverage: finalCoverage,
                        player_track_selection_confirmed: playerSelectionConfirmed
                    }
                };
            };
            // Bulk intake can explicitly exercise the rendered transcript-panel
            // route instead of depending on timed-text failure to reach this fallback.
            // Capture an exact player timed-text witness before opening the panel.
            // This is validation-only for panel requests: the transcript-panel result
            // remains the indexed content source and route.
            const panelRouteRequested =
                requestedAcquisitionMethod === "youtube_transcript_panel";
            const requestedPanelTrack = panelRouteRequested
                ? (orderedTracks[0] || null)
                : null;
            if (requestedPanelTrack) {
                const sameVariantTracks = captionTracks.filter((candidate) =>
                    languageBase(candidate) === requestedLanguage &&
                    trackMatchesVariant(candidate, requestedGenerated)
                );
                panelWitnessEligible = (
                    sameVariantTracks.length === 1 &&
                    sameVariantTracks[0].vssId === requestedPanelTrack.vssId
                );
                try {
                    const player = document.getElementById("movie_player");
                    if (player && typeof player.setOption === "function") {
                        player.setOption("captions", "track", {
                            languageCode: requestedPanelTrack.languageCode,
                            kind: requestedPanelTrack.kind,
                            vssId: requestedPanelTrack.vssId
                        });
                    }
                } catch (_error) {
                    // The later strict panel label or content comparison still applies.
                }
            }

            // Try up to six highest-priority tracks for ordinary player capture.
            // A panel request witnesses only its one exact requested track.
            const attempts = panelRouteRequested
                ? (requestedPanelTrack ? [requestedPanelTrack] : [])
                : orderedTracks.slice(0, 6);
            const failures = [];
            for (const track of attempts) {
                if (!track.baseUrl) {
                    continue;
                }
                try {
                    const baseCaptionUrl = new URL(track.baseUrl, window.location.origin);
                    const isPoTokenGated = baseCaptionUrl.searchParams.get("exp") === "xpe";
                    const playerResult = await getPlayerTimedTextResponse(track);
                    if (playerResult.videoChanged) {
                        return {
                            ok: false,
                            code: "VIDEO_CHANGED",
                            message: "The YouTube video changed while the player was retrieving captions."
                        };
                    }
                    if (playerResult.error) {
                        if (panelRouteRequested) {
                            failures.push(
                                "The player timed-text witness was unavailable: " +
                                String(playerResult.error.message || playerResult.error.code || "unknown error")
                            );
                            break;
                        }
                        return {
                            ok: false,
                            code: playerResult.error.code,
                            message: playerResult.error.message
                        };
                    }

                    let raw = "";
                    let responseContentType = "";
                    let responseStatus = 0;
                    let responseSource = "youtube_player_response";
                    if (playerResult.response) {
                        raw = playerResult.response.body;
                        responseContentType = playerResult.response.contentType;
                        responseStatus = playerResult.response.status;
                    } else if (isPoTokenGated) {
                        failures.push(
                            "The YouTube player did not deliver a non-empty response for the " +
                            "requested exp=xpe track (matching tokenized responses: " +
                            playerResult.matchedResponses +
                            "; empty/unusable responses: " + playerResult.emptyResponses +
                            "; last HTTP status: " + (playerResult.lastStatus || "unknown") +
                            "; content type: " + (playerResult.lastContentType || "unknown") +
                            "; interceptor available: " + (playerResult.interceptorAvailable === true) +
                            "; alternate player client: " +
                            String(playerResult.fallbackDiagnostic || "not attempted") +
                            ")."
                        );
                        continue;
                    } else {
                        // Keep the established direct-fetch behavior for ordinary
                        // non-gated tracks. Gated tracks must use the player's response.
                        const fallbackUrl = new URL(baseCaptionUrl.toString());
                        fallbackUrl.searchParams.set("fmt", "json3");
                        const controller = new AbortController();
                        const timeoutId = setTimeout(() => controller.abort(), 8000);
                        let response;
                        try {
                            response = await fetch(fallbackUrl.toString(), {
                                method: "GET",
                                credentials: "include",
                                cache: "no-store",
                                signal: controller.signal
                            });
                        } finally {
                            clearTimeout(timeoutId);
                        }

                        responseContentType = String(
                            response.headers.get("content-type") || ""
                        ).split(";", 1)[0].trim().toLowerCase().slice(0, 80);
                        responseStatus = response.status;
                        responseSource = "youtube_timedtext_direct_fallback";

                        const adoptIOSFallback = async (directFailure) => {
                            const iosFallback = await fetchInnertubeTimedTextFallback(track);
                            if (iosFallback.error) {
                                return { ok: false, error: iosFallback.error };
                            }
                            if (!iosFallback.response) {
                                failures.push(directFailure);
                                failures.push(
                                    iosFallback.diagnostic ||
                                    "The exact-track IOS timed-text fallback was unavailable."
                                );
                                return { ok: false };
                            }
                            raw = iosFallback.response.body;
                            responseContentType = iosFallback.response.contentType;
                            responseStatus = iosFallback.response.status;
                            responseSource = "youtube_innertube_ios_timedtext_fallback";
                            return { ok: true };
                        };

                        if (!response.ok) {
                            const adopted = await adoptIOSFallback(
                                "The direct WEB timed-text request returned HTTP " +
                                response.status + " (" +
                                (responseContentType || "unknown content type") + ")."
                            );
                            if (adopted.error) {
                                return {
                                    ok: false,
                                    code: adopted.error.code,
                                    message: adopted.error.message
                                };
                            }
                            if (!adopted.ok) {
                                continue;
                            }
                        } else {
                            raw = await response.text();
                            const normalizedDirectBody = raw
                                .replace(/^\uFEFF/, "")
                                .trimStart();
                            const directLooksLikeHtml =
                                responseContentType.includes("html") ||
                                /^(?:<!doctype\s+html\b|<html\b)/i.test(
                                    normalizedDirectBody.slice(0, 1024)
                                ) ||
                                /<html(?:\s|>)/i.test(normalizedDirectBody.slice(0, 1024));
                            const directLooksLikeJson3 =
                                normalizedDirectBody.startsWith("{");
                            const directLooksLikeTimedTextXml =
                                /^(?:<\?xml\b[\s\S]*?\?>\s*)?<(?:transcript|timedtext)(?:\s|>)/i.test(
                                    normalizedDirectBody
                                );
                            if (
                                !normalizedDirectBody ||
                                directLooksLikeHtml ||
                                (!directLooksLikeJson3 && !directLooksLikeTimedTextXml)
                            ) {
                                const adopted = await adoptIOSFallback(
                                    "The direct WEB timed-text response was unusable " +
                                    "(content type: " +
                                    (responseContentType || "unknown") +
                                    "; empty, HTML, or unrecognized body)."
                                );
                                if (adopted.error) {
                                    return {
                                        ok: false,
                                        code: adopted.error.code,
                                        message: adopted.error.message
                                    };
                                }
                                if (!adopted.ok) {
                                    continue;
                                }
                            }
                        }
                    }

                    if (responseStatus < 200 || responseStatus >= 300) {
                        failures.push(
                            "The player timed-text response returned HTTP " +
                            (responseStatus || "unknown") + "."
                        );
                        continue;
                    }
                    if (!raw) {
                        failures.push(
                            "The player timed-text response was empty " +
                            "(content type: " + (responseContentType || "unknown") +
                            "; source: " + responseSource + ")."
                        );
                        continue;
                    }
                    if (raw.length > MAX_XML_RESPONSE_CHARS) {
                        if (panelRouteRequested) {
                            failures.push(
                                "The exact player timed-text witness exceeded the browser parsing safety limit."
                            );
                            break;
                        }
                        return {
                            ok: false,
                            code: "CAPTION_RESPONSE_TOO_LARGE",
                            message: "The timed-text response exceeded the browser parsing safety limit."
                        };
                    }

                    const normalizedResponse = raw
                        .replace(/^\uFEFF/, "")
                        .trimStart();
                    let snippets = [];
                    let jsonParsed = false;
                    let xmlPayload = null;
                    try {
                        const jsonPayload = JSON.parse(raw);
                        jsonParsed = true;
                        snippets = parseJson3(jsonPayload);
                    } catch (_error) {
                        // Non-JSON3 responses are classified below before XML parsing.
                    }

                    if (jsonParsed) {
                        if (!snippets.length) {
                            failures.push("The player response contained JSON without timed caption segments.");
                            continue;
                        }
                    } else {
                        const responsePrefix = normalizedResponse.slice(0, 1024);
                        const looksLikeHtml =
                            /^(?:<!doctype\s+html\b|<html\b)/i.test(responsePrefix) ||
                            /<html(?:\s|>)/i.test(responsePrefix);
                        const looksLikeTimedTextXml =
                            /^(?:<\?xml\b[\s\S]*?\?>\s*)?<(?:transcript|timedtext)(?:\s|>)/i.test(
                                normalizedResponse
                            );

                        if (
                            responseContentType.includes("html") ||
                            looksLikeHtml ||
                            !looksLikeTimedTextXml
                        ) {
                            failures.push(
                                "The player returned an unrecognized caption response " +
                                "(content type: " + (responseContentType || "unknown") +
                                "; response length: " + raw.length + " characters; source: " +
                                responseSource + ")."
                            );
                            continue;
                        }

                        // XML is parsed later in the extension isolated world, away
                        // from the YouTube page's Trusted Types policy.
                        xmlPayload = raw;
                    }

                    if (xmlPayload !== null) {
                        if (panelRouteRequested) {
                            if (panelWitnessEligible) {
                                panelTrackWitness = {
                                    pending_xml_parse: true,
                                    xml_payload: xmlPayload,
                                    video_id: expectedVideoId,
                                    language_code: track.languageCode || "",
                                    is_generated: track.kind === "asr",
                                    vss_id: track.vssId || null
                                };
                            } else {
                                failures.push(
                                    "The requested panel route has no unique player track identity for an independent witness."
                                );
                            }
                            break;
                        }
                        if (currentVideoId() !== expectedVideoId) {
                            return {
                                ok: false,
                                code: "VIDEO_CHANGED",
                                message: "The YouTube video changed while captions were being retrieved."
                            };
                        }

                        const videoIdFromPlayer = playerResponse?.videoDetails?.videoId;
                        if (videoIdFromPlayer && videoIdFromPlayer !== expectedVideoId) {
                            return {
                                ok: false,
                                code: "VIDEO_CHANGED",
                                message: "The YouTube player changed videos while captions were being retrieved."
                            };
                        }

                        return {
                            ok: true,
                            pending_xml_parse: true,
                            xml_payload: xmlPayload,
                            video_id: expectedVideoId,
                            language: captionText(track),
                            language_code: track.languageCode || "und",
                            is_generated: track.kind === "asr",
                            video_metadata: extractVideoMetadata(),
                            source: "youtube_player_timedtext"
                        };
                    }

                    const totalCharacters = snippets.reduce(
                        (total, item) => total + item.text.length,
                        0
                    );
                    if (snippets.length > 100000 || totalCharacters > 1500000) {
                        if (panelRouteRequested) {
                            failures.push(
                                "The exact player timed-text witness exceeded the caption indexing limits."
                            );
                            break;
                        }
                        return {
                            ok: false,
                            code: "CAPTION_LIMIT_EXCEEDED",
                            message: "This video's caption track is larger than the current indexing limit."
                        };
                    }

                    if (panelRouteRequested) {
                        if (panelWitnessEligible) {
                            panelTrackWitness = {
                                video_id: expectedVideoId,
                                language_code: track.languageCode || "",
                                is_generated: track.kind === "asr",
                                vss_id: track.vssId || null,
                                snippets
                            };
                        } else {
                            failures.push(
                                "The requested panel route has no unique player track identity for an independent witness."
                            );
                        }
                        break;
                    }

                    if (currentVideoId() !== expectedVideoId) {
                        return {
                            ok: false,
                            code: "VIDEO_CHANGED",
                            message: "The YouTube video changed while captions were being retrieved."
                        };
                    }

                    const videoIdFromPlayer = playerResponse?.videoDetails?.videoId;
                    if (videoIdFromPlayer && videoIdFromPlayer !== expectedVideoId) {
                        return {
                            ok: false,
                            code: "VIDEO_CHANGED",
                            message: "The YouTube player changed videos while captions were being retrieved."
                        };
                    }

                    return {
                        ok: true,
                        video_id: expectedVideoId,
                        language: captionText(track),
                        language_code: track.languageCode || "und",
                        is_generated: track.kind === "asr",
                        snippets,
                        video_metadata: extractVideoMetadata(),
                        source: "youtube_player_timedtext"
                    };
                } catch (error) {
                    failures.push(error?.name === "AbortError"
                        ? "caption request timed out"
                        : String(error?.message || error));
                }
            }

            // A forced timed-text request must not silently turn into a panel
            // capture; the intake driver is balancing and auditing the exact route.
            if (requestedAcquisitionMethod === "youtube_player_timedtext") {
                return {
                    ok: false,
                    code: "REQUESTED_CAPTURE_METHOD_UNAVAILABLE",
                    message: "The requested player timed-text route was unavailable. " +
                        failures.join("; ")
                };
            }

            // Prefer YouTube's own rendered transcript over returning a generic
            // failure. It uses the same authenticated player flow that works in
            // the page even when direct timed-text URLs are proof-token gated.
            const panelCapture = await captureTranscriptFromPanel();
            if (panelCapture.ok) {
                return panelCapture;
            }
            failures.push(panelCapture.message);

            return {
                ok: false,
                code: panelCapture.code || (
                    captionTracks.length ? "CAPTION_FETCH_FAILED" : "NO_CAPTION_TRACKS"
                ),
                message: failures.length
                    ? "Browser caption acquisition failed. " + failures.join("; ")
                    : "The YouTube player did not expose a usable caption source.",
                browser_diagnostic: panelCapture.browser_diagnostic || null
            };
        }
    });

    const mainFrameResult = results?.find((entry) => entry.frameId === 0) || results?.[0];
    if (!mainFrameResult) {
        const error = new Error("Chrome did not return a result for the YouTube page caption-capture script.");
        error.errorCode = "BROWSER_SCRIPT_NOT_EXECUTED";
        throw error;
    }
    if (mainFrameResult.error) {
        throw buildBrowserCaptureError({
            code: "BROWSER_SCRIPT_EXECUTION_FAILED"
        });
    }

    let capture = mainFrameResult.result;
    if (!capture || capture.ok !== true) {
        throw buildBrowserCaptureError(capture);
    }
    if (capture.video_id !== videoId) {
        throw buildBrowserCaptureError({
            code: "BROWSER_VIDEO_ID_MISMATCH"
        });
    }

    if (capture.pending_modern_panel_parse === true) {
        const panelResponse = capture.modern_panel_response;
        const panelContext = capture.modern_panel_parse_context;
        delete capture.modern_panel_response;
        delete capture.modern_panel_parse_context;
        delete capture.pending_modern_panel_parse;
        try {
            const parsedPanel = globalThis.YouTubeAIModernPanelParser
                .parseModernPanelTranscript(panelResponse,panelContext);
            capture.snippets = parsedPanel.snippets;
            capture.browser_diagnostic = {
                ...(capture.browser_diagnostic || {}),
                ...parsedPanel.browser_diagnostic
            };
        } catch (error) {
            const failure = new Error(
                "The modern transcript panel response could not be parsed as a complete timestamped transcript."
            );
            failure.errorCode = error?.errorCode || "TRANSCRIPT_PANEL_PARSE_FAILED";
            failure.browserDiagnostic = {
                ...(capture.browser_diagnostic || {}),
                parser_error_code: error?.errorCode || "TRANSCRIPT_PANEL_PARSE_FAILED",
                parser_error_message: String(error?.message || "Modern panel parsing failed.")
                    .replace(/\s+/g, " ").slice(0, 180),
                ...(error?.browserDiagnostic || {})
            };
            throw failure;
        }
    }

    // The player timed-text body is an ephemeral verification witness only.
    // Remove it from the capture object before any staging/upload path.
    const trackWitness = capture.track_witness || null;
    delete capture.track_witness;

    if (capture.pending_xml_parse === true) {
        // Remove the transient response body before invoking the isolated parser
        // or constructing the staged transcript object.
        const xmlPayload = capture.xml_payload;
        delete capture.xml_payload;
        delete capture.pending_xml_parse;
        capture.snippets = await parseCaptionXmlInIsolatedWorld(
            tabId,
            videoId,
            xmlPayload
        );
    }

    if (!Array.isArray(capture.snippets) || capture.snippets.length === 0) {
        const error = new Error("The browser caption response contained no valid timed segments.");
        error.errorCode = "CAPTION_XML_NO_SEGMENTS";
        throw error;
    }

    if (trackWitness) {
        let witnessSnippets = trackWitness.snippets;
        if (trackWitness.pending_xml_parse === true) {
            const witnessXml = trackWitness.xml_payload;
            delete trackWitness.xml_payload;
            delete trackWitness.pending_xml_parse;
            witnessSnippets = await parseCaptionXmlInIsolatedWorld(
                tabId,
                videoId,
                witnessXml
            );
        }
        const requested = capturePreferences || {};
        const witnessLanguage = String(trackWitness.language_code || "")
            .toLowerCase().split("-", 1)[0];
        const captureLanguage = String(capture.language_code || "")
            .toLowerCase().split("-", 1)[0];
        const responseTrackId = capture.browser_diagnostic?.selected_track_vss_id || null;
        const witnessVideoMatches = trackWitness.video_id === videoId;
        const witnessLanguageMatches = witnessLanguage ===
            String(requested.language || "").toLowerCase();
        const witnessVariantMatches = trackWitness.is_generated === requested.generated;
        const panelLanguageMatches = captureLanguage ===
            String(requested.language || "").toLowerCase();
        const panelVariantMatches = capture.is_generated === requested.generated;
        const witnessTrackIdAvailable = (
            typeof trackWitness.vss_id === "string" &&
            trackWitness.vss_id.length > 0
        );
        const responseTrackMatchesWitness = (
            !responseTrackId || responseTrackId === trackWitness.vss_id
        );
        const witnessMetadataMatches = (
            witnessVideoMatches &&
            witnessLanguageMatches &&
            witnessVariantMatches &&
            panelLanguageMatches &&
            panelVariantMatches &&
            witnessTrackIdAvailable &&
            responseTrackMatchesWitness
        );
        const tokenizeTranscript = (snippets) => (
            snippets.map((item) => String(item?.text || "")
                .normalize("NFKC")
                .toLowerCase()
                .match(/[\p{L}\p{N}]+/gu) || [])
                .flat()
        );
        const panelTokens = tokenizeTranscript(capture.snippets);
        const witnessTokens = tokenizeTranscript(witnessSnippets || []);
        const shingleSize = 5;
        const toShingles = (tokens) => {
            const shingles = [];
            for (let index = 0; index <= tokens.length - shingleSize; index += 1) {
                shingles.push(tokens.slice(index, index + shingleSize).join("\u001f"));
            }
            return shingles;
        };
        const panelShingles = toShingles(panelTokens);
        const witnessShingles = toShingles(witnessTokens);
        const witnessShinglePositions = new Map();
        witnessShingles.forEach((shingle, index) => {
            const positions = witnessShinglePositions.get(shingle) || [];
            positions.push(index);
            witnessShinglePositions.set(shingle, positions);
        });
        // Hunt-Szymanski LCS: process matching positions in descending order so
        // one panel shingle cannot consume multiple witness positions. The cap
        // prevents pathological repeated-text inputs from causing excess work.
        const MAX_SHINGLE_MATCH_PAIRS = 2000000;
        let shingleMatchPairs = 0;
        for (const shingle of panelShingles) {
            shingleMatchPairs += witnessShinglePositions.get(shingle)?.length || 0;
            if (shingleMatchPairs > MAX_SHINGLE_MATCH_PAIRS) break;
        }
        const lcsTails = [];
        let alignmentAvailable = shingleMatchPairs <= MAX_SHINGLE_MATCH_PAIRS &&
            panelShingles.length > 0 &&
            witnessShingles.length > 0;
        if (alignmentAvailable) {
            for (const shingle of panelShingles) {
                const positions = witnessShinglePositions.get(shingle);
                if (!positions) continue;
                for (let matchIndex = positions.length - 1; matchIndex >= 0; matchIndex -= 1) {
                    const position = positions[matchIndex];
                    let low = 0;
                    let high = lcsTails.length;
                    while (low < high) {
                        const middle = Math.floor((low + high) / 2);
                        if (lcsTails[middle] < position) low = middle + 1;
                        else high = middle;
                    }
                    lcsTails[low] = position;
                }
            }
        }
        const matchedOrderedShingleCount = alignmentAvailable ? lcsTails.length : 0;
        const panelShingleCoverage = panelShingles.length
            ? matchedOrderedShingleCount / panelShingles.length
            : 0;
        const witnessShingleCoverage = witnessShingles.length
            ? matchedOrderedShingleCount / witnessShingles.length
            : 0;
        const REQUIRED_ORDERED_SHINGLE_COVERAGE = 0.995;
        const orderedTextAlignmentMatches = (
            alignmentAvailable &&
            panelShingleCoverage >= REQUIRED_ORDERED_SHINGLE_COVERAGE &&
            witnessShingleCoverage >= REQUIRED_ORDERED_SHINGLE_COVERAGE
        );
        const panelFirstStart = Number(capture.snippets[0]?.start);
        const witnessFirstStart = Number(witnessSnippets?.[0]?.start);
        const panelLastStart = Number(capture.snippets[capture.snippets.length - 1]?.start);
        const witnessLastStart = Number(witnessSnippets?.[witnessSnippets.length - 1]?.start);
        const firstTimestampDelta = (
            Number.isFinite(panelFirstStart) && Number.isFinite(witnessFirstStart)
                ? Math.abs(panelFirstStart - witnessFirstStart)
                : Number.POSITIVE_INFINITY
        );
        const terminalTimestampDelta = (
            Number.isFinite(panelLastStart) && Number.isFinite(witnessLastStart)
                ? Math.abs(panelLastStart - witnessLastStart)
                : Number.POSITIVE_INFINITY
        );
        const firstTimestampWithinTolerance = (
            Number.isFinite(firstTimestampDelta) && firstTimestampDelta <= 15
        );
        const terminalTimestampWithinTolerance = (
            Number.isFinite(terminalTimestampDelta) && terminalTimestampDelta <= 15
        );
        const trackValidation = {
            method: "ordered_5gram_lcs_alignment",
            status: (
                witnessMetadataMatches &&
                orderedTextAlignmentMatches &&
                firstTimestampWithinTolerance &&
                terminalTimestampWithinTolerance
            ) ? "passed" : "failed",
            video_id: videoId,
            requested_language: String(requested.language || ""),
            requested_generated: requested.generated,
            requested_track_vss_id: trackWitness.vss_id,
            witness_video_matches: witnessVideoMatches,
            witness_language_matches: witnessLanguageMatches,
            witness_variant_matches: witnessVariantMatches,
            panel_language_matches: panelLanguageMatches,
            panel_variant_matches: panelVariantMatches,
            witness_track_id_available: witnessTrackIdAvailable,
            response_track_matches_witness: responseTrackMatchesWitness,
            exact_normalized_text_matches: (
                panelTokens.length === witnessTokens.length &&
                panelTokens.every((token, index) => token === witnessTokens[index])
            ),
            ordered_text_alignment_matches: orderedTextAlignmentMatches,
            panel_token_count: panelTokens.length,
            witness_token_count: witnessTokens.length,
            panel_shingle_count: panelShingles.length,
            witness_shingle_count: witnessShingles.length,
            matched_ordered_shingle_count: matchedOrderedShingleCount,
            panel_shingle_coverage: panelShingleCoverage,
            witness_shingle_coverage: witnessShingleCoverage,
            required_shingle_coverage: REQUIRED_ORDERED_SHINGLE_COVERAGE,
            shingle_match_pair_count: shingleMatchPairs,
            alignment_available: alignmentAvailable,
            witness_segment_count: Array.isArray(witnessSnippets)
                ? witnessSnippets.length
                : 0,
            panel_segment_count: capture.snippets.length,
            first_timestamp_delta_seconds: Number.isFinite(firstTimestampDelta)
                ? firstTimestampDelta
                : null,
            first_timestamp_within_tolerance: firstTimestampWithinTolerance,
            terminal_timestamp_delta_seconds: Number.isFinite(terminalTimestampDelta)
                ? terminalTimestampDelta
                : null,
            terminal_timestamp_within_tolerance: terminalTimestampWithinTolerance,
            panel_track_identity_source: capture.browser_diagnostic?.track_identity_source ||
                "exact_player_timedtext_content_witness_required",
            panel_track_confirmed_by_dom: capture.browser_diagnostic?.panel_track_confirmed_by_dom === true,
            modern_panel_api_attempt: capture.browser_diagnostic?.panel_api_attempt || null
        };
        if (trackValidation.status !== "passed") {
            const error = new Error(
                "The transcript-panel content could not be independently matched to the exact requested player caption track."
            );
            error.errorCode = "TRANSCRIPT_PANEL_TRACK_MISMATCH";
            error.browserDiagnostic = {
                ...(capture.browser_diagnostic || {}),
                track_validation: trackValidation
            };
            throw error;
        }
        capture.browser_diagnostic = {
            ...(capture.browser_diagnostic || {}),
            track_validation: trackValidation
        };
    }

    // Apply the same indexing limits after either parser has produced segments.
    // The MAIN-world JSON3 path checks these too, but XML reaches this shared
    // boundary only after its isolated-world parse has completed.
    const totalCharacters = capture.snippets.reduce(
        (total, item) => total + String(item?.text || "").length,
        0
    );
    if (capture.snippets.length > 100000 || totalCharacters > 1500000) {
        const error = new Error("This video's caption track is larger than the current indexing limit.");
        error.errorCode = "CAPTION_LIMIT_EXCEEDED";
        throw error;
    }

    return {
        video_id: capture.video_id,
        language: capture.language,
        language_code: capture.language_code,
        is_generated: capture.is_generated,
        snippets: capture.snippets,
        video_metadata: capture.video_metadata || undefined,
        acquisition_method: capture.source || "youtube_player_timedtext"
    };
}


function withBrowserCaptureTimeout(capturePromise) {
    let timeoutId = null;
    const timeoutMs = Number.isFinite(browserCaptureTimeoutMs)
        ? Math.max(1, browserCaptureTimeoutMs)
        : 30_000;
    const timeoutPromise = new Promise((_, reject) => {
        timeoutId = setTimeout(() => {
            const error = new Error("Browser caption capture exceeded its time limit.");
            error.errorCode = "BROWSER_CAPTURE_TIMEOUT";
            reject(error);
        }, timeoutMs);
    });

    return Promise.race([
        Promise.resolve(capturePromise),
        timeoutPromise
    ]).finally(() => {
        if (timeoutId !== null) {
            clearTimeout(timeoutId);
        }
    });
}


async function fetchIndexStatusForPreparation(videoId) {
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), 7000);
    try {
        const response = await fetch(
            INDEX_STATUS_URL + "/" + encodeURIComponent(videoId),
            {
                method: "GET",
                headers: { "Accept": "application/json" },
                signal: controller.signal
            }
        );
        const data = await parseResponse(response);
        if (!response.ok) {
            return null;
        }
        return data;
    } finally {
        clearTimeout(timeoutId);
    }
}


function buildBrowserTranscriptUploadError(timedOut = false, rateLimited = false) {
    const errorCode = timedOut
        ? "BROWSER_TRANSCRIPT_UPLOAD_TIMEOUT"
        : rateLimited
            ? "BROWSER_TRANSCRIPT_UPLOAD_RATE_LIMITED"
            : "BROWSER_TRANSCRIPT_UPLOAD_FAILED";
    const error = new Error(buildBrowserCaptureError({ code: errorCode }).message);
    error.errorCode = errorCode;
    return error;
}


async function postBrowserTranscript(transcript, flightState = null) {
    const controller = new AbortController();
    if (flightState) {
        flightState.requestController = controller;
    }
    const timeoutId = setTimeout(() => controller.abort(), 60000);
    try {
        const response = await fetch(INDEX_BROWSER_TRANSCRIPT_URL, {
            method: "POST",
            headers: {
                "Content-Type": "application/json",
                "Accept": "application/json"
            },
            body: JSON.stringify(transcript),
            signal: controller.signal
        });
        // Do not parse or propagate raw error bodies from rejected uploads.
        if (!response.ok) {
            throw buildBrowserTranscriptUploadError(false, response.status === 429);
        }
        return await parseResponse(response);
    } catch (error) {
        if (
            error?.errorCode === "BROWSER_TRANSCRIPT_UPLOAD_FAILED" ||
            error?.errorCode === "BROWSER_TRANSCRIPT_UPLOAD_TIMEOUT" ||
            error?.errorCode === "BROWSER_TRANSCRIPT_UPLOAD_RATE_LIMITED"
        ) {
            throw error;
        }
        throw buildBrowserTranscriptUploadError(
            error?.name === "AbortError"
        );
    } finally {
        clearTimeout(timeoutId);
        if (flightState?.requestController === controller) {
            flightState.requestController = null;
        }
    }
}


function parseCaptionCapturePreferences(pageUrl) {
    try {
        const url = new URL(pageUrl);
        const language = String(
            url.searchParams.get("ytai_capture_language") || ""
        ).trim().toLowerCase();
        const generatedValue = url.searchParams.get("ytai_capture_generated");
        const acquisitionMethod = String(
            url.searchParams.get("ytai_capture_method") || ""
        ).trim();
        const allowedAcquisitionMethods = new Set([
            "youtube_player_timedtext",
            "youtube_transcript_panel"
        ]);
        if (!language) {
            return {};
        }
        if (!/^[a-z]{2,3}(?:-[a-z0-9]+)*$/i.test(language)) {
            return {};
        }
        if (generatedValue !== "true" && generatedValue !== "false") {
            return {};
        }
        if (acquisitionMethod && !allowedAcquisitionMethods.has(acquisitionMethod)) {
            return {};
        }
        return {
            language: language.split("-", 1)[0],
            generated: generatedValue === "true",
            ...(acquisitionMethod ? { acquisition_method: acquisitionMethod } : {})
        };
    } catch (_error) {
        return {};
    }
}


function normalizeCapturePreferences(value) {
    if (value === undefined || value === null) {
        return { provided: false, valid: true, preferences: {} };
    }
    if (typeof value !== "object" || Array.isArray(value)) {
        return {
            provided: true,
            valid: false,
            error: "The automated caption capture preferences are malformed."
        };
    }

    const language = String(value.language || "").trim().toLowerCase().split("-", 1)[0];
    const generated = value.generated;
    const acquisitionMethod = String(value.acquisition_method || "").trim();
    const allowedMethods = new Set([
        "youtube_player_timedtext",
        "youtube_transcript_panel"
    ]);
    if (!/^[a-z]{2,3}$/i.test(language) || typeof generated !== "boolean") {
        return {
            provided: true,
            valid: false,
            error: "The automated caption request must include a valid language and generated/manual flag."
        };
    }
    if (acquisitionMethod && !allowedMethods.has(acquisitionMethod)) {
        return {
            provided: true,
            valid: false,
            error: "The automated caption request contains an unsupported capture method."
        };
    }
    return {
        provided: true,
        valid: true,
        preferences: {
            language,
            generated,
            ...(acquisitionMethod ? { acquisition_method: acquisitionMethod } : {})
        }
    };
}


function resolveCaptionCapturePreferences(pageUrl, messagePreferences) {
    const explicit = normalizeCapturePreferences(messagePreferences);
    if (!explicit.valid) {
        return explicit;
    }

    let urlHasCaptureMarker = false;
    try {
        const url = new URL(pageUrl);
        urlHasCaptureMarker = [
            "ytai_capture_language",
            "ytai_capture_generated",
            "ytai_capture_method"
        ].some((name) => url.searchParams.has(name));
    } catch (_error) {
        return {
            valid: false,
            error: "The current YouTube page URL could not be read for caption capture."
        };
    }

    const urlPreferences = parseCaptionCapturePreferences(pageUrl);
    if (explicit.provided) {
        if (
            urlPreferences.language &&
            (
                urlPreferences.language !== explicit.preferences.language ||
                urlPreferences.generated !== explicit.preferences.generated ||
                (
                    urlPreferences.acquisition_method &&
                    urlPreferences.acquisition_method !== explicit.preferences.acquisition_method
                )
            )
        ) {
            return {
                valid: false,
                error: "The content-script caption request does not match the current YouTube page URL."
            };
        }
        return { valid: true, preferences: explicit.preferences };
    }

    if (urlPreferences.language) {
        return { valid: true, preferences: urlPreferences };
    }
    if (urlHasCaptureMarker) {
        return {
            valid: false,
            error: "The YouTube URL contains an incomplete automated caption request; server transcript fallback is disabled."
        };
    }
    return { valid: true, preferences: {} };
}


function withExtensionBuildInfo(result) {
    return {
        ...(result && typeof result === "object" ? result : { success: false }),
        extension_version: chrome.runtime.getManifest().version,
        background_build_id: EXTENSION_BACKGROUND_BUILD_ID
    };
}


function dispatchIndexPreparation(videoId, tabId, pageUrl, messagePreferences, sendResponse) {
    const resolved = resolveCaptionCapturePreferences(pageUrl, messagePreferences);
    if (!resolved.valid) {
        sendResponse(withExtensionBuildInfo({
            success: false,
            error_code: "AUTOMATED_CAPTURE_PREFERENCES_INVALID",
            error: buildBrowserCaptureError({
                code: "AUTOMATED_CAPTURE_PREFERENCES_INVALID"
            }).message
        }));
        return;
    }

    if (typeof tabId !== "number") {
        sendResponse(withExtensionBuildInfo({
            success: false,
            error_code: "BROWSER_CAPTURE_FAILED",
            error: "The originating YouTube tab is no longer available. Reopen the video and retry."
        }));
        return;
    }

    const capturePreferences = resolved.preferences || {};
    const flightKey = videoId + ":" + String(tabId) + ":" + JSON.stringify(capturePreferences);
    let pending = indexPreparationFlights.get(flightKey);
    if (!pending) {
        let resolveFlight;
        pending = new Promise((resolve) => {
            resolveFlight = resolve;
        });
        const flightState = {
            tabId,
            cancelled: false,
            requestController: null,
            resolveFlight
        };
        indexPreparationFlights.set(flightKey, pending);
        indexPreparationFlightStates.set(flightKey, flightState);

        void handleIndexPreparation(
            videoId,
            tabId,
            capturePreferences,
            resolveFlight,
            flightState
        ).catch((error) => {
            if (flightState.cancelled) {
                return;
            }
            const safeError = buildBrowserCaptureError({
                code: error?.errorCode
            });
            resolveFlight({
                success: false,
                error_code: safeError.errorCode,
                error: safeError.message
            });
        });

        const clearFlight = () => {
            if (indexPreparationFlights.get(flightKey) === pending) {
                indexPreparationFlights.delete(flightKey);
            }
            if (indexPreparationFlightStates.get(flightKey) === flightState) {
                indexPreparationFlightStates.delete(flightKey);
            }
        };
        pending.then(clearFlight, clearFlight);
    }

    const responseFlightState = indexPreparationFlightStates.get(flightKey);
    pending.then(
        (result) => {
            if (responseFlightState?.cancelled) {
                return;
            }
            sendResponse(withExtensionBuildInfo(result));
        },
        (error) => {
            if (responseFlightState?.cancelled) {
                return;
            }
            const safeError = buildBrowserCaptureError({
                code: error?.errorCode
            });
            sendResponse(withExtensionBuildInfo({
                success: false,
                error_code: safeError.errorCode,
                error: safeError.message
            }));
        }
    );
}


async function handleIndexPreparation(
    videoId,
    tabId,
    capturePreferences,
    sendResponse,
    flightState = null
) {
    const isCancelled = () => flightState?.cancelled === true;
    if (isCancelled()) {
        return;
    }
    // Skip browser acquisition only when the index is already ready.
    // An active server-backed job can still be upgraded to browser captions.
    try {
        const current = await fetchIndexStatusForPreparation(videoId);
        if (isCancelled()) {
            return;
        }
        if (
            !capturePreferences.language &&
            current &&
            (
                (
                current.ready === true ||
                current.state === "ready"
            ) &&
            current.video_metadata_available === true
            )
        ) {
            sendResponse({
                success: true,
                video_id: current.video_id || videoId,
                state: current.state,
                action: current.action,
                ready: current.ready === true,
                error_code: current.error_code || null,
                error_message: current.error_message || null
            });
            return;
        }
    } catch (_error) {
        // Continue to browser capture; a later upload or fallback will report
        // a backend connectivity error if the local service is unavailable.
    }
    if (isCancelled()) {
        return;
    }

    // The browser tab uses the same YouTube session and network path that
    // loaded the video. This is the primary transcript source.
    let browserFailure = null;
    let browserFailureStage = "capture";
    try {
        const transcript = await withBrowserCaptureTimeout(
            fetchBrowserTranscriptFromTab(
                tabId,
                videoId,
                capturePreferences
            )
        );
        if (isCancelled()) {
            return;
        }
        browserFailureStage = "upload";
        const data = await postBrowserTranscript(transcript, flightState);
        if (isCancelled()) {
            return;
        }
        sendResponse({
            success: true,
            video_id: data.video_id || videoId,
            state: data.state || "queued",
            action: data.action || "create",
            ready: data.ready === true,
            error_code: data.error_code || null,
            error_message: data.error_message || null
        });
        return;
    } catch (browserError) {
        if (isCancelled()) {
            return;
        }
        const safeBrowserFailure = buildBrowserCaptureError({
            code: browserError?.errorCode || (
                browserFailureStage === "upload"
                    ? "BROWSER_TRANSCRIPT_UPLOAD_FAILED"
                    : "BROWSER_CAPTURE_FAILED"
            ),
            browser_diagnostic: browserError?.browserDiagnostic || null
        });
        browserFailure = {
            stage: browserFailureStage,
            code: safeBrowserFailure.errorCode,
            message: safeBrowserFailure.message,
            browser_diagnostic: safeBrowserFailure.browserDiagnostic
        };
        console.warn(
            "Browser caption capture was unavailable; falling back to server transcript acquisition:",
            {
                videoId,
                tabId,
                browserErrorCode: browserFailure.code,
                browserErrorMessage: browserFailure.message
            }
        );
    }

    // A bulk-intake request names an exact language and generated/manual
    // variant. Never fall back to the server API, which could silently select
    // a different track and contaminate that corpus slot.
    if (capturePreferences.language) {
        sendResponse({
            success: false,
            video_id: videoId,
            error_code: browserFailure?.code || "BROWSER_CAPTURE_FAILED",
            error: browserFailure?.message ||
                "The requested browser caption track could not be captured.",
            browser_diagnostic: browserFailure || null
        });
        return;
    }

    // Keep the existing transcript API as a fallback when the active player
    // does not expose a usable caption track. A removed tab cancels this request
    // too, preventing an old page from queueing work after its UI is gone.
    if (isCancelled()) {
        return;
    }
    const controller = new AbortController();
    if (flightState) {
        flightState.requestController = controller;
    }
    const timeoutId = setTimeout(
        () => controller.abort(),
        REQUEST_TIMEOUT_MS
    );

    try {
        const response = await fetch(INDEX_URL, {
            method: "POST",
            headers: {
                "Content-Type": "application/json",
                "Accept": "application/json"
            },
            body: JSON.stringify({ video_id: videoId }),
            signal: controller.signal
        });
        if (isCancelled()) {
            return;
        }

        const data = await parseResponse(response);
        if (isCancelled()) {
            return;
        }
        if (!response.ok) {
            const backendMessage = data?.error_message ||
                extractBackendError(data) ||
                ("Index request failed (HTTP " + response.status + ").");
            const error = new Error(backendMessage);
            error.errorCode = data?.error_code || (
                response.status === 429 ? "INDEX_RATE_LIMITED" : "INDEX_REQUEST_FAILED"
            );
            throw error;
        }

        if (!data || typeof data !== "object") {
            throw new Error("The backend returned an invalid index response.");
        }

        sendResponse({
            success: true,
            video_id: data.video_id,
            state: data.state,
            action: data.action,
            ready: data.ready === true,
            error_code: data.error_code || null,
            error_message: data.error_message || null,
            browser_diagnostic: browserFailure
        });
    } catch (error) {
        if (isCancelled()) {
            return;
        }
        const safeIndexError = buildBrowserCaptureError({
            code: error?.name === "AbortError"
                ? "INDEX_REQUEST_TIMEOUT"
                : (error?.errorCode || "INDEX_REQUEST_FAILED")
        });
        const serverErrorMessage = safeIndexError.message;
        const browserDiagnostic = browserFailure
            ? "\n\nBrowser transcript " + browserFailure.stage + " failed (" +
                browserFailure.code + "): " + browserFailure.message
            : "";
        sendResponse({
            success: false,
            error_code: safeIndexError.errorCode,
            error: serverErrorMessage + browserDiagnostic,
            browser_diagnostic: browserFailure
        });
    } finally {
        clearTimeout(timeoutId);
        if (flightState?.requestController === controller) {
            flightState.requestController = null;
        }
    }
}

async function handleIndexStatus(videoId, sendResponse) {
    const controller = new AbortController();
    const timeoutId = setTimeout(
        () => controller.abort(),
        REQUEST_TIMEOUT_MS
    );

    try {
        const response = await fetch(
            `${INDEX_STATUS_URL}/${encodeURIComponent(videoId)}`,
            {
                method: "GET",
                headers: {
                    "Accept": "application/json"
                },
                signal: controller.signal
            }
        );

        const data = await parseResponse(response);

        if (!response.ok) {
            throw new Error(
                extractBackendError(data) ||
                `Index status failed (HTTP ${response.status}).`
            );
        }

        sendResponse({
            success: true,
            video_id: data?.video_id || videoId,
            state: data?.state || "unknown",
            action: data?.action || "unknown",
            ready: data?.ready === true,
            error_code: data?.error_code || null,
            error_message: data?.error_message || null
        });
    } catch (error) {
        const safeStatusError = buildBrowserCaptureError({
            code: error?.name === "AbortError"
                ? "INDEX_STATUS_TIMEOUT"
                : "INDEX_STATUS_FAILED"
        });
        sendResponse({
            success: false,
            error_code: safeStatusError.errorCode,
            error: safeStatusError.message
        });
    } finally {
        clearTimeout(timeoutId);
    }
}

// ============================================================
// 3. HANDLE ANSWER FEEDBACK
// ============================================================

async function handleFeedbackSubmission(feedback, sendResponse) {
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);

    try {
        const response = await fetch(FEEDBACK_URL, {
            method: "POST",
            headers: {
                "Content-Type": "application/json",
                "Accept": "application/json"
            },
            body: JSON.stringify(feedback),
            signal: controller.signal
        });
        const data = await parseResponse(response);

        if (!response.ok) {
            throw new Error(
                extractBackendError(data) ||
                `Feedback submission failed (HTTP ${response.status}).`
            );
        }

        sendResponse({
            success: true,
            feedback_id: typeof data?.feedback_id === "string" ? data.feedback_id : null,
            status: typeof data?.status === "string" ? data.status : "received"
        });
    } catch (error) {
        sendResponse({
            success: false,
            error: error?.name === "AbortError"
                ? "Feedback submission timed out. Please retry."
                : (error instanceof Error && error.message
                    ? error.message
                    : "Unable to submit feedback.")
        });
    } finally {
        clearTimeout(timeoutId);
    }
}


// ============================================================
// 4. HANDLE CHAT REQUEST
// ============================================================


async function handleChatJobStatus(jobId, videoId, sendResponse) {
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);
    try {
        const response = await fetch(
            `${CHAT_JOB_STATUS_URL}/${encodeURIComponent(jobId)}`,
            {
                method: "GET",
                headers: { "Accept": "application/json" },
                signal: controller.signal
            }
        );
        const data = await parseResponse(response);
        if (!response.ok) {
            throw new Error(
                extractBackendError(data) ||
                `Video-summary status returned HTTP ${response.status}.`
            );
        }

        if (data?.status === "completed" && data.result && typeof data.result === "object") {
            sendResponse({
                success: true,
                completed: true,
                video_id: data.video_id || videoId,
                ...data.result
            });
            return;
        }
        if (data?.status === "failed") {
            throw new Error(
                data.error_message ||
                "The whole-video summary job could not be completed."
            );
        }
        if (!["queued", "running"].includes(data?.status)) {
            throw new Error("The backend returned an unknown video-summary job state.");
        }
        sendResponse({
            success: true,
            pending: true,
            job_id: jobId,
            video_id: data.video_id || videoId,
            status: data.status
        });
    } catch (error) {
        sendResponse({
            success: false,
            error: error?.name === "AbortError"
                ? "Checking the video-summary job timed out."
                : (error instanceof Error && error.message
                    ? error.message
                    : "Unable to check video-summary job status.")
        });
    } finally {
        clearTimeout(timeoutId);
    }
}


async function handleChatRequest(
    {
        videoId,
        question,
        history
    },
    sendResponse
) {

    const controller =
        new AbortController();

    const timeoutId =
        setTimeout(
            () => {
                controller.abort();
            },
            CHAT_REQUEST_TIMEOUT_MS
        );

    try {

        const response =
            await fetch(
                BACKEND_URL,
                {
                    method: "POST",

                    headers: {
                        "Content-Type":
                            "application/json",

                        "Accept":
                            "application/json"
                    },

                    body: JSON.stringify({
                        video_id:
                            videoId,

                        question:
                            question,

                        conversation_history:
                            history
                    }),

                    signal:
                        controller.signal
                }
            );

        // ----------------------------------------------------
        // Parse response
        // ----------------------------------------------------

        let data =
            await parseResponse(
                response
            );

        // ----------------------------------------------------
        // Whole-video summary job acceptance
        // ----------------------------------------------------

        if (response.status === 202 && data?.job_id) {
            sendResponse({
                success: true,
                pending: true,
                job_id: normalizeString(data.job_id),
                video_id: typeof data.video_id === "string" ? data.video_id : videoId,
                status: typeof data.status === "string" ? data.status : "queued"
            });
            return;
        }

        // ----------------------------------------------------
        // HTTP error
        // ----------------------------------------------------

        if (!response.ok) {

            throw new Error(
                extractBackendError(data) ||
                `Backend returned status ${response.status}.`
            );
        }

        // ----------------------------------------------------
        // Validate backend response
        // ----------------------------------------------------

        if (
            !data ||
            typeof data !== "object"
        ) {

            throw new Error(
                "The backend returned an invalid response."
            );
        }

        const answer =
            typeof data.answer === "string"
                ? data.answer.trim()
                : "";

        if (!answer) {

            throw new Error(
                "The backend returned an empty answer."
            );
        }

        // ----------------------------------------------------
        // Return complete RAG response
        // ----------------------------------------------------

        sendResponse({

            success:
                true,

            request_id:
                response.headers.get("X-Request-ID") || null,

            answer:
                answer,

            video_id:
                typeof data.video_id === "string"
                    ? data.video_id
                    : videoId,

            sources:
                Array.isArray(data.sources)
                    ? data.sources
                    : [],

            retrieved_chunks:
                normalizeNumber(
                    data.retrieved_chunks
                ),

            source_segments:
                normalizeNumber(
                    data.source_segments
                ),

            model:
                typeof data.model === "string"
                    ? data.model
                    : "",

            retrieval_method:
                typeof data.retrieval_method === "string"
                    ? data.retrieval_method
                    : "",

            retrieval_config:
                data.retrieval_config &&
                typeof data.retrieval_config === "object"
                    ? data.retrieval_config
                    : {}
        });

    } catch (error) {

        console.error(
            "YouTube AI backend request failed:",
            error
        );

        let errorMessage =
            "Unable to contact the backend.";

        if (
            error?.name === "AbortError"
        ) {

            errorMessage =
                "The backend request timed out. Please try again.";

        } else if (
            error instanceof Error &&
            error.message
        ) {

            errorMessage =
                error.message;
        }

        sendResponse({

            success:
                false,

            error:
                errorMessage
        });

    } finally {

        clearTimeout(
            timeoutId
        );
    }
}


// ============================================================
// 4. RESPONSE HELPERS
// ============================================================

async function parseResponse(
    response
) {

    const contentType =
        response.headers.get(
            "content-type"
        ) || "";

    if (
        contentType.includes(
            "application/json"
        )
    ) {

        return response.json();
    }

    const text =
        await response.text();

    if (!text.trim()) {
        return null;
    }

    return {
        detail:
            text.trim()
    };
}


function extractBackendError(
    data
) {

    if (
        !data ||
        typeof data !== "object"
    ) {
        return "";
    }

    if (typeof data.detail === "string") {
        return data.detail;
    }

    if (
        data.detail &&
        typeof data.detail === "object" &&
        typeof data.detail.message === "string"
    ) {
        return data.detail.message;
    }

    if (typeof data.message === "string") {
        return data.message;
    }

    if (typeof data.error === "string") {
        return data.error;
    }

    return "";
}


// ============================================================
// 5. VALIDATION HELPERS
// ============================================================

function normalizeString(
    value
) {

    if (
        typeof value !== "string"
    ) {
        return "";
    }

    return value.trim();
}


const MAX_CONVERSATION_TURN_CHARS = 1000;


function normalizeConversationHistory(
    value
) {
    if (!Array.isArray(value)) {
        return [];
    }

    return value
        .slice(-6)
        .map(
            (turn) => ({
                role:
                    turn?.role === "assistant"
                        ? "assistant"
                        : "user",
                // Match ChatRequest's per-turn 1000-character limit so a
                // long assistant answer cannot make every follow-up fail validation.
                content:
                    normalizeString(
                        turn?.content
                    ).slice(0, MAX_CONVERSATION_TURN_CHARS)
            })
        )
        .filter(
            (turn) => turn.content
        );
}


function normalizeNumber(
    value
) {

    const number =
        Number(value);

    return Number.isFinite(number)
        ? number
        : 0;
}


function isYouTubeUrl(
    value
) {

    if (
        typeof value !== "string" ||
        !value
    ) {
        return false;
    }

    try {

        const url =
            new URL(value);

        return (
            url.protocol === "https:" &&
            (
                url.hostname ===
                    "www.youtube.com" ||
                url.hostname ===
                    "youtube.com"
            )
        );

    } catch {

        return false;
    }
}


function extractVideoIdFromUrl(
    value
) {

    if (
        !isYouTubeUrl(value)
    ) {
        return null;
    }

    try {

        const url =
            new URL(value);

        // Standard watch URL:
        // /watch?v=VIDEO_ID

        const watchVideoId =
            url.searchParams.get("v");

        if (watchVideoId) {

            return watchVideoId;
        }

        // Supported paths:
        // /shorts/VIDEO_ID
        // /embed/VIDEO_ID
        // /live/VIDEO_ID

        const pathParts =
            url.pathname
                .split("/")
                .filter(Boolean);

        if (
            pathParts.length >= 2 &&
            (
                pathParts[0] ===
                    "shorts" ||
                pathParts[0] ===
                    "embed" ||
                pathParts[0] ===
                    "live"
            )
        ) {

            return pathParts[1];
        }

        return null;

    } catch {

        return null;
    }
}