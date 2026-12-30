/**
 * content.js
 *
 * YouTube page integration.
 *
 * Responsibilities:
 * 1. Detect the current YouTube video.
 * 2. Keep the chat closed by default.
 * 3. Open/close the chat panel.
 * 4. Send user questions to the background service worker.
 * 5. Display the RAG answer.
 * 6. Display clickable source timestamps.
 */


// Keep the content script self-contained so Chrome can safely inject a
// fresh instance into a tab whose previous extension context was invalidated.
(() => {
    const CONTENT_SCRIPT_VERSION = (() => {
        try {
            return chrome.runtime.getManifest().version;
        } catch (_error) {
            return "unknown";
        }
    })();
    const CONTENT_SCRIPT_MARKER = "data-youtube-ai-chat-content-version";
    const root = document.documentElement;
    const existingVersion = root?.getAttribute(CONTENT_SCRIPT_MARKER);

    // Manifest injection and lifecycle recovery can race. Do not create two
    // launchers when the current version is already active in this document.
    if (existingVersion === CONTENT_SCRIPT_VERSION) {
        return;
    }

    root?.setAttribute(CONTENT_SCRIPT_MARKER, CONTENT_SCRIPT_VERSION);

    // Replace visible DOM left behind by a content script from an older,
    // invalidated extension context.
    document.getElementById("youtube-ai-chat-launcher")?.remove();
    document.getElementById("youtube-ai-chat")?.remove();

// ============================================================
// STATE
// ============================================================

let sidebar = null;

let launcher = null;

let chatBody = null;

let chatInput = null;

let sendButton = null;

let sourcesContainer = null;

let isRequestInProgress = false;

let activeRequestId = 0;

const MAX_CONVERSATION_HISTORY = 6;
const EARLY_CAPTURE_REQUEST_ATTRIBUTE =
    "data-youtube-ai-chat-early-capture-request";
let captureRequestSource = "not_checked";
let retainedAutomatedCaptureRequest = null;

let conversationHistory = [];

// Keep all evidence segments surfaced during the current video's
// conversation so a later question does not replace earlier timestamps.
let sourceHistory = [];

let lastVideoId = null;

let indexStatus = "unknown";

let indexStatusVideoId = null;

let indexPreparationInProgressFor = null;

let indexPollTimer = null;

let indexPollVideoId = null;

let indexPollAttempts = 0;

const INDEX_POLL_INITIAL_INTERVAL_MS = 3000;

const INDEX_POLL_MAX_INTERVAL_MS = 10000;

const INDEX_POLL_MAX_ATTEMPTS = 60;

let indexPollInFlight = false;

let indexPollGeneration = 0;

let indexAcquisitionDiagnostic = null;

let indexAcquisitionDiagnosticVideoId = null;

// Floating launcher and panel geometry. The launcher remains visible while
// the chat is open so it can always be repositioned.
const LAUNCHER_SIZE = 60;
const VIEWPORT_MARGIN = 12;
const CHAT_PANEL_GAP = 4;
const MIN_USABLE_PANEL_WIDTH = 280;
const MIN_USABLE_PANEL_HEIGHT = 260;
const MAX_CHAT_PANEL_WIDTH = 380;
const MAX_CHAT_PANEL_HEIGHT = 560;
const LAUNCHER_POSITION_KEY = "youtube-ai-chat-position-v1";

let launcherDragState = null;
let suppressLauncherClick = false;
let indexStatusMessage = "";
let sourceNavigationIndex = 0;
let trackedSourceVideo = null;

const EXTENSION_REFRESH_MESSAGE =
    "The extension context is no longer active. Refresh this YouTube page to reconnect.";

const CHATBOT_AVATAR_DATA_URI =
    "data:image/jpeg;base64," +
    [
        "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDABQODxIPDRQSEBIXFRQYHjIhHhwcHj0sLiQySUBMS0dARkVQWnNiUFVtVkVGZIhl",
        "bXd7gYKBTmCNl4x9lnN+gXz/2wBDARUXFx4aHjshITt8U0ZTfHx8fHx8fHx8fHx8fHx8fHx8fHx8fHx8fHx8fHx8fHx8fHx8",
        "fHx8fHx8fHx8fHx8fHz/wAARCACAAIADASIAAhEBAxEB/8QAGwABAAIDAQEAAAAAAAAAAAAAAAQGAQIFAwf/xAA0EAABAwMC",
        "BAMGBQUBAAAAAAABAAIDBAUREiEGEzFBIlFSMmFxkaHRFCRCseEVYnKBwfH/xAAZAQEBAQEBAQAAAAAAAAAAAAAAAQIEAwX/",
        "xAAcEQEBAQEBAQADAAAAAAAAAAAAARECAxITITH/2gAMAwEAAhEDEQA/ALmiIgIiICIoN4uAttC6XYyHwxtPdyDxu18gtng0",
        "macjPLacYHvPZa23iGiuDcaxBMOschAP+j3VIkkfLI6SRxc9xy5x6krycxpOSNwtYmrxW8TUNLMI26p9/E6PBDf9911aeoiq",
        "oWzQPD43DIIXzFdfh66ut9WI5Hfl5Th4P6T2d90w1fERFlRERAREQEREBERAVM4tq+bcWwA+GFn1P8YXhfqitNymjqJJAwOO",
        "hgJDdPYhcgtycrUia2WD0WukhYOcd1UEJHdabnzWdJRX0Ph+rNZaIHuOXtGh3xGy6S+Wsc5hyxzmnzBwrtwrNVz0L3VTnPZq",
        "xE5/Ujvv3CzYO4iIooiIgIiICIiCPV0VPWx6KmJsgHTPUfAqn3+1Q23D6YyObnDg4g4z0wVeFx75StqWGJ2wkYW58j2Kz11e",
        "ZrfHM6uKJzm9wV6RFszi1r2tOM+N2kKQ+x14OBE13vDxhda02n8Cx0sxDpnDGBuGhTr1kn6XnytuVXHPaCd8/BaiTU4Na0kn",
        "YfFdavskvNc+kAcxxzoJwW/wtKCy1DapklQ0MjYdWNWSU/LM3T8XW5iwWaw0RjEtRG6WRpwQ8+HPw+6sTQGgBoAA2AHZRLW3",
        "FID5uJUxXm2yWs9yTqyCIi0yIiICIiAiIgKPWMiMJdM4NDdw4nAC8brc4rbBqf4pHewwHr/CpdbXVFfJzKh5cOzf0t+AT50l",
        "z9rOsO9kqBZ6l09Nofu6M6QfMdlPd7JXF1Pm47+b9TXkgcxrmmVzWsyNRccABFyL1O4vZC0+HGo+8p58/XWL6dfPOrrEIxE3",
        "ladGPDpOy3Xz633Optz8wPyzO8bvZP2V1ttxhuVPzItnDZ7D1aV3Zj56YiIoCIiAiIgIiiVlzo6IfmJ2td6Ru75BByOJ7Y6V",
        "v42LLixuJG/2+YVYLlYK3isuBZR04wdtUv2CrpJJJIAJ32GAtxHXsr884D3FdVzjpO2VyOHngVr4zuHsP0XXuc0NDSOmI8XR",
        "jc9Suf087etjo8/SSZXkXkriXR2KsjHRoVhtz6espWVDG7nYgnOk9wq5dn8y51BHQO0/LZXy87zdp6+k6mRF1AjGO6uHDtpN",
        "DCaiYETyj2fS3y+Kp8Ur4ZWSxkB7DkZGd1YaPi0jDa2DP98X2K9q51qRQ6O50dcPy87XO9J2d8ipiyoiIgKDd7h/TKIz8vmH",
        "UGhucblTlXuMX4oYGeqXPyB+6QcSsv8AX1eQZeUw/pi2+vVczqcnqVgLK2yA4K9F5rZp7KwS7bLybhA89NWD8Dsp/FQJ/Du1",
        "eHxN0+/bdccHByOoU2/VIqH0unoIQ7HvP/il/rSdwuOXRTyl3hL+nlgfyuJI8ySOeeriSpNrq+Tb6+I9XNaW/E7FREiBOAvP",
        "qsuOThYQOhyOoXTo7/cKTAEvNYP0y7/XquYiI+h2i4f1OiE/L5Z1FpbnO4U5V3g2TNBOz0y5+YH2ViWK0KrcZv8AFSR/5O/Y",
        "K0qm8YPzcYWemL9yfsrP6VwFstVkLTLKIiDcHIXnMSXDJztgLIOCkoy3PkqrSEbkr0ccBYjGlg+a1JycqAiIiCwhRBaOC3+K",
        "rj/xd+4VqVN4Ofi5TM9UX7EfdXJZqwVF4ofqvUo9LGj6Z/6r0vnt8frvNWfKTHyACQqAsrCLSNkREBZByC091hYJQHHOw6LC",
        "IgIiIMIiIOvws/Te4h6mOb9M/wDFe188sT+XeaQ+cmPmCF9DWasf/9k="
    ].join("");

// Extension reloads invalidate content scripts already running in YouTube tabs.
// Check the runtime before messaging and handle a synchronous invalidation
// without repeatedly logging an exception or leaving index polling running.
function isExtensionRuntimeAvailable() {
    try {
        return (
            typeof chrome !== "undefined" &&
            Boolean(chrome.runtime && chrome.runtime.id)
        );
    } catch (_error) {
        return false;
    }
}

function sendExtensionMessage(message, callback, onUnavailable) {
    const handleUnavailable = (
        notice = EXTENSION_REFRESH_MESSAGE
    ) => {
        // Best-effort cleanup: after Chrome invalidates an extension context,
        // even UI or timer access can fail in some lifecycle races.
        try {
            clearIndexPolling();
        } catch (_error) {
            // The stale context may no longer own its timers.
        }

        try {
            if (typeof onUnavailable === "function") {
                onUnavailable(notice);
            } else {
                updateHeaderStatus("failed", notice);
            }
        } catch (_error) {
            // Do not let stale-context cleanup throw a second exception.
        }
    };

    if (!isExtensionRuntimeAvailable()) {
        handleUnavailable();
        return false;
    }

    try {
        chrome.runtime.sendMessage(message, (response) => {
            if (!isExtensionRuntimeAvailable()) {
                handleUnavailable();
                return;
            }

            let runtimeError = null;
            try {
                runtimeError = chrome.runtime.lastError || null;
            } catch (_error) {
                handleUnavailable();
                return;
            }

            if (typeof callback === "function") {
                callback(response, runtimeError);
            }
        });
        return true;
    } catch (error) {
        const messageText = String(error && error.message || error);
        const contextInvalidated =
            /extension context invalidated|context invalidated/i.test(messageText);
        const notice = contextInvalidated
            ? EXTENSION_REFRESH_MESSAGE
            : "The extension could not send a message. Reload the extension and refresh this page.";

        handleUnavailable(notice);

        // Never rethrow a synchronous messaging failure into sendMessage(),
        // which otherwise logs a second, misleading uncaught lifecycle error.
        if (!contextInvalidated) {
            console.warn("YouTube AI extension message failed:", messageText);
        }
        return false;
    }
}

// ============================================================
// 1. YOUTUBE VIDEO ID
// ============================================================

function getVideoId() {

    const url = new URL(
        window.location.href
    );


    // Standard watch URL:
    // youtube.com/watch?v=VIDEO_ID

    const watchVideoId =
        url.searchParams.get("v");


    if (watchVideoId) {

        return watchVideoId;
    }


    // Supported path formats:
    //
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
            pathParts[0] === "shorts" ||
            pathParts[0] === "embed" ||
            pathParts[0] === "live"
        )
    ) {

        return pathParts[1];
    }


    return null;
}


// ============================================================
// 2. PAGE VALIDATION
// ============================================================

function isVideoPage() {

    return Boolean(
        getVideoId()
    );
}


// ============================================================
// 3. TIMESTAMP FORMAT
// ============================================================

function formatTimestamp(
    seconds
) {

    const totalSeconds =
        Math.max(
            0,
            Math.floor(
                Number(seconds) || 0
            )
        );


    const hours =
        Math.floor(
            totalSeconds / 3600
        );


    const minutes =
        Math.floor(
            (totalSeconds % 3600) / 60
        );


    const remainingSeconds =
        totalSeconds % 60;


    if (hours > 0) {

        return (
            `${String(hours).padStart(2, "0")}:` +
            `${String(minutes).padStart(2, "0")}:` +
            `${String(remainingSeconds).padStart(2, "0")}`
        );
    }


    return (
        `${String(minutes).padStart(2, "0")}:` +
        `${String(remainingSeconds).padStart(2, "0")}`
    );
}


// ============================================================
// 4. FLOATING LAUNCHER: POSITION, DRAG, AND VIEWPORT SAFETY
// ============================================================

function clampNumber(value, minimum, maximum) {
    return Math.min(Math.max(value, minimum), Math.max(minimum, maximum));
}


function readSavedLauncherPosition() {
    try {
        const raw = window.localStorage.getItem(LAUNCHER_POSITION_KEY);
        if (!raw) {
            return null;
        }

        const saved = JSON.parse(raw);
        if (
            saved &&
            Number.isFinite(saved.left) &&
            Number.isFinite(saved.top)
        ) {
            return saved;
        }
    } catch (error) {
        // Storage can be unavailable in private/restricted browsing contexts.
    }

    return null;
}


function setLauncherPosition(left, top, persist = false) {
    if (!launcher) {
        return;
    }

    const maxLeft = Math.max(
        VIEWPORT_MARGIN,
        window.innerWidth - LAUNCHER_SIZE - VIEWPORT_MARGIN
    );
    const maxTop = Math.max(
        VIEWPORT_MARGIN,
        window.innerHeight - LAUNCHER_SIZE - VIEWPORT_MARGIN
    );

    const position = {
        left: Math.round(clampNumber(left, VIEWPORT_MARGIN, maxLeft)),
        top: Math.round(clampNumber(top, VIEWPORT_MARGIN, maxTop))
    };

    launcher.style.left = position.left + "px";
    launcher.style.top = position.top + "px";
    launcher.style.right = "auto";
    launcher.style.bottom = "auto";

    if (persist) {
        try {
            window.localStorage.setItem(
                LAUNCHER_POSITION_KEY,
                JSON.stringify(position)
            );
        } catch (error) {
            // Position still works for this page even if persistence is blocked.
        }
    }

    if (sidebar && !sidebar.hidden) {
        positionChatPanel();
    }
}


function positionChatPanel() {
    if (!sidebar || sidebar.hidden || !launcher) {
        return;
    }

    const viewportWidth = window.innerWidth;
    const viewportHeight = window.innerHeight;

    // Do not leave a tiny, unusable panel open on genuinely small viewports.
    // Normal edge positions are handled by clamping the panel back on-screen.
    if (
        viewportWidth < MIN_USABLE_PANEL_WIDTH ||
        viewportHeight < MIN_USABLE_PANEL_HEIGHT + 2 * VIEWPORT_MARGIN
    ) {
        closeChat();
        return;
    }

    const panelWidth = Math.min(
        MAX_CHAT_PANEL_WIDTH,
        viewportWidth - 2 * VIEWPORT_MARGIN
    );

    const launcherRect = launcher.getBoundingClientRect();

    // The panel opens above the floating launcher. As the launcher is dragged
    // toward the top edge, the panel progressively shrinks; when it cannot
    // retain a readable minimum height, the panel closes automatically.
    const availableHeight = (
        launcherRect.top - CHAT_PANEL_GAP - VIEWPORT_MARGIN
    );
    const panelHeight = Math.min(
        MAX_CHAT_PANEL_HEIGHT,
        viewportHeight - 2 * VIEWPORT_MARGIN,
        availableHeight
    );

    if (
        panelWidth < MIN_USABLE_PANEL_WIDTH ||
        panelHeight < MIN_USABLE_PANEL_HEIGHT
    ) {
        closeChat();
        return;
    }

    sidebar.style.width = Math.floor(panelWidth) + "px";
    sidebar.style.height = Math.floor(panelHeight) + "px";
    sidebar.style.maxWidth = Math.floor(viewportWidth - 2 * VIEWPORT_MARGIN) + "px";
    sidebar.style.maxHeight = Math.floor(viewportHeight - 2 * VIEWPORT_MARGIN) + "px";
    sidebar.style.minWidth = "0";
    sidebar.style.minHeight = "0";
    sidebar.style.resize = "none";

    const launcherIsOnRight = (
        launcherRect.left + launcherRect.width / 2 >= viewportWidth / 2
    );

    const preferredLeft = launcherIsOnRight
        ? launcherRect.left - CHAT_PANEL_GAP - panelWidth
        : launcherRect.right + CHAT_PANEL_GAP;

    const left = clampNumber(
        preferredLeft,
        VIEWPORT_MARGIN,
        viewportWidth - panelWidth - VIEWPORT_MARGIN
    );

    // The panel's bottom stays above the launcher, while its height is based
    // on the available viewport space. The chat body scrolls independently.
    const top = launcherRect.top - CHAT_PANEL_GAP - panelHeight;

    sidebar.style.left = Math.round(left) + "px";
    sidebar.style.top = Math.round(top) + "px";
    sidebar.style.right = "auto";
    sidebar.style.bottom = "auto";
}


function updateLauncherAccessibility() {
    if (!launcher) {
        return;
    }

    const chatIsOpen = Boolean(sidebar && !sidebar.hidden);
    const label = chatIsOpen
        ? "Close YouTube AI Chat"
        : "Open YouTube AI Chat";

    launcher.title = label;
    launcher.setAttribute("aria-label", label);
    launcher.setAttribute("aria-expanded", String(chatIsOpen));
}


function installLauncherDragging() {
    if (!launcher) {
        return;
    }

    launcher.addEventListener("pointerdown", (event) => {
        if (event.pointerType === "mouse" && event.button !== 0) {
            return;
        }

        const rect = launcher.getBoundingClientRect();
        launcherDragState = {
            pointerId: event.pointerId,
            startX: event.clientX,
            startY: event.clientY,
            originLeft: rect.left,
            originTop: rect.top,
            moved: false
        };

        try {
            launcher.setPointerCapture(event.pointerId);
        } catch (error) {
            // Pointer capture may be unavailable in a restricted WebView.
        }
    });

    launcher.addEventListener("pointermove", (event) => {
        if (
            !launcherDragState ||
            event.pointerId !== launcherDragState.pointerId
        ) {
            return;
        }

        const deltaX = event.clientX - launcherDragState.startX;
        const deltaY = event.clientY - launcherDragState.startY;

        if (!launcherDragState.moved && Math.hypot(deltaX, deltaY) < 5) {
            return;
        }

        launcherDragState.moved = true;
        launcher.classList.add("is-dragging");
        event.preventDefault();

        setLauncherPosition(
            launcherDragState.originLeft + deltaX,
            launcherDragState.originTop + deltaY
        );
    });

    const finishDrag = (event) => {
        if (
            !launcherDragState ||
            event.pointerId !== launcherDragState.pointerId
        ) {
            return;
        }

        const wasDragged = launcherDragState.moved;
        launcherDragState = null;
        launcher.classList.remove("is-dragging");

        if (wasDragged) {
            const rect = launcher.getBoundingClientRect();
            const maxLeft = window.innerWidth - LAUNCHER_SIZE - VIEWPORT_MARGIN;
            const snappedLeft = rect.left + LAUNCHER_SIZE / 2 < window.innerWidth / 2
                ? VIEWPORT_MARGIN
                : maxLeft;

            // Snap horizontally after dragging while preserving the chosen top.
            launcher.classList.add("is-snapping");
            setLauncherPosition(snappedLeft, rect.top, true);
            window.setTimeout(() => {
                if (launcher) {
                    launcher.classList.remove("is-snapping");
                    // Recalculate after the transition so the panel aligns to
                    // the launcher's final position, not an intermediate frame.
                    positionChatPanel();
                }
            }, 220);

            // A drag can generate a synthetic click. Suppress it so moving the
            // icon never accidentally opens or closes the chat.
            suppressLauncherClick = true;
            window.setTimeout(() => {
                suppressLauncherClick = false;
            }, 0);
        }

        try {
            if (launcher.hasPointerCapture(event.pointerId)) {
                launcher.releasePointerCapture(event.pointerId);
            }
        } catch (error) {
            // Pointer capture may already have been released by the browser.
        }
    };

    launcher.addEventListener("pointerup", finishDrag);
    launcher.addEventListener("pointercancel", finishDrag);
}


function createLauncher() {
    if (launcher) {
        return;
    }

    launcher = document.createElement("button");
    launcher.id = "youtube-ai-chat-launcher";
    launcher.type = "button";
    launcher.setAttribute("aria-controls", "youtube-ai-chat");
    launcher.setAttribute("aria-expanded", "false");
    launcher.draggable = false;

    const avatar = document.createElement("img");
    avatar.className = "chatbot-avatar";
    // Keep the launcher icon self-contained. Loading a chrome-extension://
    // image from a YouTube document can be rejected by the page's frame/origin
    // policy even when the asset is declared web-accessible.
    avatar.src = CHATBOT_AVATAR_DATA_URI;
    avatar.alt = "";
    avatar.draggable = false;
    avatar.setAttribute("aria-hidden", "true");
    launcher.appendChild(avatar);

    launcher.addEventListener("click", (event) => {
        if (suppressLauncherClick) {
            event.preventDefault();
            event.stopPropagation();
            suppressLauncherClick = false;
            return;
        }

        toggleChat();
    });

    document.body.appendChild(launcher);
    installLauncherDragging();
    updateLauncherAccessibility();

    const savedPosition = readSavedLauncherPosition();
    setLauncherPosition(
        savedPosition ? savedPosition.left : window.innerWidth - LAUNCHER_SIZE - 20,
        savedPosition ? savedPosition.top : window.innerHeight - LAUNCHER_SIZE - 20
    );

    window.addEventListener("resize", () => {
        if (!launcher) {
            return;
        }

        const rect = launcher.getBoundingClientRect();
        setLauncherPosition(rect.left, rect.top);
        positionChatPanel();
    });
}


// ============================================================
// 5. CREATE SIDEBAR
// ============================================================

function createSidebar() {

    if (sidebar) {
        return;
    }


    sidebar =
        document.createElement("aside");


    sidebar.id =
        "youtube-ai-chat";


    sidebar.setAttribute(
        "aria-label",
        "YouTube AI Chat"
    );


    sidebar.hidden = true;


    sidebar.innerHTML = `

        <div class="chat-header">

            <div class="chat-brand">
                <div class="chat-title">
                    <span class="chat-title-avatar">
                        <img
                            src="${CHATBOT_AVATAR_DATA_URI}"
                            alt=""
                            draggable="false"
                            aria-hidden="true"
                        />
                    </span>
                    <span>YouTube AI</span>
                </div>
                <div
                    id="chat-status"
                    class="chat-status"
                    data-state="unknown"
                    role="status"
                    aria-live="polite"
                    title="Checking video readiness"
                >
                    <span class="chat-status-dot" aria-hidden="true"></span>
                    <span id="chat-status-label">Checking</span>
                </div>
            </div>

            <div class="chat-header-actions">
                <button
                    type="button"
                    id="chat-new"
                    class="chat-new"
                    aria-label="Start a new conversation"
                    title="New conversation"
                >
                    +
                </button>
                <button
                    type="button"
                    id="chat-close"
                    class="chat-close"
                    aria-label="Close chat"
                    title="Close"
                >
                    ×
                </button>
            </div>

        </div>


        <div
            class="chat-body"
            id="chat-body"
        >

            <div class="welcome-message">

    <strong>
        Ask anything about this video.
    </strong>

    <span>
        Answers are generated from the video's transcript.
    </span>

</div>

            <div
                id="index-status"
                class="index-status"
                role="status"
                aria-live="polite"
            >
                Preparing this video...
            </div>

        </div>


        <div
            id="chat-sources"
            class="chat-sources"
            hidden
        ></div>


        <div class="chat-input-area">

            <input
                type="text"
                id="chat-input"
                placeholder="Ask a question..."
                autocomplete="off"
                maxlength="1000"
            />

            <button
                type="button"
                id="chat-send"
            >
                Send
            </button>

        </div>
    `;


    document.body.appendChild(
        sidebar
    );


    chatBody =
        sidebar.querySelector(
            "#chat-body"
        );


    chatInput =
        sidebar.querySelector(
            "#chat-input"
        );


    sendButton =
        sidebar.querySelector(
            "#chat-send"
        );


    sourcesContainer =
        sidebar.querySelector(
            "#chat-sources"
        );


    const closeButton =
        sidebar.querySelector(
            "#chat-close"
        );

    const newConversationButton =
        sidebar.querySelector("#chat-new");

    newConversationButton.addEventListener(
        "click",
        startNewConversation
    );


    // --------------------------------------------------------
    // Close button
    // --------------------------------------------------------

    closeButton.addEventListener(
        "click",
        closeChat
    );


    // --------------------------------------------------------
    // Send button
    // --------------------------------------------------------

    sendButton.addEventListener(
        "click",
        sendMessage
    );


    // --------------------------------------------------------
    // Enter key
    // --------------------------------------------------------

    chatInput.addEventListener(
        "keydown",
        (event) => {

            if (
                event.key === "Enter" &&
                !event.shiftKey
            ) {

                event.preventDefault();

                sendMessage();
            }
        }
    );


    // --------------------------------------------------------
    // Escape closes the chat
    // --------------------------------------------------------

    document.addEventListener(
        "keydown",
        (event) => {

            if (
                event.key === "Escape" &&
                !sidebar.hidden
            ) {

                closeChat();
            }
        }
    );
}


function startNewConversation() {
    if (!sidebar || !chatBody) {
        return;
    }

    // Ignore in-flight responses from the conversation being cleared.
    activeRequestId += 1;
    resetRequestState();

    conversationHistory = [];
    resetSourceHistory();

    if (chatInput) {
        chatInput.value = "";
    }

    chatBody.innerHTML = `
        <div class="welcome-message">
            <strong>Ask anything about this video.</strong>
            <span>Answers are generated from the video's transcript.</span>
        </div>
        <div
            id="index-status"
            class="index-status"
            role="status"
            aria-live="polite"
        ></div>
    `;

    if (lastVideoId && lastVideoId === getVideoId()) {
        updateIndexStatus(lastVideoId, indexStatus, indexStatusMessage);
    }

    if (chatInput) {
        chatInput.focus();
    }
}


// ============================================================
// 6. OPEN CHAT
// ============================================================

function updateHeaderStatus(status, message = "") {
    const statusElement = sidebar?.querySelector("#chat-status");
    const labelElement = sidebar?.querySelector("#chat-status-label");
    if (!statusElement || !labelElement) {
        return;
    }

    const normalizedMessage = String(message || "");
    const hasConnectionFailure = /failed to fetch|network|connect|unreachable|offline/i.test(
        normalizedMessage
    );

    const labels = {
        unknown: "Checking",
        queued: "Queued",
        preparing: "Preparing",
        ready: "Ready",
        failed: hasConnectionFailure ? "Offline" : "Attention"
    };

    labelElement.textContent = labels[status] || labels.unknown;
    statusElement.dataset.state = status || "unknown";
    statusElement.title = normalizedMessage || labels[status] || labels.unknown;
}


function updateIndexStatus(videoId, status, message = "") {
    if (videoId !== getVideoId()) {
        return;
    }

    indexStatusVideoId = videoId;
    indexStatus = status;
    indexStatusMessage = message;

    updateHeaderStatus(status, message);

    const statusElement = sidebar?.querySelector("#index-status");
    if (!statusElement) {
        return;
    }

    const messages = {
        unknown: "Checking video readiness...",
        queued: "Video preparation is queued...",
        preparing: "Preparing this video. This may take a moment...",
        ready: "Video ready — ask anything about it.",
        failed: message || "Could not prepare this video. Reopen the chat to retry."
    };

    const rawMessage = messages[status] || messages.unknown;
    const connectionUnavailable = status === "failed" &&
        /failed to fetch|networkerror|network request failed|could not contact the backend|could not reach the backend/i.test(
            String(rawMessage)
        );

    statusElement.textContent = connectionUnavailable
        ? "Can't reach the local backend. Start FastAPI at 127.0.0.1:8000, then reopen the chat."
        : rawMessage;
    statusElement.dataset.state = status;
}


function clearIndexPolling() {
    indexPollGeneration += 1;
    indexPollInFlight = false;

    if (indexPollTimer) {
        clearTimeout(indexPollTimer);
        indexPollTimer = null;
    }

    indexPollVideoId = null;
    indexPollAttempts = 0;
}


function describeBrowserAcquisitionDiagnostic(diagnostic) {
    if (!diagnostic || typeof diagnostic !== "object") {
        return "";
    }

    const stage = String(diagnostic.stage || "capture");
    const code = String(diagnostic.code || "BROWSER_CAPTURE_FAILED");
    const message = String(diagnostic.message || "No additional browser diagnostic was returned.");

    return "Browser transcript " + stage + " failed (" + code + "): " + message;
}


function scheduleNextIndexPoll(videoId, delayMs, generation) {
    const nextDelay = Math.min(
        Math.ceil(delayMs * 1.5),
        INDEX_POLL_MAX_INTERVAL_MS
    );

    indexPollTimer = setTimeout(() => {
        if (generation !== indexPollGeneration) {
            return;
        }
        pollIndexStatus(videoId, nextDelay);
    }, nextDelay);
}


function pollIndexStatus(
    videoId,
    delayMs = INDEX_POLL_INITIAL_INTERVAL_MS
) {
    if (!videoId || videoId !== getVideoId()) {
        clearIndexPolling();
        return;
    }

    if (indexPollInFlight) {
        return;
    }

    if (indexPollAttempts >= INDEX_POLL_MAX_ATTEMPTS) {
        clearIndexPolling();
        updateIndexStatus(
            videoId,
            "failed",
            "Index preparation is taking longer than expected. Reopen the chat to retry."
        );
        return;
    }

    indexPollVideoId = videoId;
    indexPollAttempts += 1;
    indexPollInFlight = true;
    const generation = indexPollGeneration;

    sendExtensionMessage(
        {
            type: "index_status",
            video_id: videoId
        },
        (response, runtimeError) => {
            if (generation !== indexPollGeneration) {
                return;
            }
            indexPollInFlight = false;

            if (videoId !== getVideoId()) {
                clearIndexPolling();
                return;
            }

            if (runtimeError || !response || response.success !== true) {
                scheduleNextIndexPoll(videoId, delayMs, generation);
                return;
            }

            if (response.ready === true || response.state === "ready") {
                clearIndexPolling();
                indexAcquisitionDiagnostic = null;
                indexAcquisitionDiagnosticVideoId = null;
                updateIndexStatus(videoId, "ready");
                return;
            }

            if (response.state === "failed") {
                clearIndexPolling();
                const browserDiagnostic = indexAcquisitionDiagnosticVideoId === videoId
                    ? describeBrowserAcquisitionDiagnostic(indexAcquisitionDiagnostic)
                    : "";
                const failureCode = /^[A-Z][A-Z0-9_]{0,63}$/.test(
                    String(response.error_code || "")
                ) ? String(response.error_code) : "";
                const failureMessage = [
                    response.error_message ||
                        "Could not prepare this video. Check that captions are available in a supported language, then retry.",
                    failureCode ? "Error code: " + failureCode : "",
                    browserDiagnostic
                ].filter(Boolean).join("\n\n");

                updateIndexStatus(
                    videoId,
                    "failed",
                    failureMessage
                );
                return;
            }

            if (response.state === "queued") {
                updateIndexStatus(videoId, "queued");
            } else {
                updateIndexStatus(videoId, "preparing");
            }

            scheduleNextIndexPoll(videoId, delayMs, generation);
        },
        () => {
            if (generation !== indexPollGeneration) {
                return;
            }
            indexPollInFlight = false;
            clearIndexPolling();
            updateIndexStatus(
                videoId,
                "failed",
                EXTENSION_REFRESH_MESSAGE
            );
        }
    );
}


function getAutomatedCapturePreferences() {
    captureRequestSource = "document_start_bootstrap_missing";
    try {
        const currentVideoId = getVideoId();
        const pageUrl = new URL(window.location.href);
        const parameterNames = [
            "ytai_capture_language",
            "ytai_capture_generated",
            "ytai_capture_method"
        ];
        const hasCurrentUrlParameters = parameterNames.some(
            (name) => pageUrl.searchParams.has(name)
        );

        // Consume the document_start snapshot once. The payload is scoped to
        // the video ID seen before YouTube can rewrite the visible watch URL.
        let earlyRequest = null;
        const earlyRequestRoot = document.documentElement;
        const earlyRequestRaw = earlyRequestRoot?.getAttribute(
            EARLY_CAPTURE_REQUEST_ATTRIBUTE
        );
        if (earlyRequestRaw) {
            earlyRequestRoot.removeAttribute(EARLY_CAPTURE_REQUEST_ATTRIBUTE);
            try {
                earlyRequest = JSON.parse(earlyRequestRaw);
            } catch (_error) {
                earlyRequest = null;
            }
        }

        if (
            retainedAutomatedCaptureRequest &&
            retainedAutomatedCaptureRequest.video_id !== currentVideoId
        ) {
            retainedAutomatedCaptureRequest = null;
        }

        // Prefer live URL parameters for later YouTube SPA navigations. Keep
        // the request in isolated content-script memory so a failed capture
        // can be retried for this same video after the URL is normalized.
        if (hasCurrentUrlParameters) {
            const generatedValue = pageUrl.searchParams.get(
                "ytai_capture_generated"
            );
            const acquisitionMethod = String(
                pageUrl.searchParams.get("ytai_capture_method") || ""
            ).trim();
            const preferences = {
                language: String(
                    pageUrl.searchParams.get("ytai_capture_language") || ""
                ).trim().toLowerCase(),
                generated: generatedValue === "true"
                    ? true
                    : generatedValue === "false"
                        ? false
                        : null,
                ...(acquisitionMethod
                    ? { acquisition_method: acquisitionMethod }
                    : {})
            };
            retainedAutomatedCaptureRequest = {
                video_id: currentVideoId,
                preferences,
                source: "current_url"
            };
            captureRequestSource = "current_url";
            return preferences;
        }

        if (
            earlyRequest &&
            earlyRequest.video_id === currentVideoId &&
            earlyRequest.status === "captured" &&
            earlyRequest.preferences &&
            typeof earlyRequest.preferences === "object"
        ) {
            retainedAutomatedCaptureRequest = {
                video_id: currentVideoId,
                preferences: earlyRequest.preferences,
                source: "document_start_bootstrap"
            };
            captureRequestSource = "document_start_bootstrap";
            return earlyRequest.preferences;
        }

        if (
            retainedAutomatedCaptureRequest &&
            retainedAutomatedCaptureRequest.video_id === currentVideoId
        ) {
            captureRequestSource =
                retainedAutomatedCaptureRequest.source === "document_start_bootstrap"
                    ? "document_start_bootstrap_reused"
                    : "current_url_reused";
            return retainedAutomatedCaptureRequest.preferences;
        }

        if (
            earlyRequest &&
            earlyRequest.video_id === currentVideoId &&
            earlyRequest.status === "no_capture_parameters"
        ) {
            captureRequestSource = "document_start_no_capture_parameters";
            return null;
        }

        if (earlyRequest && earlyRequest.video_id !== currentVideoId) {
            captureRequestSource = "document_start_bootstrap_video_mismatch";
        }
        return null;
    } catch (_error) {
        captureRequestSource = "capture_request_read_failed";
        return null;
    }
}

function hasAutomatedCaptureRequest() {
    return getAutomatedCapturePreferences() !== null;
}


function writeCapturePreparationDiagnostic(value) {
    try {
        root?.setAttribute(
            "data-youtube-ai-chat-capture-preparation",
            JSON.stringify(value)
        );
    } catch (_error) {
        // Diagnostics are best-effort and must not disrupt ordinary indexing.
    }
}


function requestIndexPreparation(videoId) {
    if (!videoId || videoId !== getVideoId()) {
        return;
    }

    const capturePreferences = getAutomatedCapturePreferences();
    const captureRequestSourceForRequest = captureRequestSource;
    const automatedCaptureRequested = capturePreferences !== null;
    const preparationKey = videoId + ":" + JSON.stringify(capturePreferences || {});
    if (
        indexPreparationInProgressFor === preparationKey ||
        (
            !automatedCaptureRequested &&
            indexStatusVideoId === videoId &&
            indexStatus === "ready"
        )
    ) {
        return;
    }

    clearIndexPolling();
    indexAcquisitionDiagnostic = null;
    indexAcquisitionDiagnosticVideoId = videoId;

    indexPreparationInProgressFor = preparationKey;
    writeCapturePreparationDiagnostic({
        video_id: videoId,
        requested_capture: capturePreferences,
        capture_request_source: captureRequestSourceForRequest,
        status: "request_sent"
    });
    updateIndexStatus(videoId, "preparing");

    sendExtensionMessage(
        {
            type: "prepare_index",
            video_id: videoId,
            capture_preferences: capturePreferences
        },
        (response, runtimeError) => {
            if (indexPreparationInProgressFor === preparationKey) {
                indexPreparationInProgressFor = null;
            }

            writeCapturePreparationDiagnostic({
                video_id: videoId,
                requested_capture: capturePreferences,
                capture_request_source: captureRequestSourceForRequest,
                status: runtimeError
                    ? "runtime_error"
                    : response?.success === true
                        ? "accepted"
                        : "failed",
                state: response?.state || null,
                error_code: response?.error_code || null,
                error: response?.error || response?.error_message || null,
                browser_diagnostic: response?.browser_diagnostic || null,
                extension_version: response?.extension_version || null,
                background_build_id: response?.background_build_id || null,
                runtime_error: runtimeError?.message || null
            });

            if (videoId !== getVideoId()) {
                return;
            }

            if (runtimeError) {
                updateIndexStatus(
                    videoId,
                    "failed",
                    "The extension could not contact the backend. Reopen the chat to retry."
                );
                return;
            }

            if (!response || response.success !== true) {
                const browserDiagnostic = describeBrowserAcquisitionDiagnostic(
                    response?.browser_diagnostic
                );
                const failureMessage = [
                    response?.error || "Could not start video preparation. Reopen the chat to retry.",
                    browserDiagnostic
                ].filter(Boolean).join("\n\n");

                updateIndexStatus(
                    videoId,
                    "failed",
                    failureMessage
                );
                return;
            }

            indexAcquisitionDiagnostic = response.browser_diagnostic || null;
            indexAcquisitionDiagnosticVideoId = indexAcquisitionDiagnostic
                ? videoId
                : null;

            if (response.ready === true || response.state === "ready") {
                clearIndexPolling();
                indexAcquisitionDiagnostic = null;
                indexAcquisitionDiagnosticVideoId = null;
                updateIndexStatus(videoId, "ready");
                return;
            }

            if (response.state === "queued") {
                updateIndexStatus(videoId, "queued");
            } else {
                updateIndexStatus(videoId, "preparing");
            }

            pollIndexStatus(videoId);
        },
        () => {
            if (indexPreparationInProgressFor === preparationKey) {
                indexPreparationInProgressFor = null;
            }
            writeCapturePreparationDiagnostic({
                video_id: videoId,
                requested_capture: capturePreferences,
                status: "extension_callback_failed"
            });
            updateIndexStatus(
                videoId,
                "failed",
                EXTENSION_REFRESH_MESSAGE
            );
        }
    );
}

function openChat() {

    if (!isVideoPage()) {

        showTemporaryLauncherMessage(
            "Open a YouTube video first."
        );

        return;
    }


    createSidebar();


    sidebar.hidden = false;
    updateLauncherAccessibility();
    positionChatPanel();


    // Capture the current video ID and retry preparation if needed.
    lastVideoId = getVideoId();

    if (indexStatusVideoId !== lastVideoId || indexStatus === "failed" || indexStatus === "unknown") {
        requestIndexPreparation(lastVideoId);
    } else {
        updateIndexStatus(lastVideoId, indexStatus);
    }

    setTimeout(
        () => {

            if (chatInput) {

                chatInput.focus();
            }

        },
        0
    );
}


// ============================================================
// 7. CLOSE CHAT
// ============================================================

function closeChat() {

    if (!sidebar) {
        return;
    }


    sidebar.hidden = true;

    if (launcher) {
        launcher.hidden = !isVideoPage();
        updateLauncherAccessibility();
    }
}


// ============================================================
// 8. TOGGLE CHAT
// ============================================================

function toggleChat() {

    if (!sidebar) {

        openChat();

        return;
    }


    if (sidebar.hidden) {

        openChat();

    } else {

        closeChat();
    }
}


// ============================================================
// 9. TEMPORARY LAUNCHER MESSAGE
// ============================================================

function showTemporaryLauncherMessage(message) {
    if (!launcher) {
        return;
    }

    launcher.title = message;
    launcher.setAttribute("aria-label", message);
    launcher.classList.add("launcher-warning");

    setTimeout(() => {
        if (launcher) {
            launcher.classList.remove("launcher-warning");
            updateLauncherAccessibility();
        }
    }, 1800);
}


// ============================================================
// 10. APPEND MESSAGE
// ============================================================

function appendMessage(text, type) {

    const message = document.createElement("div");

    message.className =
        `chat-message ${type}`;

    if (type === "assistant") {

        message.innerHTML =
            renderMarkdown(text);

    } else {

        message.textContent = text;
    }

    chatBody.appendChild(message);

    chatBody.scrollTop =
        chatBody.scrollHeight;

    return message;
}


// ============================================================
// 11. CLEAR SOURCES
// ============================================================

function clearSources() {
    if (!sourcesContainer) {
        return;
    }

    sourcesContainer.innerHTML = "";
    sourcesContainer.hidden = true;
}


function resetSourceHistory() {
    sourceHistory = [];
    sourceNavigationIndex = 0;
    clearSources();
}


function mergeSources(sources) {
    if (!Array.isArray(sources)) {
        return;
    }

    sources.forEach((source) => {
        const start = Number(source?.start);
        const endValue = Number(source?.end);
        const end = Number.isFinite(endValue) ? endValue : start;

        if (
            !Number.isFinite(start) ||
            start < 0 ||
            !Number.isFinite(end) ||
            end < start
        ) {
            return;
        }

        const alreadyExists = sourceHistory.some(
            (existing) => existing.start === start && existing.end === end
        );

        if (!alreadyExists) {
            sourceHistory.push({ start, end });
        }
    });

    // Navigate chronologically instead of using retrieval ranking order.
    sourceHistory.sort((first, second) =>
        first.start - second.start || first.end - second.end
    );
    sourceNavigationIndex = Math.min(
        sourceNavigationIndex,
        Math.max(0, sourceHistory.length - 1)
    );
}


function updateSourceNavigationControls() {
    if (!sourcesContainer || sourceHistory.length === 0) {
        return;
    }

    const previousButton = sourcesContainer.querySelector("#source-prev");
    const nextButton = sourcesContainer.querySelector("#source-next");
    const counter = sourcesContainer.querySelector("#source-counter");

    if (previousButton) {
        previousButton.disabled = sourceNavigationIndex <= 0;
    }
    if (nextButton) {
        nextButton.disabled = sourceNavigationIndex >= sourceHistory.length - 1;
    }
    if (counter) {
        counter.textContent = "Source " + (sourceNavigationIndex + 1) +
            " of " + sourceHistory.length;
    }

    sourcesContainer.querySelectorAll(".source-button").forEach((button) => {
        const active = Number(button.dataset.sourceIndex) === sourceNavigationIndex;
        button.dataset.active = String(active);
        button.setAttribute("aria-pressed", String(active));
    });
}


function navigateSource(offset) {
    if (sourceHistory.length === 0) {
        return;
    }

    sourceNavigationIndex = Math.max(
        0,
        Math.min(sourceHistory.length - 1, sourceNavigationIndex + offset)
    );

    const source = sourceHistory[sourceNavigationIndex];
    seekToTimestamp(source.start);
    updateSourceNavigationControls();

    const activeButton = sourcesContainer?.querySelector(
        '.source-button[data-source-index="' + sourceNavigationIndex + '"]'
    );
    activeButton?.scrollIntoView({ behavior: "smooth", block: "nearest" });
}


function updateActiveSourceFromPlayback() {
    const video = trackedSourceVideo;
    if (!video || sourceHistory.length === 0) {
        return;
    }

    const currentTime = Number(video.currentTime) || 0;
    const activeIndex = sourceHistory.findIndex(
        (source) => currentTime >= source.start && currentTime <= source.end
    );

    if (activeIndex >= 0 && activeIndex !== sourceNavigationIndex) {
        sourceNavigationIndex = activeIndex;
        updateSourceNavigationControls();
    }
}


function trackSourcePlayback() {
    const video = document.querySelector("video");
    if (!video || video === trackedSourceVideo) {
        return;
    }

    if (trackedSourceVideo) {
        trackedSourceVideo.removeEventListener(
            "timeupdate",
            updateActiveSourceFromPlayback
        );
    }

    trackedSourceVideo = video;
    trackedSourceVideo.addEventListener(
        "timeupdate",
        updateActiveSourceFromPlayback
    );
}


function renderSources() {
    clearSources();

    if (sourceHistory.length === 0) {
        return;
    }

    const sourcesToggle = document.createElement("button");
    sourcesToggle.type = "button";
    sourcesToggle.className = "sources-toggle";
    sourcesToggle.textContent = "Video sources · " + sourceHistory.length;
    sourcesToggle.setAttribute("aria-expanded", "false");
    sourcesToggle.setAttribute("aria-controls", "chat-sources-list");

    const navigation = document.createElement("div");
    navigation.className = "sources-navigation";
    navigation.hidden = true;

    const previousButton = document.createElement("button");
    previousButton.type = "button";
    previousButton.id = "source-prev";
    previousButton.className = "source-nav-button";
    previousButton.textContent = "Previous";
    previousButton.addEventListener("click", () => navigateSource(-1));

    const counter = document.createElement("span");
    counter.id = "source-counter";
    counter.className = "source-counter";
    counter.setAttribute("aria-live", "polite");

    const nextButton = document.createElement("button");
    nextButton.type = "button";
    nextButton.id = "source-next";
    nextButton.className = "source-nav-button";
    nextButton.textContent = "Next";
    nextButton.addEventListener("click", () => navigateSource(1));

    navigation.append(previousButton, counter, nextButton);

    const list = document.createElement("div");
    list.id = "chat-sources-list";
    list.className = "sources-list";
    list.hidden = true;

    sourceHistory.forEach((source, index) => {
        const sourceButton = document.createElement("button");
        sourceButton.type = "button";
        sourceButton.className = "source-button";
        sourceButton.dataset.sourceIndex = String(index);

        const sourceId = index + 1;
        const start = Number(source.start) || 0;
        const endValue = Number(source.end);
        const end = Number.isFinite(endValue) ? endValue : start;

        sourceButton.textContent =
            "▶  Source " + sourceId + " · " +
            formatTimestamp(start) + " → " + formatTimestamp(end);
        sourceButton.title = "Jump to this transcript segment";
        sourceButton.setAttribute(
            "aria-label",
            "Jump to source " + sourceId + ", " +
            formatTimestamp(start) + " to " + formatTimestamp(end)
        );
        sourceButton.setAttribute("aria-pressed", "false");

        sourceButton.addEventListener("click", () => {
            sourceNavigationIndex = index;
            seekToTimestamp(start);
            updateSourceNavigationControls();
        });

        list.appendChild(sourceButton);
    });

    sourcesToggle.addEventListener("click", () => {
        const expanded = sourcesToggle.getAttribute("aria-expanded") !== "true";
        sourcesToggle.setAttribute(
                "aria-expanded",
                String(expanded)
            );
        navigation.hidden = !expanded;
        list.hidden = !expanded;

        if (expanded) {
            trackSourcePlayback();
            updateSourceNavigationControls();
        }
    });

    sourcesContainer.append(sourcesToggle, navigation, list);
    sourcesContainer.hidden = false;
    updateSourceNavigationControls();
}


// ============================================================
// 13. SEEK YOUTUBE VIDEO
// ============================================================

function seekToTimestamp(
    seconds
) {

    const video =
        document.querySelector(
            "video"
        );


    if (!video) {

        appendMessage(
            "YouTube's video player could not be found.",
            "system"
        );

        return;
    }


    const timestamp =
        Number(seconds);


    if (
        !Number.isFinite(timestamp) ||
        timestamp < 0
    ) {

        return;
    }


    video.currentTime =
        timestamp;


    video.scrollIntoView({
        behavior: "smooth",
        block: "center"
    });
}


// new code adding.
function escapeHtml(text) {
    const div = document.createElement("div");
    div.textContent = text;
    return div.innerHTML;
}


function renderMarkdown(text) {
    // Normalize common provider artifacts before parsing Markdown. Do not decode
    // arbitrary HTML: the text is escaped below before any formatting is added.
    const normalizedText = String(text ?? "")
        .replace(/\r\n?/g, "\n")
        .replace(/&#x20;|&#32;/gi, " ")
        .replace(/^[ \t]*\\[ \t]*$/gm, "")
        .replace(/^[ \t]*[-*][ \t]*\\?[ \t]*$/gm, "")
        // Models sometimes insert blank lines between bullets, which should not
        // create vertical gaps inside a single list.
        .replace(/\n[ \t]*\n(?=[ \t]*[-*]\s+)/g, "\n")
        .replace(/\n{3,}/g, "\n\n");

    let html = escapeHtml(normalizedText);

    // Convert escaped Markdown characters back first.
    html = html.replace(/\\\\([*_\x60])/g, "$1");

    // Remove empty Markdown bullet lines.
    html = html.replace(/^[ \t]*[-*][ \t]*$/gm, "");

    // Bold: **text**
    html = html.replace(
        /\*\*(.+?)\*\*/gs,
        "<strong>$1</strong>"
    );

    // Italic: *text*
    html = html.replace(
        /(^|[^\*])\*([^*\n]+)\*(?!\*)/g,
        "$1<em>$2</em>"
    );

    // Inline code: `code`
    html = html.replace(
        /`([^`]+)`/g,
        "<code>$1</code>"
    );

    // Bullet points
    html = html.replace(
        /^[ \t]*[-*][ \t]+(.+)$/gm,
        "<li>$1</li>"
    );

    // Group consecutive list items.
    html = html.replace(
        /(<li>.*?<\/li>(?:\s*<li>.*?<\/li>)*)/gs,
        "<ul>$1</ul>"
    );

    // Convert newlines to line breaks, then remove those introduced between
    // list elements. Each list item should occupy only its natural line height.
    html = html.replace(/\n/g, "<br>");
    html = html.replace(/<\/li>(?:<br\s*\/?>(?:\s*)?)+<li>/g, "</li><li>");
    html = html.replace(/<ul>(?:<br\s*\/?>(?:\s*)?)+/g, "<ul>");
    html = html.replace(/(?:<br\s*\/?>(?:\s*)?)+<\/ul>/g, "</ul>");

    return html;
}

// ============================================================
// ============================================================
// ANSWER FEEDBACK
// ============================================================

function createFeedbackAnswerId() {
    try {
        if (window.crypto && typeof window.crypto.randomUUID === "function") {
            return window.crypto.randomUUID();
        }
    } catch (_error) {
        // Use the bounded local fallback below when randomUUID is unavailable.
    }
    return "answer-" + Date.now().toString(36) + "-" +
        Math.random().toString(36).slice(2, 14);
}


function buildFeedbackConversationHistory(messages) {
    const recentMessages = Array.isArray(messages) ? messages.slice(-6) : [];
    let remainingCharacters = 4000;
    const boundedMessages = [];

    for (let index = recentMessages.length - 1; index >= 0; index -= 1) {
        if (remainingCharacters <= 0) {
            break;
        }
        const message = recentMessages[index] || {};
        const rawContent = typeof message.content === "string"
            ? message.content.trim()
            : "";
        const content = rawContent.slice(-Math.min(1000, remainingCharacters));
        if (!content) {
            continue;
        }
        boundedMessages.unshift({
            role: message.role === "assistant" ? "assistant" : "user",
            content
        });
        remainingCharacters -= content.length;
    }

    return boundedMessages;
}


function renderAnswerFeedback(aiMessage, context) {
    const card = document.createElement("section");
    card.className = "answer-feedback";
    card.setAttribute("aria-label", "Answer feedback");

    const prompt = document.createElement("div");
    prompt.className = "answer-feedback-prompt";
    prompt.textContent = "Was this answer helpful?";

    const disclosure = document.createElement("div");
    disclosure.className = "answer-feedback-disclosure";
    disclosure.textContent =
        "Your rating, video ID and technical details are recorded. Sharing the question, answer, recent chat context and source times is optional.";

    const actions = document.createElement("div");
    actions.className = "answer-feedback-actions";

    const yesButton = document.createElement("button");
    yesButton.type = "button";
    yesButton.className = "answer-feedback-button";
    yesButton.textContent = "Yes";
    yesButton.setAttribute("aria-label", "This answer was helpful");

    const noButton = document.createElement("button");
    noButton.type = "button";
    noButton.className = "answer-feedback-button";
    noButton.textContent = "No";
    noButton.setAttribute("aria-label", "This answer was not helpful");

    const status = document.createElement("div");
    status.className = "answer-feedback-status";
    status.setAttribute("role", "status");
    status.setAttribute("aria-live", "polite");

    actions.appendChild(yesButton);
    actions.appendChild(noButton);
    card.appendChild(prompt);
    card.appendChild(disclosure);
    card.appendChild(actions);
    card.appendChild(status);

    let submitted = false;
    let detailsForm = null;
    let contextConsentInput = null;
    let aiConsentInput = null;

    function setBusy(busy) {
        yesButton.disabled = busy || Boolean(detailsForm);
        noButton.disabled = busy || Boolean(detailsForm);
        if (detailsForm) {
            detailsForm.querySelectorAll("button, select, textarea, input").forEach((element) => {
                element.disabled = busy;
            });
        }
        if (aiConsentInput && contextConsentInput) {
            aiConsentInput.disabled = busy || !contextConsentInput.checked;
        }
    }

    function submitFeedback(helpful, reason, comment, shareContext, allowAiAssessment, submitButton) {
        if (submitted) {
            return;
        }

        setBusy(true);
        if (submitButton) {
            submitButton.disabled = true;
            submitButton.textContent = "Sending...";
        }
        status.textContent = "Sending feedback...";
        status.dataset.state = "pending";

        const payload = {
            answer_id: context.answerId,
            video_id: context.videoId,
            helpful,
            reason,
            comment: comment || null,
            share_context: shareContext,
            allow_ai_assessment: Boolean(shareContext && allowAiAssessment),
            request_id: context.requestId || null,
            model: context.model || null,
            retrieval_method: context.retrievalMethod || null,
            retrieval_config: context.retrievalConfig || {}
        };

        if (shareContext) {
            payload.question = context.question;
            payload.answer = context.answer;
            payload.conversation_history = context.conversationHistory || [];
            payload.sources = context.sources;
        }

        const payloadBytes = new TextEncoder().encode(JSON.stringify(payload)).length;
        if (payloadBytes > 14000) {
            setBusy(false);
            if (submitButton) {
                submitButton.disabled = false;
                submitButton.textContent = "Submit feedback";
            }
            status.textContent =
                "The shared context is too large to send. Uncheck the sharing option and submit the report without the question and answer.";
            status.dataset.state = "error";
            return;
        }

        sendExtensionMessage(
            { type: "feedback", feedback: payload },
            (response, runtimeError) => {
                if (runtimeError || !response || response.success !== true) {
                    setBusy(false);
                    if (submitButton) {
                        submitButton.textContent = "Submit feedback";
                    }
                    status.textContent = response?.error ||
                        "We could not send your feedback. Please try again.";
                    status.dataset.state = "error";
                    return;
                }

                submitted = true;
                card.classList.add("answer-feedback-submitted");
                actions.hidden = true;
                if (detailsForm) {
                    detailsForm.hidden = true;
                }
                status.textContent = "Thank you. Your feedback was received.";
                status.dataset.state = "success";
            },
            (notice) => {
                setBusy(false);
                if (submitButton) {
                    submitButton.textContent = "Submit feedback";
                }
                status.textContent = notice ||
                    "We could not send your feedback. Please try again.";
                status.dataset.state = "error";
            }
        );
    }

    yesButton.addEventListener("click", () => {
        submitFeedback(true, null, null, false, false, yesButton);
    });

    noButton.addEventListener("click", () => {
        if (detailsForm || submitted) {
            return;
        }

        detailsForm = document.createElement("form");
        detailsForm.className = "answer-feedback-details";

        const reasonLabel = document.createElement("label");
        reasonLabel.className = "answer-feedback-label";
        reasonLabel.textContent = "What went wrong?";

        const reasonSelect = document.createElement("select");
        reasonSelect.className = "answer-feedback-select";
        reasonSelect.required = true;
        reasonSelect.required = true;

        const placeholderOption = document.createElement("option");
        placeholderOption.value = "";
        placeholderOption.textContent = "Select a reason";
        placeholderOption.disabled = true;
        placeholderOption.selected = true;
        reasonSelect.appendChild(placeholderOption);

        const reasons = [
            ["answer_incorrect_or_incomplete", "The answer was incorrect or incomplete"],
            ["question_or_context_misunderstood", "The question or context was misunderstood"],
            ["transcript_missing_or_inaccurate", "The transcript may be missing or inaccurate"],
            ["source_or_timestamp_issue", "A source or timestamp was wrong"],
            ["language_or_translation_issue", "There was a language or translation issue"],
            ["other", "Something else"]
        ];
        reasons.forEach(([value, label]) => {
            const option = document.createElement("option");
            option.value = value;
            option.textContent = label;
            reasonSelect.appendChild(option);
        });
        reasonLabel.appendChild(reasonSelect);

        const commentLabel = document.createElement("label");
        commentLabel.className = "answer-feedback-label";
        commentLabel.textContent = "Anything else? (optional)";

        const commentPrivacy = document.createElement("span");
        commentPrivacy.className = "answer-feedback-comment-note";
        commentPrivacy.textContent =
            "Your comment is submitted with this report. Please do not include sensitive personal information.";
        commentLabel.appendChild(commentPrivacy);

        const commentInput = document.createElement("textarea");
        commentInput.className = "answer-feedback-comment";
        commentInput.rows = 2;
        commentInput.maxLength = 1000;
        commentInput.placeholder = "Tell us what seemed wrong...";
        commentLabel.appendChild(commentInput);

        const consentLabel = document.createElement("label");
        consentLabel.className = "answer-feedback-consent";
        const consent = document.createElement("input");
        consent.type = "checkbox";
        contextConsentInput = consent;
        consent.checked = false;
        const consentText = document.createElement("span");
        consentText.textContent =
            "Share this question, answer, recent chat context and source timestamps so we can review the report.";
        consentLabel.appendChild(consent);
        consentLabel.appendChild(consentText);

        const aiConsentLabel = document.createElement("label");
        aiConsentLabel.className = "answer-feedback-consent";
        const aiConsent = document.createElement("input");
        aiConsent.type = "checkbox";
        aiConsentInput = aiConsent;
        aiConsent.checked = false;
        aiConsent.disabled = true;
        const aiConsentText = document.createElement("span");
        aiConsentText.textContent =
            "Allow the configured AI provider to check answer-claim support using the shared question, recent chat context and cited transcript passages.";
        aiConsentLabel.appendChild(aiConsent);
        aiConsentLabel.appendChild(aiConsentText);

        consent.addEventListener("change", () => {
            aiConsent.disabled = !consent.checked;
            if (!consent.checked) {
                aiConsent.checked = false;
            }
        });

        const submitButton = document.createElement("button");
        submitButton.type = "submit";
        submitButton.className = "answer-feedback-submit";
        submitButton.textContent = "Submit feedback";

        detailsForm.appendChild(reasonLabel);
        detailsForm.appendChild(commentLabel);
        detailsForm.appendChild(consentLabel);
        detailsForm.appendChild(aiConsentLabel);
        detailsForm.appendChild(submitButton);
        detailsForm.addEventListener("submit", (event) => {
            event.preventDefault();
            submitFeedback(
                false,
                reasonSelect.value,
                commentInput.value.trim(),
                consent.checked,
                aiConsent.checked,
                submitButton
            );
        });

        card.appendChild(detailsForm);
        noButton.disabled = true;
        status.textContent = "Choose a reason. Sharing the question and answer is optional.";
        status.dataset.state = "idle";
    });

    aiMessage.insertAdjacentElement("afterend", card);
    return card;
}


// REQUEST STATE RESET
// ============================================================

function resetRequestState() {
    isRequestInProgress = false;

    if (sendButton) {
        sendButton.disabled = false;
        sendButton.textContent = "Send";
    }

    if (chatInput) {
        chatInput.disabled = false;
    }
}

// ============================================================
// 14. SEND MESSAGE
// ============================================================

function sendMessage() {
    if (isRequestInProgress || !chatInput) {
        return;
    }

    const question = chatInput.value.trim();

    if (!question) {
        return;
    }

    const conversationalGreetings = new Set([
        "hi",
        "hello",
        "hey",
        "good morning",
        "good afternoon",
        "good evening",
        "thanks",
        "thank you"
    ]);

    const normalizedQuestion = question
        .toLowerCase()
        .trim()
        .replace(/[.!?]+$/, "");

    // Keep simple conversation local.
    if (conversationalGreetings.has(normalizedQuestion)) {
        appendMessage(question, "user");
        chatInput.value = "";

        appendMessage(
            "Hi! Ask me anything about this video.",
            "assistant"
        );

        return;
    }

    const videoId = getVideoId();

    if (!videoId) {
        appendMessage(
            "Please open a YouTube video before asking a question.",
            "system"
        );
        return;
    }

    appendMessage(question, "user");
    chatInput.value = "";

    const aiMessage = appendMessage(
        "Thinking...",
        "assistant"
    );

    if (!aiMessage) {
        return;
    }

    isRequestInProgress = true;

    if (sendButton) {
        sendButton.disabled = true;
        sendButton.textContent = "...";
    }

    chatInput.disabled = true;

    const requestedVideoId = videoId;

    // Give this request a unique ID.
    // This prevents late responses from older requests
    // from modifying the current chat state.
    const requestId = ++activeRequestId;

    const handleChatResponse = (response, runtimeError) => {

                if (runtimeError) {
                    if (requestId === activeRequestId) {
                        resetRequestState();

                        aiMessage.textContent =
                            "The extension could not contact its background service.";
                        updateHeaderStatus(
                            "failed",
                            "The extension could not contact its background service."
                        );
                    }

                    console.error(
                        "YouTube AI background error:",
                        runtimeError.message
                    );

                    return;
                }

                // Ignore responses belonging to an old request
                // or a previous YouTube video.
                if (
                    requestId !== activeRequestId ||
                    requestedVideoId !== getVideoId()
                ) {
                    return;
                }

                resetRequestState();

                if (!response || !response.success) {
                    const errorMessage = response?.error ||
                        "The backend could not process the request.";
                    aiMessage.textContent = errorMessage;

                    if (/failed to fetch|network|connect|unreachable/i.test(errorMessage)) {
                        updateHeaderStatus("failed", errorMessage);
                    } else {
                        updateHeaderStatus("failed", "The last question could not be completed.");
                    }

                    return;
                }

                updateHeaderStatus("ready", "Connected and ready to answer.");
                const answer =
                    typeof response.answer === "string"
                        ? response.answer.trim()
                        : "";
                const previousConversationHistory =
                    conversationHistory.slice(-MAX_CONVERSATION_HISTORY);

                aiMessage.innerHTML = renderMarkdown(
                    answer || "No answer was returned."
                );

                if (answer) {
                    conversationHistory.push(
                        {
                            role: "user",
                            content: question
                        },
                        {
                            role: "assistant",
                            content: answer
                        }
                    );

                    conversationHistory =
                        conversationHistory.slice(
                            -MAX_CONVERSATION_HISTORY
                        );
                }

                mergeSources(
                    response.sources || []
                );

                renderSources();

                if (answer) {
                    const feedbackSources = (Array.isArray(response.sources) ? response.sources : [])
                        .slice(0, 16)
                        .map((source) => ({
                            source_id: Number(source?.source_id),
                            chunk_ids: Array.isArray(source?.chunk_ids)
                                ? source.chunk_ids
                                    .filter((chunkId) => Number.isInteger(chunkId) && chunkId >= 0)
                                    .slice(0, 16)
                                : [],
                            video_id: typeof source?.video_id === "string"
                                ? source.video_id
                                : requestedVideoId,
                            start: Number(source?.start),
                            end: Number(source?.end)
                        }))
                        .filter((source) =>
                            Number.isInteger(source.source_id) &&
                            source.source_id >= 0 &&
                            source.video_id === requestedVideoId &&
                            Number.isFinite(source.start) &&
                            source.start >= 0 &&
                            Number.isFinite(source.end) &&
                            source.end >= source.start
                        );

                    renderAnswerFeedback(aiMessage, {
                        answerId: createFeedbackAnswerId(),
                        videoId: requestedVideoId,
                        question,
                        answer,
                        conversationHistory: buildFeedbackConversationHistory(
                            previousConversationHistory
                        ),
                        sources: feedbackSources,
                        requestId: response.request_id || null,
                        model: response.model || null,
                        retrievalMethod: response.retrieval_method || null,
                        retrievalConfig: response.retrieval_config || {}
                    });
                }

                if (chatBody) {
                    chatBody.scrollTop =
                        chatBody.scrollHeight;
                }
    };

    const handleChatJobUnavailable = (notice) => {
                if (requestId !== activeRequestId) {
                    return;
                }

                resetRequestState();
                aiMessage.textContent = notice;
                updateHeaderStatus("failed", notice);

                // A stale content script cannot reattach itself to the new
                // extension runtime. Require a full YouTube page refresh.
                if (chatInput) {
                    chatInput.disabled = true;
                }
                if (sendButton) {
                    sendButton.disabled = true;
                }
            };

    const pollChatJob = (jobId, delayMs = 5000) => {
        if (
            requestId !== activeRequestId ||
            requestedVideoId !== getVideoId()
        ) {
            return;
        }

        aiMessage.textContent = "Preparing a chronological summary from the full transcript...";
        updateHeaderStatus("ready", "The full-video summary is being prepared.");

        setTimeout(() => {
            if (
                requestId !== activeRequestId ||
                requestedVideoId !== getVideoId()
            ) {
                return;
            }

            sendExtensionMessage(
                {
                    type: "chat_job_status",
                    video_id: requestedVideoId,
                    job_id: jobId
                },
                (statusResponse, runtimeError) => {
                    if (
                        requestId !== activeRequestId ||
                        requestedVideoId !== getVideoId()
                    ) {
                        return;
                    }

                    if (statusResponse?.success && statusResponse.pending) {
                        aiMessage.textContent = statusResponse.status === "running"
                            ? "Reading and verifying the full video chronologically..."
                            : "Your video summary is queued and will start automatically...";
                        pollChatJob(
                            jobId,
                            Math.min(10000, Math.ceil(delayMs * 1.4))
                        );
                        return;
                    }

                    handleChatResponse(statusResponse, runtimeError);
                },
                handleChatJobUnavailable
            );
        }, delayMs);
    };

    try {
        sendExtensionMessage(
            {
                type: "chat",
                video_id: requestedVideoId,
                question,
                history: conversationHistory.slice(
                    -MAX_CONVERSATION_HISTORY
                )
            },
            (response, runtimeError) => {
                if (
                    response?.success === true &&
                    response.pending === true &&
                    typeof response.job_id === "string" &&
                    response.job_id
                ) {
                    pollChatJob(response.job_id);
                    return;
                }

                handleChatResponse(response, runtimeError);
            },
            handleChatJobUnavailable
        );
    } catch (error) {
        if (requestId === activeRequestId) {
            resetRequestState();

            aiMessage.textContent =
                "The extension could not send the request.";
            updateHeaderStatus("failed", "The extension could not send the request.");
        }

        console.error(
            "chrome.runtime.sendMessage failed:",
            error
        );
    }
}

// ============================================================
// 15. HANDLE YOUTUBE SPA NAVIGATION
// ============================================================

function isAutomatedInspectionOnly() {
    try {
        return new URL(window.location.href).searchParams.get("ytai_capture_inspect") === "1";
    } catch (_error) {
        return false;
    }
}


function handleVideoNavigation() {
    const currentVideoId = getVideoId();

    if (currentVideoId !== lastVideoId) {
        clearIndexPolling();

        lastVideoId = currentVideoId;

        // Invalidate responses from the previous video.
        activeRequestId += 1;

        resetRequestState();

        if (chatInput) {
            chatInput.value = "";
        }

        conversationHistory = [];

        resetSourceHistory();

        if (currentVideoId) {
            createLauncher();
            // YouTube can emit SPA navigation events while opening an inspection
            // URL. Do not start the normal index flow until the exact-track URL
            // is opened by the intake driver.
            if (!isAutomatedInspectionOnly()) {
                requestIndexPreparation(currentVideoId);
            }

            if (chatBody) {
                chatBody.innerHTML = `
                    <div class="welcome-message">
                        <strong>
                            Ask anything about this video.
                        </strong>

                        <br>

                        <span>
                            Answers are generated from the video's transcript.
                        </span>
                    </div>
                `;
            }
        } else {
            closeChat();

            if (launcher) {
                launcher.hidden = true;
            }
        }
    }

    if (!currentVideoId) {
        closeChat();

        if (launcher) {
            launcher.hidden = true;
        }

        return;
    }

    if (launcher) {
        // Keep the launcher visible even while the chat is open so it remains
        // draggable and can always be used to close the panel.
        launcher.hidden = false;
        updateLauncherAccessibility();

        if (sidebar && !sidebar.hidden) {
            positionChatPanel();
        }
    }
}


// ============================================================
// 16. RECEIVE MESSAGES FROM SERVICE WORKER
// ============================================================

chrome.runtime.onMessage.addListener(
    (message, _sender, sendResponse) => {
        if (!message) {
            return;
        }

        if (message.type === "extension_ping") {
            sendResponse({
                success: true,
                version: CONTENT_SCRIPT_VERSION
            });
            return;
        }

        if (message.type !== "toggle_chat") {
            return;
        }

        toggleChat();
    }
);


// ============================================================
// 17. INITIALIZE
// ============================================================

function initialize() {

    if (!isVideoPage()) {
        return;
    }


    lastVideoId = getVideoId();

    createLauncher();

    // The bulk-intake driver first inspects public player metadata without
    // creating an index. It navigates again without this flag only after the
    // candidate has passed language, track, domain and basic video checks.
    const automatedInspectionOnly = isAutomatedInspectionOnly();

    if (!automatedInspectionOnly) {
        // Prepare the transcript/index while keeping the chat closed.
        requestIndexPreparation(lastVideoId);
    }
}


// ============================================================
// YOUTUBE SPA NAVIGATION EVENTS
// ============================================================

document.addEventListener(
    "yt-navigate-finish",
    () => {

        handleVideoNavigation();
    }
);


window.addEventListener(
    "popstate",
    () => {

        handleVideoNavigation();
    }
);


// ============================================================
// START
// ============================================================

initialize();
})();
