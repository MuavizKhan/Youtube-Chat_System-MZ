/*
 * capture_request_bootstrap.js
 *
 * Snapshot Phase 14.1's exact-track request before YouTube's page scripts can
 * normalize the watch URL with history.replaceState().
 *
 * This script runs in the extension's isolated world at document_start. It
 * publishes a small, non-secret payload on the shared DOM so the later
 * document_idle content script can consume it even when the visible URL has
 * already been rewritten.
 */
(() => {
    "use strict";

    const CAPTURE_REQUEST_ATTRIBUTE =
        "data-youtube-ai-chat-early-capture-request";
    const PARAMETER_NAMES = [
        "ytai_capture_language",
        "ytai_capture_generated",
        "ytai_capture_method"
    ];

    function readInitialCaptureRequest() {
        try {
            const pageUrl = new URL(window.location.href);
            const videoId = pageUrl.searchParams.get("v") ||
                (
                    pageUrl.pathname.match(
                        /\/(?:shorts|embed|live)\/([A-Za-z0-9_-]{11})/
                    ) || []
                )[1] ||
                "";

            if (!videoId) {
                return null;
            }

            const hasCaptureParameters = PARAMETER_NAMES.some(
                (name) => pageUrl.searchParams.has(name)
            );
            if (!hasCaptureParameters) {
                return {
                    status: "no_capture_parameters",
                    video_id: videoId,
                    preferences: null
                };
            }

            const generatedValue = pageUrl.searchParams.get(
                "ytai_capture_generated"
            );
            const acquisitionMethod = String(
                pageUrl.searchParams.get("ytai_capture_method") || ""
            ).trim();

            return {
                status: "captured",
                video_id: videoId,
                preferences: {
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
                }
            };
        } catch (_error) {
            return null;
        }
    }

    const initialRequest = readInitialCaptureRequest();
    if (!initialRequest) {
        return;
    }

    const serializedRequest = JSON.stringify(initialRequest);
    const publishRequest = () => {
        const root = document.documentElement;
        if (!root) {
            return false;
        }

        root.setAttribute(CAPTURE_REQUEST_ATTRIBUTE, serializedRequest);
        return true;
    };

    if (publishRequest()) {
        return;
    }

    // document_start can run before the parser has created <html>. Observe
    // document insertion so the snapshot is published before later page code.
    const observer = new MutationObserver(() => {
        if (publishRequest()) {
            observer.disconnect();
        }
    });
    observer.observe(document, { childList: true, subtree: true });
})();
