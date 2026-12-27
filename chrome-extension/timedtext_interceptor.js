(() => {
    "use strict";

    // YouTube's player must issue the request in its own page context so the
    // response includes the same session and proof-of-origin state it uses for
    // the visible captions. Keep this bridge bounded and transient.
    const API_KEY = "__YTAI_TIMEDTEXT_CAPTURE_V1__";
    const BUILD_ID = "phase14-1-innertube-ios-timedtext-20261219-r8";
    const MAX_BODY_CHARS = 8000000;
    const MAX_RECORDS = 4;
    const MAX_TOTAL_BODY_CHARS = 10000000;
    const MAX_AGE_MS = 90000;

    if (globalThis[API_KEY]?.build_id === BUILD_ID) {
        return;
    }

    const records = [];
    const xhrRequestMetadata = new WeakMap();
    let totalBodyChars = 0;
    let observedRequestCount = 0;
    let eligibleResponseCount = 0;

    const requestMetadata = (input) => {
        let rawUrl = "";
        try {
            if (typeof input === "string") {
                rawUrl = input;
            } else if (input instanceof URL) {
                rawUrl = input.href;
            } else if (input && typeof input.url === "string") {
                rawUrl = input.url;
            }
            if (!rawUrl) {
                return null;
            }

            const url = new URL(rawUrl, window.location.href);
            if (
                url.origin !== window.location.origin ||
                !url.pathname.endsWith("/api/timedtext")
            ) {
                return null;
            }

            const videoId = url.searchParams.get("v") || "";
            if (!/^[A-Za-z0-9_-]{11}$/.test(videoId)) {
                return null;
            }

            const experiment = url.searchParams.get("exp") || "";
            const hasPoToken = Boolean(url.searchParams.get("pot"));
            if (experiment === "xpe" && !hasPoToken) {
                // Token-less requests on a gated track are known to return no
                // captions. Do not put them into the capture queue.
                return null;
            }

            return {
                video_id: videoId,
                language: url.searchParams.get("lang") || "",
                caps: url.searchParams.get("caps") || "",
                translated_language: url.searchParams.get("tlang") || "",
                experiment,
                has_po_token: hasPoToken,
                has_potc: Boolean(url.searchParams.get("potc")),
                format: url.searchParams.get("fmt") || ""
            };
        } catch (_error) {
            return null;
        }
    };

    const pruneRecords = () => {
        const cutoff = Date.now() - MAX_AGE_MS;
        for (let index = records.length - 1; index >= 0; index -= 1) {
            if (records[index].captured_at < cutoff) {
                totalBodyChars -= records[index].stored_body_length || 0;
                records.splice(index, 1);
            }
        }
    };

    const saveResponse = (
        metadata,
        status,
        contentType,
        body,
        transport,
        bodyReadFailed = false
    ) => {
        if (!metadata) {
            return;
        }

        observedRequestCount += 1;
        eligibleResponseCount += 1;
        pruneRecords();

        const safeBody = typeof body === "string" ? body : "";
        const tooLarge = safeBody.length > MAX_BODY_CHARS;
        const bodyLength = safeBody.length;
        const storedBodyLength = tooLarge ? 0 : bodyLength;
        const record = {
            ...metadata,
            status: Number.isFinite(Number(status)) ? Number(status) : 0,
            content_type: String(contentType || "").split(";", 1)[0].trim().toLowerCase().slice(0, 80),
            transport,
            body: tooLarge ? "" : safeBody,
            body_length: bodyLength,
            stored_body_length: storedBodyLength,
            too_large: tooLarge,
            body_read_failed: bodyReadFailed,
            captured_at: Date.now()
        };

        totalBodyChars += storedBodyLength;
        records.push(record);
        while (
            records.length > MAX_RECORDS ||
            totalBodyChars > MAX_TOTAL_BODY_CHARS
        ) {
            const removed = records.shift();
            totalBodyChars -= removed?.stored_body_length || 0;
        }
    };

    const originalFetch = window.fetch;
    if (typeof originalFetch === "function") {
        const wrappedFetch = function (...args) {
            const metadata = requestMetadata(args[0]);
            let request;
            try {
                request = Reflect.apply(originalFetch, this, args);
            } catch (error) {
                throw error;
            }

            if (metadata) {
                Promise.resolve(request).then((response) => {
                    let clone;
                    try {
                        clone = response.clone();
                    } catch (_error) {
                        saveResponse(
                            metadata,
                            response?.status,
                            response?.headers?.get?.("content-type"),
                            "",
                            "fetch",
                            true
                        );
                        return;
                    }

                    clone.text().then((body) => {
                        saveResponse(
                            metadata,
                            response.status,
                            response.headers.get("content-type"),
                            body,
                            "fetch"
                        );
                    }).catch(() => {
                        saveResponse(
                            metadata,
                            response.status,
                            response.headers.get("content-type"),
                            "",
                            "fetch",
                            true
                        );
                    });
                }).catch(() => {
                    saveResponse(metadata, 0, "", "", "fetch", true);
                });
            }

            return request;
        };

        try {
            Object.defineProperty(window, "fetch", {
                configurable: true,
                enumerable: true,
                writable: true,
                value: wrappedFetch
            });
        } catch (_error) {
            // If the page has made fetch non-writable, the XHR hook may still work.
        }
    }

    const xhrPrototype = window.XMLHttpRequest?.prototype;
    if (xhrPrototype) {
        const originalOpen = xhrPrototype.open;
        const originalSend = xhrPrototype.send;

        xhrPrototype.open = function (method, url, ...rest) {
            xhrRequestMetadata.set(this, requestMetadata(url));
            return Reflect.apply(originalOpen, this, [method, url, ...rest]);
        };

        xhrPrototype.send = function (...args) {
            const metadata = xhrRequestMetadata.get(this);
            if (metadata) {
                this.addEventListener("loadend", () => {
                    let body = "";
                    let bodyReadFailed = false;
                    try {
                        const responseType = this.responseType || "";
                        if (responseType === "" || responseType === "text") {
                            body = this.responseText || "";
                        } else if (responseType === "json") {
                            body = JSON.stringify(this.response);
                        } else if (responseType === "document" && this.response) {
                            body = new XMLSerializer().serializeToString(this.response);
                        } else {
                            bodyReadFailed = true;
                        }
                    } catch (_error) {
                        bodyReadFailed = true;
                    }

                    let contentType = "";
                    try {
                        contentType = this.getResponseHeader("content-type") || "";
                    } catch (_error) {
                        // The status/body are still useful when headers are hidden.
                    }

                    saveResponse(
                        metadata,
                        this.status,
                        contentType,
                        body,
                        "xhr",
                        bodyReadFailed
                    );
                }, { once: true });
            }

            return Reflect.apply(originalSend, this, args);
        };
    }

    const matchesExpectedTrack = (record, expected) => {
        if (!expected || record.video_id !== expected.video_id) {
            return false;
        }
        if (expected.language && record.language !== expected.language) {
            return false;
        }
        if (expected.caps && record.caps !== expected.caps) {
            return false;
        }
        if (
            expected.translated_language !== undefined &&
            record.translated_language !== expected.translated_language
        ) {
            return false;
        }
        if (expected.require_po_token === true && !record.has_po_token) {
            return false;
        }
        return true;
    };

    const api = Object.freeze({
        version: 1,
        build_id: BUILD_ID,
        takeLatest(expected) {
            pruneRecords();
            for (let index = records.length - 1; index >= 0; index -= 1) {
                const record = records[index];
                if (!matchesExpectedTrack(record, expected)) {
                    continue;
                }
                records.splice(index, 1);
                totalBodyChars -= record.stored_body_length || 0;
                const { captured_at: _capturedAt, stored_body_length: _storedBodyLength, ...result } = record;
                return result;
            }
            return null;
        },
        getStats() {
            pruneRecords();
            return {
                observed_request_count: observedRequestCount,
                captured_response_count: eligibleResponseCount,
                queued_response_count: records.length
            };
        }
    });

    try {
        Object.defineProperty(globalThis, API_KEY, {
            // An updated extension can replace this bridge on an existing tab.
            configurable: true,
            enumerable: false,
            writable: false,
            value: api
        });
    } catch (_error) {
        // The extension capture path will report that the bridge is unavailable.
    }
})();
