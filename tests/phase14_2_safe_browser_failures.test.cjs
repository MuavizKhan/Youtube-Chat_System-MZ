const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const test = require("node:test");

const ROOT = path.join(__dirname, "..");
const BACKGROUND_SOURCE = fs.readFileSync(
    path.join(ROOT, "chrome-extension", "background.js"),
    "utf8"
);
const CONTENT_SOURCE = fs.readFileSync(
    path.join(ROOT, "chrome-extension", "content.js"),
    "utf8"
);

function extractFunction(source, startMarker, endMarker) {
    const start = source.indexOf(startMarker);
    const end = source.indexOf(endMarker, start);
    assert.notEqual(start, -1, `Missing function marker: ${startMarker}`);
    assert.ok(end > start, `Missing end marker after: ${startMarker}`);
    return source.slice(start, end);
}

function loadBrowserCaptureErrorBuilder() {
    const source = extractFunction(
        BACKGROUND_SOURCE,
        "function buildBrowserCaptureError(",
        "\n\nasync function fetchBrowserTranscriptFromTab("
    );
    const sandbox = {};
    vm.runInNewContext(
        source + "\nthis.buildBrowserCaptureError = buildBrowserCaptureError;",
        sandbox,
        { filename: "background-safe-browser-error-under-test.js" }
    );
    return sandbox.buildBrowserCaptureError;
}

function loadBrowserTranscriptUploadErrorBuilder() {
    const source = extractFunction(
        BACKGROUND_SOURCE,
        "function buildBrowserTranscriptUploadError(",
        "\n\nasync function postBrowserTranscript("
    );
    const sandbox = {};
    vm.runInNewContext(
        source + "\nthis.buildBrowserTranscriptUploadError = buildBrowserTranscriptUploadError;",
        sandbox,
        { filename: "background-safe-upload-error-under-test.js" }
    );
    return sandbox.buildBrowserTranscriptUploadError;
}

function loadDiagnosticDescription() {
    const source = extractFunction(
        CONTENT_SOURCE,
        "function describeBrowserAcquisitionDiagnostic(",
        "\n\nfunction scheduleNextIndexPoll("
    );
    const sandbox = {};
    vm.runInNewContext(
        source + "\nthis.describeBrowserAcquisitionDiagnostic = describeBrowserAcquisitionDiagnostic;",
        sandbox,
        { filename: "content-safe-browser-diagnostic-under-test.js" }
    );
    return sandbox.describeBrowserAcquisitionDiagnostic;
}

test("browser capture diagnostics stay separate from public actionable errors", () => {
    const buildError = loadBrowserCaptureErrorBuilder();
    const describeDiagnostic = loadDiagnosticDescription();
    const error = buildError({
        code: "TRANSCRIPT_PANEL_TRACK_MISMATCH",
        message: "Untrusted raw message with C:\\Users\\private\\token.txt",
        browser_diagnostic: {
            local_path: "C:\\Users\\private\\token.txt",
            authorization: "Bearer secret-value",
            response_body: "internal provider traceback",
            selected_track_vss_id: ".en"
        }
    });

    assert.equal(error.errorCode, "TRANSCRIPT_PANEL_TRACK_MISMATCH");
    assert.match(error.message, /could not be verified against the selected caption track/i);
    assert.doesNotMatch(error.message, /C:\\Users|Bearer|secret-value|traceback|response_body/i);

    const visibleDescription = describeDiagnostic({
        stage: "capture",
        code: error.errorCode,
        message: error.message,
        browser_diagnostic: error.browserDiagnostic
    });
    assert.match(visibleDescription, /capture failed \(TRANSCRIPT_PANEL_TRACK_MISMATCH\)/i);
    assert.doesNotMatch(
        visibleDescription,
        /C:\\Users|Bearer|secret-value|traceback|response_body/i
    );

    // The structured evidence remains available to restricted diagnostics;
    // it is not concatenated into the ordinary error or status text.
    assert.equal(error.browserDiagnostic.selected_track_vss_id, ".en");
});

test("caption availability and exact-track failures have actionable public messages", () => {
    const buildError = loadBrowserCaptureErrorBuilder();
    const cases = [
        {
            code: "NO_CAPTION_TRACKS",
            expected: /no usable YouTube caption track.*choose a video with captions/i
        },
        {
            code: "REQUESTED_CAPTION_TRACK_NOT_FOUND",
            expected: /does not expose the requested language and caption type/i
        },
        {
            code: "TRANSCRIPT_PANEL_NOT_FOUND",
            expected: /transcript panel was unavailable/i
        },
        {
            code: "CAPTION_FETCH_FAILED",
            expected: /did not return the selected caption track/i
        },
        {
            code: "BROWSER_CAPTURE_TIMEOUT",
            expected: /took too long.*retry once/i
        }
    ];

    for (const item of cases) {
        const error = buildError({
            code: item.code,
            message: "Private YouTube/internal diagnostic text",
            browser_diagnostic: {
                local_path: "C:\\\\private\\\\stage.json",
                token: "secret-token"
            }
        });
        assert.equal(error.errorCode, item.code);
        assert.match(error.message, item.expected);
        assert.doesNotMatch(error.message, /Private YouTube|private|secret-token/i);
    }
});

test("upload errors are mapped to safe retry guidance without backend details", () => {
    const buildError = loadBrowserTranscriptUploadErrorBuilder();
    const rejected = buildError(false);
    assert.equal(rejected.errorCode, "BROWSER_TRANSCRIPT_UPLOAD_FAILED");
    assert.match(rejected.message, /local backend could not accept.*check backend availability/i);
    assert.doesNotMatch(rejected.message, /HTTP|422|detail|traceback|C:\\\\Users|token/i);

    const timedOut = buildError(true);
    assert.equal(timedOut.errorCode, "BROWSER_TRANSCRIPT_UPLOAD_TIMEOUT");
    assert.match(timedOut.message, /upload timed out.*FastAPI is running/i);
    assert.doesNotMatch(timedOut.message, /response body|traceback|C:\\\\Users|token/i);
});

test("unknown browser error codes receive a stable generic code and message", () => {
    const buildError = loadBrowserCaptureErrorBuilder();
    const error = buildError({
        code: "UNTRUSTED CODE WITH DETAILS",
        message: "internal exception with /private/path",
        browser_diagnostic: null
    });

    assert.equal(error.errorCode, "BROWSER_CAPTURE_FAILED");
    assert.match(error.message, /confirm that captions are available and retry/i);
    assert.doesNotMatch(error.message, /internal exception|private\/path/i);
});
