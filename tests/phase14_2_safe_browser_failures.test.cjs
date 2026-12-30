const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const test = require("node:test");

const ROOT = path.join(__dirname, "..");
const BACKGROUND_SOURCE = fs.readFileSync(
    path.join(ROOT, "chrome-extension", "background.js"),
    "utf8"
).replace(/\r\n?/g, "\n");
const CONTENT_SOURCE = fs.readFileSync(
    path.join(ROOT, "chrome-extension", "content.js"),
    "utf8"
).replace(/\r\n?/g, "\n");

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
    const captureSource = extractFunction(
        BACKGROUND_SOURCE,
        "function buildBrowserCaptureError(",
        "\n\nasync function fetchBrowserTranscriptFromTab("
    );
    const uploadSource = extractFunction(
        BACKGROUND_SOURCE,
        "function buildBrowserTranscriptUploadError(",
        "\n\nasync function postBrowserTranscript("
    );
    const sandbox = {};
    vm.runInNewContext(
        captureSource + "\n\n" + uploadSource +
        "\nthis.buildBrowserTranscriptUploadError = buildBrowserTranscriptUploadError;",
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
        },
        {
            code: "AUTOMATED_CAPTURE_PREFERENCES_INVALID",
            expected: /automatic caption request is invalid or conflicts with this page/i
        },
        {
            code: "REQUESTED_CAPTURE_METHOD_INVALID",
            expected: /acquisition method is unsupported/i
        },
        {
            code: "REQUESTED_CAPTURE_METHOD_UNAVAILABLE",
            expected: /route is unavailable.*will not silently switch/i
        },
        {
            code: "TRANSCRIPT_PANEL_INCOMPLETE",
            expected: /did not expose a complete transcript/i
        },
        {
            code: "TRANSCRIPT_PANEL_INCONSISTENT",
            expected: /inconsistent timestamps/i
        },
        {
            code: "TRANSCRIPT_PANEL_NOT_OPENED",
            expected: /did not open the transcript panel/i
        },
        {
            code: "NO_TRANSCRIPT_CONTROL",
            expected: /did not expose a transcript control/i
        },
        {
            code: "CAPTION_XML_ISOLATED_PARSE_FAILED",
            expected: /could not safely parse the selected caption response/i
        },
        {
            code: "BROWSER_SCRIPT_EXECUTION_FAILED",
            expected: /could not run its caption-capture script/i
        },
        {
            code: "BROWSER_SCRIPT_NOT_EXECUTED",
            expected: /did not return a caption-capture result/i
        },
        {
            code: "BROWSER_VIDEO_ID_MISMATCH",
            expected: /captions did not match the requested video/i
        },
        {
            code: "TRANSCRIPTS_DISABLED",
            expected: /captions disabled/i
        },
        {
            code: "NO_SUPPORTED_TRANSCRIPT",
            expected: /no supported caption track/i
        },
        {
            code: "VIDEO_UNAVAILABLE",
            expected: /video is unavailable/i
        },
        {
            code: "YOUTUBE_IP_BLOCKED",
            expected: /YouTube blocked server-side transcript access/i
        },
        {
            code: "INDEX_PREPARATION_FAILED",
            expected: /Video indexing could not be completed/i
        },
        {
            code: "INDEX_REQUEST_FAILED",
            expected: /local index service could not accept the request/i
        },
        {
            code: "INDEX_REQUEST_TIMEOUT",
            expected: /local index service did not respond in time/i
        },
        {
            code: "INDEX_RATE_LIMITED",
            expected: /temporarily rate-limiting requests/i
        },
        {
            code: "INDEX_STATUS_FAILED",
            expected: /could not report video readiness/i
        },
        {
            code: "INDEX_STATUS_TIMEOUT",
            expected: /Checking video readiness timed out/i
        },
        {
            code: "INVALID_VIDEO_ID",
            expected: /video link is invalid/i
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

    const rateLimited = buildError(false, true);
    assert.equal(rateLimited.errorCode, "BROWSER_TRANSCRIPT_UPLOAD_RATE_LIMITED");
    assert.match(rateLimited.message, /temporarily rate-limiting.*wait briefly/i);
    assert.doesNotMatch(rateLimited.message, /HTTP 429|response body|traceback|token/i);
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
