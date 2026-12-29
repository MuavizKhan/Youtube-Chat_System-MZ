const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const test = require("node:test");

const BACKGROUND_PATH = path.join(
    __dirname,
    "..",
    "chrome-extension",
    "background.js"
);
// Keep source extraction independent of Git's Windows/Linux checkout line endings.
const BACKGROUND_SOURCE = fs.readFileSync(BACKGROUND_PATH, "utf8")
    .replace(/\r\n?/g, "\n");

function extractDispatchFunction(source) {
    const start = source.indexOf("function dispatchIndexPreparation(");
    const end = source.indexOf(
        "\n\nasync function handleIndexPreparation(",
        start
    );
    assert.notEqual(start, -1, "The extension dispatcher must exist.");
    assert.ok(end > start, "The dispatcher must end before its handler.");
    return source.slice(start, end);
}

function deferred() {
    let resolve;
    const promise = new Promise((done) => {
        resolve = done;
    });
    return { promise, resolve };
}

function createHarness() {
    const calls = [];
    const sandbox = {
        indexPreparationFlights: new Map(),
        resolveCaptionCapturePreferences(_pageUrl, preferences) {
            return {
                valid: true,
                preferences: preferences || {}
            };
        },
        withExtensionBuildInfo(result) {
            return {
                ...result,
                extension_version: "test-version",
                background_build_id: "test-background"
            };
        },
        handleIndexPreparation(videoId, tabId, preferences, resolveFlight) {
            const completion = deferred();
            calls.push({
                videoId,
                tabId,
                preferences,
                complete(result) {
                    resolveFlight(result);
                    completion.resolve();
                }
            });
            return completion.promise;
        }
    };

    const dispatcherSource = extractDispatchFunction(BACKGROUND_SOURCE);
    vm.runInNewContext(
        dispatcherSource + "\nthis.dispatchIndexPreparation = dispatchIndexPreparation;",
        sandbox,
        { filename: "background-dispatcher-under-test.js" }
    );

    return {
        calls,
        flights: sandbox.indexPreparationFlights,
        dispatch: sandbox.dispatchIndexPreparation
    };
}

function dispatch(harness, { videoId, tabId, preferences, onResponse }) {
    harness.dispatch(
        videoId,
        tabId,
        "https://www.youtube.com/watch?v=" + videoId,
        preferences,
        onResponse
    );
}

function flushMicrotasks() {
    return new Promise((resolve) => setImmediate(resolve));
}

const VIDEO_ID = "AbCdEfGhIjK";
const EXACT_TRACK = { language: "ar", generated: false };

test("duplicate preparations in one tab share one in-flight capture", async () => {
    const harness = createHarness();
    const responses = [];

    dispatch(harness, {
        videoId: VIDEO_ID,
        tabId: 101,
        preferences: EXACT_TRACK,
        onResponse: (value) => responses.push({ request: "first", value })
    });
    dispatch(harness, {
        videoId: VIDEO_ID,
        tabId: 101,
        preferences: EXACT_TRACK,
        onResponse: (value) => responses.push({ request: "duplicate", value })
    });

    assert.equal(harness.calls.length, 1);
    assert.equal(harness.calls[0].tabId, 101);

    harness.calls[0].complete({ success: true, state: "queued" });
    await flushMicrotasks();

    assert.deepEqual(
        responses.map((item) => item.request).sort(),
        ["duplicate", "first"]
    );
    assert.ok(responses.every((item) => item.value.success === true));
    assert.equal(harness.flights.size, 0);
});

test("a navigation failure in one tab does not poison another tab's same-video capture", async () => {
    const harness = createHarness();
    const responses = [];

    dispatch(harness, {
        videoId: VIDEO_ID,
        tabId: 101,
        preferences: EXACT_TRACK,
        onResponse: (value) => responses.push({ tabId: 101, value })
    });
    dispatch(harness, {
        videoId: VIDEO_ID,
        tabId: 202,
        preferences: EXACT_TRACK,
        onResponse: (value) => responses.push({ tabId: 202, value })
    });

    // Both tabs still display the same video and request the same track.
    // Their player/navigation lifecycles are nevertheless independent.
    assert.equal(
        harness.calls.length,
        2,
        "Each originating tab must own an independent capture flight."
    );
    assert.deepEqual(
        harness.calls.map((call) => call.tabId).sort((a, b) => a - b),
        [101, 202]
    );

    harness.calls.find((call) => call.tabId === 101).complete({
        success: false,
        error_code: "VIDEO_CHANGED",
        error: "The initiating tab navigated during caption capture."
    });
    harness.calls.find((call) => call.tabId === 202).complete({
        success: true,
        state: "queued"
    });
    await flushMicrotasks();

    const tab101 = responses.find((item) => item.tabId === 101);
    const tab202 = responses.find((item) => item.tabId === 202);
    assert.equal(tab101.value.success, false);
    assert.equal(tab101.value.error_code, "VIDEO_CHANGED");
    assert.equal(tab202.value.success, true);
    assert.equal(tab202.value.state, "queued");
    assert.equal(harness.flights.size, 0);
});

test("different videos or track preferences never share an in-flight capture", () => {
    const harness = createHarness();
    const noOp = () => {};

    dispatch(harness, {
        videoId: VIDEO_ID,
        tabId: 101,
        preferences: EXACT_TRACK,
        onResponse: noOp
    });
    dispatch(harness, {
        videoId: "ZyXwVuTsRqP",
        tabId: 101,
        preferences: EXACT_TRACK,
        onResponse: noOp
    });
    dispatch(harness, {
        videoId: VIDEO_ID,
        tabId: 101,
        preferences: { language: "ar", generated: true },
        onResponse: noOp
    });

    assert.equal(harness.calls.length, 3);
});

test("a settled flight is removed so a subsequent request can retry", async () => {
    const harness = createHarness();
    const responses = [];

    dispatch(harness, {
        videoId: VIDEO_ID,
        tabId: 101,
        preferences: EXACT_TRACK,
        onResponse: (value) => responses.push(value)
    });
    harness.calls[0].complete({
        success: false,
        error_code: "VIDEO_CHANGED"
    });
    await flushMicrotasks();

    dispatch(harness, {
        videoId: VIDEO_ID,
        tabId: 101,
        preferences: EXACT_TRACK,
        onResponse: (value) => responses.push(value)
    });

    assert.equal(harness.calls.length, 2);
    assert.equal(harness.flights.size, 1);
    harness.calls[1].complete({ success: true });
    await flushMicrotasks();
    assert.equal(harness.flights.size, 0);
    assert.equal(responses.length, 2);
});
