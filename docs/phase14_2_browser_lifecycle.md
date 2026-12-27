# Phase 14.2 — Browser caption and indexing lifecycle reliability

**Tracking issue:** [#201](https://github.com/MuavizKhan/Youtube-Chat_System-MZ/issues/201)  
**Implementation branch:** `phase/14-2-browser-lifecycle-e2e-20261227`  
**Baseline:** Phase 14.1 is merged and re-verified against the local backend on 2026-12-27.  
**Status:** First real-browser regression harness implemented; CI validation in progress.

## Purpose

Phase 14.1 proves that a selected 30-video corpus can be acquired and indexed with the expected caption provenance and index-reuse behavior. Phase 14.2 tests whether those operations remain correct through the actual extension lifecycle: page navigation, tab concurrency, delayed player initialization, duplicate requests, browser uploads, durable worker processing, and restart recovery.

This is a browser/indexing reliability phase. It does not change retrieval, prompting, generation, embedding or chunking configuration, accepted corpus thresholds, or answer-quality criteria.

## Verified baseline in existing code

The following safeguards were inspected on merged `main` before writing new tests:

- The service worker validates that the sender tab's current YouTube URL video ID matches the requested video ID.
- MAIN-world caption capture checks the current page video ID before reading the player response and during capture.
- Preparation-flight identity includes video ID, originating tab ID, and capture preferences. Same-tab duplicate requests share a flight; different tabs do not share capture state.
- `tests/extension_index_flights.test.cjs` already tests same-tab coalescing, same-video cross-tab isolation, navigation failure isolation, different video/track preferences, and retry after a settled flight.
- Browser transcript submissions are Pydantic-validated, size-bounded, fingerprinted and atomically staged.
- The SQLite index-job store uses immediate transactions, a row per video, worker leases, heartbeats, expired-lease recovery, and compare-and-swap readiness tied to the indexed browser transcript fingerprint.

The existing Node flight tests are still valuable unit tests, but they run an extracted dispatcher in a VM and mock the capture handler. They do not prove the real extension has loaded in Chromium, the MAIN-world player capture is wired correctly, or the actual FastAPI upload receives the intended transcript. The new browser harness fills that gap.

## First integration regression

File: `tests/test_phase14_2_browser_lifecycle.py`

The test is designed to:

1. Start the repository's actual FastAPI application on an ephemeral localhost port.
2. Replace only the durable index-service submission/status functions, preventing any FAISS index creation or embedding worker side effects.
3. Copy the unpacked Manifest V3 extension into a temporary directory and point its backend URL at the test server.
4. Launch a persistent Chromium profile with the extension loaded.
5. Serve deterministic YouTube-origin watch-page and JSON3 timed-text fixtures; no live YouTube page or caption is required.
6. Open two tabs on the same video with identical exact-track preferences.
7. Hold the first tab's timed-text fetch in flight, allow the second tab to finish, and navigate the first tab away while its capture is pending.
8. Assert that exactly the second tab's transcript reaches the real `POST /index/browser-transcript` endpoint and that its video ID, language, generated/manual flag, acquisition method, caption text and SHA-256 fingerprint match the fixture.
9. Assert that the first tab's navigation failure does not fall back to a different server-selected transcript.

This test deliberately preserves the existing tab-scoped flight implementation. It tests it under the real extension/browser/backend boundary instead of changing already-correct deduplication logic.

## CI

The standard backend CI continues to run the full pytest suite and the fast JavaScript flight tests. A separate `Real Chromium extension lifecycle` job installs Playwright, Chromium and Xvfb, then runs only the browser integration test. This keeps the headful extension test isolated from the default Python-only job.

## Remaining acceptance work

The first integration regression is only the beginning of Phase 14.2. The acceptance plan remains:

### Browser acquisition and page lifecycle
- Same-video and different-video tabs, including one tab navigating or closing while another capture continues.
- SPA navigation before, during and after player initialization.
- Delayed caption controls, delayed player response, interceptor injection and extension service-worker restart.
- Direct player timed-text and transcript-panel route, with exact language and generated/manual selection.
- Duplicate preparation requests and safe retry after a failed flight.

### Browser upload and provenance
- Exact video ID, language, track variant, acquisition method, transcript fingerprint and segment timestamps at the HTTP boundary.
- Browser submission with malformed, oversized, mismatched-video, empty and stale payloads.
- Same fingerprint submitted repeatedly; changed fingerprint submitted while a worker is queued or building.
- No cross-tab or cross-video staging contamination.

### Durable indexing lifecycle
- Queued/building/ready/failed transitions tied to the correct job/video.
- Worker interruption during staging, embedding, FAISS persistence and readiness finalization.
- Backend restart and expired lease recovery.
- Same fingerprint reuse and changed fingerprint rebuild.
- No false-ready status before persisted files and metadata are valid.

### Failure handling and extension UX
- Captions disabled; no captions in requested language; unsupported language; unavailable/private/deleted video.
- Timed-text unavailable; transcript panel unavailable, incomplete or wrong-track.
- Network timeout, HTTP 429, upload failure and worker failure.
- Stable error code and actionable user-facing message; no traceback, local path, raw secrets or response body leaks.

## Evidence separation

Every acceptance report must keep these stages separately visible:

1. Browser page/player discovery and exact-track selection.
2. Browser transcript acquisition and upload.
3. Durable index-job lifecycle and worker recovery.
4. Persisted transcript provenance/fingerprint and index integrity.
5. RAG answer quality.

Phase 14.2 can pass its browser/indexing gates without claiming that answers to arbitrary questions are factually correct. That separate evaluation is tracked by [issue #203](https://github.com/MuavizKhan/Youtube-Chat_System-MZ/issues/203).

## Guardrails

- Keep Phase 10.11 and Phase 11.0 manifests/reports unchanged.
- Preserve every run report, including failed attempts; use unique filenames.
- Keep the Phase 14.1 namespace and accepted indexes unchanged.
- Do not change the embedding model, chunk size/overlap, retrieval or generation behavior to make lifecycle tests pass.
- Do not relax transcript identity, route, language, timeline or fingerprint validation.
- Do not retry successful semantic results to obtain a preferred stochastic answer.
- Urdu remains unverified until an actual publisher-uploaded Urdu-script caption track passes end-to-end verification.
- Captionless audio transcription remains out of scope unless separately approved after product, privacy and legal review.
