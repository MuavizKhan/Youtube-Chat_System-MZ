# Phase 14.2 final acceptance tracker

**Tracking issue:** [#201](https://github.com/MuavizKhan/Youtube-Chat_System-MZ/issues/201)  
**Single umbrella PR:** [Phase 14.2: complete lifecycle acceptance matrix](https://github.com/MuavizKhan/Youtube-Chat_System-MZ/pull/212)  
**Branch:** `phase/14-2-final-acceptance-20261229`  
**Status:** In progress — r2 and r4 live smokes are accepted baselines. A and D implementations are now added on the umbrella branch: real Chromium pending-tab-close isolation; browser-visible failure cases for disabled captions, generic unavailable and login-required private videos, exact timed-text route failure, missing transcript-panel control, incomplete transcript panel, bounded capture timeout, upload rejection, backend offline, and index-worker failure. These new changes are pending exact-head CI and local Windows execution. Candidate extension identity is version `1.5.28`, background build `phase14-2-final-acceptance-20261229-r2`. Keep A/D open until the new matrix is green on CI and Windows.

This document is the source of truth for the remaining Phase 14.2 work. All implementation, regression tests, corrections and documentation updates for Issue #201 stay in the single umbrella PR above. Do not open separate PRs for individual Phase 14.2 findings while that PR is open.

## Accepted baseline

### Live r2 smoke — 2026-12-29

Report:

`evaluation_reports/phase14_2_browser_lifecycle_smoke_20261229-043027_aa8575b3.json`

- `quality_passed=true`; two cases, zero failed cases; no fatal error.
- English auto-generated timed-text capture: video `sCiG6rlk2Bc`, route `youtube_player_timedtext`, 89 segments, 9 chunks, index `ready/create`, repeat request `ready/reuse`.
- Hindi publisher-uploaded transcript-panel capture: video `7zT7LnOvXRs`, route `youtube_transcript_panel`, 224 segments, 31 chunks, index `ready/create`, repeat request `ready/reuse`.
- The same-video, two-tab navigation case observed overlapping preparation; Tab A navigated away while Tab B completed successfully.
- Both transcript fingerprints matched their pre-run staged backups; both original staged files were reported unchanged.
- Backend terminal states were `ready` for both videos; stage restoration completed and the pending restore list was empty.

This is live browser-to-local-backend evidence with real embeddings and FAISS persistence. It is not evidence for changed-fingerprint rebuild, different-video concurrency, process interruption, or the full extension failure UX matrix.

### Windows validation and r3 namespace-collision diagnostic — 2026-12-29

Local Windows validation was run against code head `91b572290e94608b63eeba34cadcc9be18610d91`:

- Full backend suite: **1,834 passed**, 79 warnings.
- Focused Phase 14.2 lifecycle set: **53 passed**, 8 warnings; the actual Playwright/Chromium browser tests executed.
- Smoke-runner and related focused regression set: **128 passed**, 8 warnings.
- Node extension-flight tests: **4 passed**; safe browser-failure mapping/redaction tests: **4 passed**.

These tests do not change the accepted live r2 evidence. The subsequent r3 live attempt is preserved at `evaluation_reports/phase14_2_browser_lifecycle_smoke_20261229-123009_51c21830.json` and reports `quality_passed=false`, `case_count=0`, `failed_case_count=0`, and no pending stage restores. The source-level cause is the intentional preflight guard in `scripts/phase14_2_browser_lifecycle_smoke.py::_run()`: before Chromium launch or stage backup, it refuses to proceed if `VECTOR_STORE_ROOT / video_id` already exists for either fixed smoke video. The conflicting entry was the English video `sCiG6rlk2Bc` in namespace `phase14-2-browser-lifecycle-20261229-r3`.

This is a namespace-collision diagnostic, not evidence of failure in caption acquisition, embeddings, FAISS publication, or worker recovery. The focused pytest files do not reference the smoke video IDs; the exact earlier process that populated the r3 directory is not established by the report. Preserve the index and report. The next live attempt must use a new verified-empty namespace (r4 or a later unused suffix), while regression tests use a separate test namespace. Do not weaken the guard or delete existing index evidence.

### Live r4 smoke — 2026-12-29

Report: `evaluation_reports/phase14_2_browser_lifecycle_smoke_20261229-130642_c0a7f341.json`

- `quality_passed=true`; 2 cases, 0 failed cases, no fatal error.
- EN auto-generated captions via `youtube_player_timedtext`: 89 segments, index `ready/create`, repeat `ready/reuse`.
- HI publisher-uploaded captions via `youtube_transcript_panel`: 224 segments, index `ready/create`, repeat `ready/reuse`. The same-video two-tab overlap was observed; Tab A navigated away and Tab B completed successfully.
- In both cases, the capture fingerprint exactly matched the pre-run staged transcript fingerprint, and repeat indexing left persisted FAISS/index metadata files unchanged.
- Backend logs confirm HTTP 202 browser transcript acceptance, real SentenceTransformers model loading, FAISS persistence, and worker completion with matching browser transcript fingerprints.
- Both backend states were terminal `ready`; original staged transcripts were restored, `stage_restore_completed=true`, and `stage_restore_pending=[]`.
- The loaded Chromium extension matched version `1.5.27`, build `phase14-2-final-acceptance-20261229-r1`.

The r4 report closes fresh-namespace local EN/HI browser-to-real-index verification for this fixed smoke pair. It does not establish cross-video lifecycle behavior or the complete failure-UX matrix by itself.

### CI baseline after PR #211

Main CI run [#52349498830](https://github.com/MuavizKhan/Youtube-Chat_System-MZ/actions/runs/52349498830) passed both the backend test job and the Real Chromium extension lifecycle job on merge commit `2f4e23d0388ec321bb9e3e8af078ed862d7ca55a`.

PR #212 exact-source-head CI run [#52502050960](https://github.com/MuavizKhan/Youtube-Chat_System-MZ/actions/runs/52502050960) passed both the backend and Real Chromium jobs on code head `91b572290e94608b63eeba34cadcc9be18610d91`. Documentation-updated head `b2517fc7726e0ab9a570325c37ce8d6ec1d7a7c4` also passed both checks ([#52521844004](https://github.com/MuavizKhan/Youtube-Chat_System-MZ/actions/runs/52521844004), [#52521839035](https://github.com/MuavizKhan/Youtube-Chat_System-MZ/actions/runs/52521839035)). The A/D implementation and extension identity were subsequently changed; the final candidate head requires fresh CI and local Windows verification.

## Remaining acceptance tracks

### A — Cross-video tab isolation

**Goal:** prove that tabs playing different videos can prepare concurrently without crossing video IDs, caption text, language/track preferences, acquisition routes, or fingerprints.

Required deterministic browser assertions:
- Open two real extension-enabled Chromium tabs with distinct fixture video IDs and distinct caption text.
- Start preparation in both tabs with overlapping capture windows.
- Navigate or close one tab while the other is still capturing.
- Observe both uploads at the actual FastAPI `/index/browser-transcript` boundary.
- Assert each upload has only its own video's transcript identity, language, generated/manual flag, route and SHA-256 fingerprint; neither tab receives the other's player response.
- Assert no unintended server-transcript fallback masks an exact-track failure.

Also cover inverse navigation order and tab closure while pending where the harness can make the race deterministic.

**Implementation added to PR #212:** `test_different_video_tabs_upload_only_their_own_transcript_identity` and `test_different_video_tab_navigation_does_not_poison_surviving_tab` launch the real unpacked extension in Chromium, use two distinct YouTube-origin fixtures with different captions and overlapping timed-text requests, and assert both exact FastAPI uploads, video IDs, route/track identity and independently recomputed fingerprints. They assert no server fallback. **Verified:** exact-source-head CI run #52502050960 and documentation-head CI runs #52521844004 / #52521839035 passed; the focused Windows lifecycle set passed 53 tests with the Playwright/Chromium cases executed. Live r4 additionally passed the same-video overlapping-preparation / Tab A navigation / Tab B completion path with real indexing. **Still pending:** explicit tab closure while a capture is pending.



**New implementation on the current PR #212 branch (acceptance pending):** `test_closing_tab_during_pending_capture_does_not_poison_surviving_video_tab` launches the real unpacked extension in Chromium with two different video tabs. Tab A's timed-text response is delayed, Tab B starts its own capture, and Tab A is closed while its request is pending. The service worker's `chrome.tabs.onRemoved` handler marks every flight owned by Tab A (including distinct track-preference flights) cancelled, aborts its active upload/fallback request controller, resolves the pending promise, suppresses any response callback to the removed tab, and leaves Tab B's state untouched; `handleIndexPreparation` checks cancellation after awaited work and before upload. The Node regression verifies both preference flights are cancelled/aborted while Tab B remains active. The test asserts the two flights existed before close, exactly Tab B's flight remains immediately afterward, then waits beyond Tab A's original response delay and asserts exactly one upload belongs only to Tab B, its fingerprint is independently recomputed, no server fallback occurred, and both flight maps are empty. This complements the existing navigate-away and concurrent different-video tests. **Still required:** green exact-head CI and local Windows execution.

### B — Fingerprint and revision convergence

**Goal:** verify duplicate and changed transcript revisions converge to the correct durable index revision.

Required deterministic assertions:
- Repeated upload of an identical browser transcript fingerprint reuses the ready index without replacing persisted index files.
- A changed fingerprint submitted while a worker is building updates the desired revision and prevents the old worker result from marking the job ready.
- The worker reconciles/rebuilds against the newest staged transcript revision and reports ready only when persisted provenance fingerprint equals the latest requested fingerprint.
- A changed fingerprint submitted after a previous job is ready queues a rebuild rather than silently reusing the previous browser-caption index.
- Concurrent duplicate submissions do not create competing per-video durable jobs.

Retain the existing test proving the readiness compare-and-swap rejects a stale fingerprint. PR #212 also adds service-level tests for identical ready-revision reuse without restaging/dispatch and a changed ready browser revision queuing a rebuild, alongside SQLite active-job coalescing and in-flight worker reconciliation.

**Implementation added to PR #212:** tests cover identical active fingerprint job coalescing, identical already-ready browser revisions returning without restage/requeue, a changed fingerprint after ready queueing a new rebuild, and worker reconciliation when a new browser revision arrives during a build. The existing stale-readiness compare-and-swap regression remains. **Verified:** exact-source-head CI run #52502050960 and local Windows full/focused suites passed; no additional race was exposed by these tests. r2 remains immutable.

### C — Durable interruption and restart

**Goal:** prove that abrupt worker-process termination does not create false readiness or silently strand a durable job.

Required assertions:
- A child worker process claims a durable browser-transcript job and is forcibly terminated at a controlled build boundary.
- The SQLite record survives with its original job ID, video ID and desired transcript fingerprint.
- A fresh store/backend process recovers the expired lease to `queued`; a live unexpired lease is never reclaimed.
- A replacement worker claims the same durable job, increments the attempt, and either reaches `ready` with matching persisted provenance or an explicit safe terminal failure.
- No stale worker can mark a newer revision ready after ownership/revision changes.
- Tests distinguish process-level job recovery simulation from any real interruption inside local embedding or FAISS directory publication.

Where practical, exercise the real worker service using injected deterministic build boundaries. Keep Windows directory publication and recovery protections fail-closed. Do not delete original stage backups or index backup directories to make a test pass.

**Implementation added to PR #212:** `test_killed_worker_process_recovers_same_sqlite_job_after_restart` kills the actual `_run_index_job` child process inside an injected worker-build boundary and verifies persisted SQLite lease recovery. A second parameterized subprocess regression kills the worker (1) inside a deterministic `embed_documents` boundary and (2) after actual FAISS `save_local` files plus metadata have validated in the staging directory but before the final publish rename. The replacement worker recovers the same job, re-embeds using deterministic test vectors, publishes a real FAISS directory, and verifies `ready`, valid index state and exact browser transcript fingerprint provenance. **Verified:** the three targeted subprocess recovery cases passed on local Windows; exact-source-head CI run #52502050960 also passed. The embedding vectors are test doubles, so this does not prove a process crash during the production Hugging Face model's own internal execution.

### D — Failure taxonomy and extension UX

**Goal:** verify failures surfaced by the extension are stable, actionable and safe.

Exercise these paths through the extension/browser harness where feasible:
- captions disabled;
- no captions in requested language / requested track not exposed;
- unsupported language or track variant;
- deleted, private or unavailable video;
- timed-text route unavailable;
- transcript-panel route unavailable or incomplete;
- browser capture timeout;
- backend offline / upload rejected;
- durable index worker failure.

For each scenario assert:
- stable error code at the relevant boundary;
- deterministic user-facing status/message;
- retry guidance only when retry is meaningful;
- exact-track requests fail closed and do not silently switch language or generated/manual variant;
- no provider traceback, internal filesystem path, raw response body, token, credential or secret appears in visible text.

Do not weaken the existing generic backend error redaction. Browser diagnostics may be preserved in restricted test/report fields but must not leak into ordinary user-visible UI.

**Existing safe-error implementation:** `buildBrowserCaptureError` uses fixed public messages for known error codes, normalizes unknown codes, and retains structured diagnostics separately. The raw diagnostic JSON is not appended to user-visible errors. Node regressions cover paths, bearer credentials, raw provider responses, tracebacks, route errors, disabled captions, unavailable video and timeouts. The exact-language no-caption Chromium test continues to prove fail-closed behavior and no server fallback.

**New A/D implementation on the current PR #212 branch (acceptance pending):** the extension now classifies a non-OK YouTube player playability status as `VIDEO_UNAVAILABLE`, recognizes the player's explicit `captionsDisabled` signal as `TRANSCRIPTS_DISABLED`, and bounds browser capture with a 75-second outer ceiling while retaining the shorter internal route/panel limits. This allows bounded panel discovery to complete without leaving a preparation flight pending forever. The content script now displays a validated stable `error_code` when the durable index worker reports `failed`. Real Chromium/FastAPI UI coverage exercises disabled captions, unavailable video, a 503 on the forced timed-text route (`REQUESTED_CAPTURE_METHOD_UNAVAILABLE`), a transcript-panel route that exposes no usable control (`NO_TRANSCRIPT_CONTROL`), an opened-but-empty transcript panel (`TRANSCRIPT_PANEL_INCOMPLETE`), and a forced browser capture timeout, backend upload rejection with a hostile diagnostic response, FastAPI offline, and a failed index-worker status (`INDEX_PREPARATION_FAILED`). Each case asserts the visible code/message is safe and exact-track failures perform neither a browser upload nor server-transcript fallback. The close-while-pending test is listed under A. **Still required:** exact-head CI and local Windows execution of the new Chromium matrix; do not close A or D before both pass.

## Global guardrails

- Keep the Phase 14.1 accepted 30/30 corpus, manifest, reports and staged transcripts unchanged.
- Preserve Phase 10.11 and Phase 11 baselines.
- Keep `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, chunk size `1000`, overlap `200`, retrieval and generation behavior unchanged.
- Do not add video-ID-specific behavior to force a pass.
- Keep browser acquisition, durable job lifecycle, persisted provenance/index integrity and answer-quality evaluation as separate evidence stages.
- Do not claim Urdu support; Urdu remains unverified.
- Do not alter or delete the old OneDrive Cloud Files recovery placeholder. The r2 report and namespace remain immutable.

## Completion / closure checklist

- [ ] A — Cross-video tab isolation passes deterministic Chromium/HTTP integration tests and local Windows execution.
- [x] B — Identical reuse and changed-fingerprint convergence pass deterministic service/SQLite tests and exact-source-head CI.
- [x] C — Abrupt worker-process interruption/restart and lease recovery pass; embedding/FAISS fault injection uses deterministic embedding doubles and is explicitly scoped as such.
- [ ] D — Full failure-code and safe extension-UX matrix passes through browser/extension-visible states.
- [ ] Full backend CI and real Chromium lifecycle CI pass on the final umbrella-PR head.
- [x] Fresh-namespace local Windows live indexing verification passed on r4; report preserved and stage restoration completed.
- [ ] Phase 14.2 runbook and roadmap reflect the final evidence and limitations.
- [ ] Issue #201 is closed only after evidence review confirms all applicable criteria are met.

A green deterministic CI suite alone does not substitute for real local embedding/FAISS or live browser evidence where those are specifically required.
