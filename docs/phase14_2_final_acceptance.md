# Phase 14.2 final acceptance tracker

**Tracking issue:** [#201](https://github.com/MuavizKhan/Youtube-Chat_System-MZ/issues/201)  
**Single umbrella PR:** [Phase 14.2: complete lifecycle acceptance matrix](https://github.com/MuavizKhan/Youtube-Chat_System-MZ/pull/212)  
**Branch:** `phase/14-2-final-acceptance-20261229`  
**Status:** Phase 14.2 implementation and A–D acceptance evidence are complete on the candidate code head `f04793de033f91d7b8d66ae4124aeab92e204563`: backend + Real Chromium CI, local Windows browser/durable tests, Node safety tests, and the fresh r6 live EN/HI browser-to-real-index smoke all passed. The runbook, tracker and roadmap were reconciled in documentation commit `6fd992beb55b4fd26990b802734d43061db21efb`; both PR and push CI runs on that documentation-updated head passed. Candidate extension identity is version `1.5.28`, background build `phase14-2-final-acceptance-20261229-r2`. PR #212 remains a draft pending final human review/readiness decision; Issue #201 remains open.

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

### Live r5 diagnostic — 2026-12-29

Report: `evaluation_reports/phase14_2_browser_lifecycle_smoke_20261229-171958_ee55cb62.json`

- English auto-generated `youtube_player_timedtext` case passed: 89 segments, `ready/create`, repeat `ready/reuse`, persisted files unchanged.
- Hindi publisher-uploaded `youtube_transcript_panel` case failed during same-video two-tab navigation-away preparation with `TRANSCRIPT_PANEL_TRACK_MISMATCH`, before transcript upload. The r5 report lacked the detailed diagnostic payload needed to identify the failing internal validation check.
- The English backend state was `ready`; Hindi remained `missing`. Both original staged files were restored and `stage_restore_pending=[]`.
- Preserve r5 as a partial diagnostic, not acceptance evidence. Do not infer a root cause or reuse its namespace.

### Live r6 smoke — 2026-12-30

Report: `evaluation_reports/phase14_2_browser_lifecycle_smoke_20261230-090749_81a29916.json`  
Namespace: `phase14-2-browser-lifecycle-20261229-r6`  
Loaded extension: `1.5.28` / `phase14-2-final-acceptance-20261229-r2`.

- `quality_passed=true`; 2 cases, 0 failures, no fatal error.
- EN auto-generated player timed-text: 89 segments / 9 chunks, fingerprint `39d30e4a347ddffc882c3762efed539193dac2a5167ff69d33456ff33aec4ae3`, index `ready/create`, repeat `ready/reuse`.
- HI publisher-uploaded transcript panel: 224 segments / 31 chunks, fingerprint `d6b007e9710ee6402a2009ef7716f3e3ae16d92d4f9de4c2cc92a8c85eacc451`, index `ready/create`, repeat `ready/reuse`.
- The Hindi same-video two-tab case observed overlapping preparation; Tab A navigated away and Tab B independently completed. Both captured fingerprints matched their pre-run staged backup fingerprints.
- Both repeat requests returned HTTP 200, persisted FAISS/index metadata files remained unchanged, backend terminal states were `ready`, and stage restore completed with `stage_restore_pending=[]`.
- Backend logs confirmed HTTP 202 browser-caption uploads, SentenceTransformers model loading, FAISS persistence and matching durable-job fingerprints.

This is fresh-namespace real local indexing evidence for the fixed EN/HI smoke pair, not universal YouTube compatibility or answer-quality evidence.

### Current-head Windows verification — 2026-12-30

On Windows / Python 3.14.7, implementation head `f04793de033f91d7b8d66ae4124aeab92e204563`:

- Smoke-runner and related focused modules: **129 passed**, 8 warnings.
- `tests/test_phase14_2_browser_lifecycle.py` + `tests/test_phase14_2_durable_lifecycle.py`: **25 passed**, 8 warnings. Playwright/Chromium tests executed successfully.
- `tests/extension_index_flights.test.cjs` + `tests/phase14_2_safe_browser_failures.test.cjs`: **9 passed**, 0 failures.

Warnings are the existing langchain-community and SlowAPI deprecations plus an SQLite ResourceWarning. No test failed.

### CI baseline after PR #211

Main CI run [#52349498830](https://github.com/MuavizKhan/Youtube-Chat_System-MZ/actions/runs/52349498830) passed both the backend test job and the Real Chromium extension lifecycle job on merge commit `2f4e23d0388ec321bb9e3e8af078ed862d7ca55a`.

PR #212 implementation-head CI passed both jobs on `f04793de033f91d7b8d66ae4124aeab92e204563`: Backend CI PR run [#52574965265](https://github.com/MuavizKhan/Youtube-Chat_System-MZ/actions/runs/52574965265) and push run [#52574961398](https://github.com/MuavizKhan/Youtube-Chat_System-MZ/actions/runs/52574961398). The backend job reported **1,831 passed, 1 skipped, 79 warnings**; the separate Real Chromium lifecycle job reported **15 passed, 8 warnings**. Documentation-updated head `6fd992beb55b4fd26990b802734d43061db21efb` also passed both jobs: PR run [#52720204296](https://github.com/MuavizKhan/Youtube-Chat_System-MZ/actions/runs/52720204296) and push run [#52720197632](https://github.com/MuavizKhan/Youtube-Chat_System-MZ/actions/runs/52720197632). The PR run reported **1,831 passed, 1 skipped, 79 warnings** in the backend job and **15 passed, 8 warnings** in the Real Chromium job.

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

**Implementation added to PR #212:** `test_different_video_tabs_upload_only_their_own_transcript_identity` and `test_different_video_tab_navigation_does_not_poison_surviving_tab` launch the real unpacked extension in Chromium, use two distinct YouTube-origin fixtures with different captions and overlapping timed-text requests, and assert both exact FastAPI uploads, video IDs, route/track identity and independently recomputed fingerprints. They assert no server fallback. **Verified on implementation head `f04793de`:** Backend and Real Chromium CI passed; the focused Windows browser + durable lifecycle suite passed 25 tests with Playwright/Chromium executed. Live r4 additionally passed the same-video overlapping-preparation / Tab A navigation / Tab B completion path with real indexing. **Verified:** the pending-tab-close regression passed exact-head CI and local Windows Playwright execution.



**New implementation on the current PR #212 branch (acceptance pending):** `test_closing_tab_during_pending_capture_does_not_poison_surviving_video_tab` launches the real unpacked extension in Chromium with two different video tabs. Tab A's timed-text response is delayed, Tab B starts its own capture, and Tab A is closed while its request is pending. The service worker's `chrome.tabs.onRemoved` handler marks every flight owned by Tab A (including distinct track-preference flights) cancelled, aborts its active upload/fallback request controller, resolves the pending promise, suppresses any response callback to the removed tab, and leaves Tab B's state untouched; `handleIndexPreparation` checks cancellation after awaited work and before upload. The Node regression verifies both preference flights are cancelled/aborted while Tab B remains active. The test asserts the two flights existed before close, exactly Tab B's flight remains immediately afterward, then waits beyond Tab A's original response delay and asserts exactly one upload belongs only to Tab B, its fingerprint is independently recomputed, no server fallback occurred, and both flight maps are empty. This complements the existing navigate-away and concurrent different-video tests. **Verified:** the pending-tab-close regression passed exact-head CI and local Windows execution.

### B — Fingerprint and revision convergence

**Goal:** verify duplicate and changed transcript revisions converge to the correct durable index revision.

Required deterministic assertions:
- Repeated upload of an identical browser transcript fingerprint reuses the ready index without replacing persisted index files.
- A changed fingerprint submitted while a worker is building updates the desired revision and prevents the old worker result from marking the job ready.
- The worker reconciles/rebuilds against the newest staged transcript revision and reports ready only when persisted provenance fingerprint equals the latest requested fingerprint.
- A changed fingerprint submitted after a previous job is ready queues a rebuild rather than silently reusing the previous browser-caption index.
- Concurrent duplicate submissions do not create competing per-video durable jobs.

Retain the existing test proving the readiness compare-and-swap rejects a stale fingerprint. PR #212 also adds service-level tests for identical ready-revision reuse without restaging/dispatch and a changed ready browser revision queuing a rebuild, alongside SQLite active-job coalescing and in-flight worker reconciliation.

**Implementation added to PR #212:** tests cover identical active fingerprint job coalescing, identical already-ready browser revisions returning without restage/requeue, a changed fingerprint after ready queueing a new rebuild, and worker reconciliation when a new browser revision arrives during a build. The existing stale-readiness compare-and-swap regression remains. **Verified on implementation head `f04793de`:** Backend and Real Chromium CI passed; the focused Windows browser + durable lifecycle suite passed 25 tests. No additional race was exposed by these tests. r2 remains immutable.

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

**Implementation added to PR #212:** `test_killed_worker_process_recovers_same_sqlite_job_after_restart` kills the actual `_run_index_job` child process inside an injected worker-build boundary and verifies persisted SQLite lease recovery. A second parameterized subprocess regression kills the worker (1) inside a deterministic `embed_documents` boundary and (2) after actual FAISS `save_local` files plus metadata have validated in the staging directory but before the final publish rename. The replacement worker recovers the same job, re-embeds using deterministic test vectors, publishes a real FAISS directory, and verifies `ready`, valid index state and exact browser transcript fingerprint provenance. **Verified on implementation head `f04793de`:** all three targeted subprocess recovery cases passed on local Windows as part of the 25-test browser + durable lifecycle run; Backend CI also passed. The embedding vectors are test doubles, so this does not prove a process crash during the production Hugging Face model's own internal execution.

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

**A/D implementation and verification on PR #212 implementation head `f04793de` (passed):** the extension now classifies a non-OK YouTube player playability status as `VIDEO_UNAVAILABLE`, recognizes the player's explicit `captionsDisabled` signal as `TRANSCRIPTS_DISABLED`, and bounds browser capture with a 75-second outer ceiling while retaining the shorter internal route/panel limits. This allows bounded panel discovery to complete without leaving a preparation flight pending forever. The content script now displays a validated stable `error_code` when the durable index worker reports `failed`. Real Chromium/FastAPI UI coverage exercises disabled captions, unavailable video, a 503 on the forced timed-text route (`REQUESTED_CAPTURE_METHOD_UNAVAILABLE`), a transcript-panel route that exposes no usable control (`NO_TRANSCRIPT_CONTROL`), an opened-but-empty transcript panel (`TRANSCRIPT_PANEL_INCOMPLETE`), and a forced browser capture timeout, backend upload rejection with a hostile diagnostic response, FastAPI offline, and a failed index-worker status (`INDEX_PREPARATION_FAILED`). Each case asserts the visible code/message is safe and exact-track failures perform neither a browser upload nor server-transcript fallback. The close-while-pending test is listed under A. **Verified:** exact-head Backend + Real Chromium CI passed, and the 25-test local Windows browser + durable lifecycle suite passed with Playwright/Chromium executing the failure matrix and pending-tab-close test.

## Global guardrails

- Keep the Phase 14.1 accepted 30/30 corpus, manifest, reports and staged transcripts unchanged.
- Preserve Phase 10.11 and Phase 11 baselines.
- Keep `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, chunk size `1000`, overlap `200`, retrieval and generation behavior unchanged.
- Do not add video-ID-specific behavior to force a pass.
- Keep browser acquisition, durable job lifecycle, persisted provenance/index integrity and answer-quality evaluation as separate evidence stages.
- Do not claim Urdu support; Urdu remains unverified.
- Do not alter or delete the old OneDrive Cloud Files recovery placeholder. The r2 report and namespace remain immutable.

## Completion / closure checklist

- [x] A — Cross-video and pending-tab-close isolation passed deterministic Chromium/HTTP integration tests, exact-head CI and local Windows execution.
- [x] B — Identical reuse and changed-fingerprint convergence passed deterministic service/SQLite tests, exact-head CI and local Windows execution.
- [x] C — Abrupt worker-process interruption/restart and lease recovery passed exact-head CI and local Windows execution; embedding/FAISS fault injection uses deterministic embedding doubles and is explicitly scoped as such.
- [x] D — Browser-visible failure-code and safe extension-UX matrix passed exact-head CI and local Windows Playwright execution; Node error/redaction tests also passed.
- [x] Backend CI and Real Chromium lifecycle CI passed on implementation head `f04793de`; documentation-updated-head CI remains the final integration check.
- [x] Fresh-namespace local Windows live indexing verification passed on r6; report preserved, fingerprints matched and stage restoration completed.
- [x] Phase 14.2 runbook and roadmap reflect the final evidence and limitations in documentation commit `6fd992beb55b4fd26990b802734d43061db21efb`; PR and push CI passed on that commit.
- [ ] Issue #201 is closed only after evidence review confirms all applicable criteria are met.

A green deterministic CI suite alone does not substitute for real local embedding/FAISS or live browser evidence where those are specifically required.
