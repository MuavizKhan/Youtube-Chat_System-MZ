# Phase 14.2 — Browser caption and indexing lifecycle reliability

**Tracking issue:** [#201](https://github.com/MuavizKhan/Youtube-Chat_System-MZ/issues/201)  
**Merged prerequisite:** PR #204 — tab-scoped browser preparation flights  
**Merged foundation:** PRs #205, #206, #209, #210 and #211.  
**Single completion PR:** [#212](https://github.com/MuavizKhan/Youtube-Chat_System-MZ/pull/212) — all remaining Phase 14.2 revisions stay in this umbrella PR.  
**Candidate extension identity in PR #212:** version `1.5.28`, background build `phase14-2-final-acceptance-20261229-r2`. **Status:** In progress. r2 and r4 are accepted live baselines. The PR now also contains A's real Chromium close-while-pending test and D's browser-visible failure matrix; both require exact-head CI and local Windows verification. The 75-second outer browser-capture bound is intentionally longer than bounded player/panel sub-operations so it does not pre-empt legitimate transcript-panel discovery.

## Purpose and evidence boundaries

Phase 14.1 established the accepted unseen-video indexing corpus. Phase 14.2 validates that the browser extension and backend preserve video, track and transcript identity through page navigation, concurrent tabs, uploads, durable jobs and recovery.

Keep these stages distinct in every test and report:

1. YouTube page/player discovery and exact-track selection.
2. Browser caption acquisition and HTTP upload.
3. Durable index-job creation, processing and recovery.
4. Persisted transcript provenance, fingerprints and index integrity.
5. RAG answer quality, which is separately tracked by [issue #203](https://github.com/MuavizKhan/Youtube-Chat_System-MZ/issues/203).

This is a browser/indexing reliability phase. It does not change retrieval, prompting, generation, embedding or chunking configuration, accepted corpus thresholds, or answer-quality criteria.

## Complementary implementation slices

### PR #206 — deterministic CI regression layer

The deterministic browser test in **tests/test_phase14_2_browser_lifecycle.py**:

- Starts the actual FastAPI application on an ephemeral localhost port.
- Loads the unpacked Manifest V3 extension into persistent Playwright Chromium.
- Serves deterministic YouTube-origin watch-page and JSON3 timed-text fixtures; it does not depend on live YouTube.
- Opens two tabs on the same video and exact track, delays the first tab's timed-text request, navigates that tab to another video, and verifies the second tab independently reaches the actual POST /index/browser-transcript route.
- Checks the upload's video ID, language, generated/manual flag, acquisition route, fixture caption text and SHA-256 fingerprint.
- Asserts navigation isolation at the observable upload boundary: only the independent tab uploads, and no server-transcript fallback occurs. The explicit VIDEO_CHANGED error code remains covered by the existing Node VM flight regression, which directly observes the tab-specific service-worker response.

Only durable index submission/status functions are replaced in this fixture. The FastAPI route, middleware, request validation, CORS, extension service worker, MAIN-world capture and browser HTTP upload remain real. This test does **not** create FAISS indexes or run embeddings.

**tests/test_phase14_2_durable_lifecycle.py** exercises SQLite store/service behavior: expired-lease recovery using a fresh store instance on the same database, preservation of a live lease, rejection of stale transcript revisions at readiness finalization, and startup dispatch of recovered work. These are deterministic store-level tests; they do not kill a separate OS worker during an embedding or FAISS persistence operation.

CI runs the full backend test suite and a separate **Real Chromium extension lifecycle** job. The Chromium job runs the deterministic fixture test, not the live smoke described below.

Focused local command:

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_phase14_2_browser_lifecycle.py tests/test_phase14_2_durable_lifecycle.py
```

Install the automation dependencies and Chromium first when needed:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-phase14-automation.txt
.\.venv\Scripts\python.exe -m playwright install chromium
```

### PR #205 — live browser and real-index acceptance layer

**scripts/phase14_2_browser_lifecycle_smoke.py** launches a persistent Chromium profile with the unpacked extension and connects it to a dedicated local FastAPI backend. It uses live public YouTube pages and real caption tracks:

- U14-01: English auto-generated captions through youtube_player_timedtext.
- U14-12: Hindi publisher-uploaded captions through youtube_transcript_panel.
- U14-12 in two tabs: both tabs begin preparation; Tab A navigates away while Tab B must independently finish capture and indexing.

For successful captures, the runner checks the staged capture identity, acquisition route, persisted browser-caption provenance, transcript fingerprint, metadata consistency, ready index state, and repeat-index ready/reuse with unchanged FAISS and metadata file hashes. It does not call /chat or an LLM provider.

**tests/test_phase14_2_browser_lifecycle_smoke.py** covers runner identity checks, backup/restore, interrupted-run recovery, diagnostic redaction and terminal-job restore gating. A green helper-test CI run does not mean that the live YouTube smoke has been executed.

## First live-smoke diagnostics (2026-12-28)

The first live report, `phase14_2_browser_lifecycle_smoke_20261228-112228_9326f067.json`, is preserved as a failed diagnostic run. It is not acceptance evidence:

- English generated timed-text capture, transcript provenance, persisted index and metadata validation succeeded. The repeat-index request incorrectly supplied an explicit `languages=["en"]`, which did not match the language-priority list persisted by the browser transcript job and caused a rebuild instead of a reuse response.
- Hindi publisher-uploaded transcript-panel capture and embedding completed (224 segments / 31 chunks). Publication failed at the final staging-directory rename with Windows `PermissionError: [WinError 5] Access is denied`. The traceback points to directory publication, not caption acquisition or embedding.
- The runner confirmed that both backend jobs were terminal and restored the original staged transcript bytes; no stage restore remains pending.

The follow-up hardens the two observed boundaries independently: bounded retries for transient access-denied directory renames, and a repeat-index request that omits `languages` so the backend honors the preferences recorded with the original index. It does not relax transcript identity, readiness, or file-hash checks.

### Windows directory publication

The index is still written and validated in a unique staging directory before it is published by a same-root directory rename. On Windows, transient access-denied errors from sync clients or real-time scanners are retried with a bounded backoff. If publication still fails, the worker fails closed; it must not report the index as ready. A repeated `WinError 5` in a OneDrive-synced checkout may indicate a persistent sync/antivirus/process lock. Preserve the report and backend traceback; for further isolation, run from a non-synced local checkout rather than deleting staging, backup, or index directories manually.

## Critical staging isolation boundary

The vector-store path and SQLite index-job database are namespaced by RAG_INDEX_NAMESPACE, but the raw staging directory is not. In Backend/rag_system/browser_transcripts.py, BROWSER_TRANSCRIPT_DIRECTORY resolves to the shared repository path:

```text
data/browser_transcripts/{video_id}.json
```

The PR #205 runner snapshots the existing U14-01 and U14-12 staged files, removes them temporarily to force fresh browser capture, and restores their exact original bytes after the associated jobs reach a terminal state.

**Run the live smoke serially.** Do not run another backend, Phase 14.1 intake, or another smoke process that captures or indexes U14-01 or U14-12 while this smoke is active. A unique vector-store namespace does not isolate those shared staging files. Never manually delete or overwrite the accepted Phase 14.1 staged files.

If the process is forcibly interrupted and hidden backups remain, keep the Phase 14.2 backend running with the exact namespace that created the backups and invoke the recovery command below. If the job is still queued/building or the backend is unavailable, the runner intentionally leaves the backup untouched. Older runner versions could leave an empty namespace directory after restoring a staged file, or when no original staged file existed; recovery now prunes only empty stale namespace directories automatically. Any non-empty or unenumerable directory from another namespace still blocks recovery and is preserved until its original namespace is checked. An empty directory placeholder that the filesystem refuses to remove (for example, a cloud-sync reparse-point directory) is left in place but does not block a new namespace, because no backup entries are visible; the runner does not hydrate, alter attributes on, or delete that placeholder.

## Live smoke procedure (Windows PowerShell)

Use a distinct namespace for deterministic regression tests and for every live smoke run. The test namespace is disposable test state; the live namespace must be empty before the backend starts. Set the same live namespace in the backend and smoke-runner terminals only. Never reuse a namespace that already contains an index or job database, and never delete an existing index to make a smoke run pass.

### Terminal 1 — dedicated backend

```powershell
$ErrorActionPreference = "Stop"
Set-Location -LiteralPath "C:\Users\Muaviz Khan\OneDrive\Desktop\All Projects\Youtube_Video_ChatSystem"

$liveNamespace = "phase14-2-browser-lifecycle-20261229-r5"
$vectorRoot = Join-Path $PWD "Backend\rag_system\vector_stores\experiments\$liveNamespace"
$jobDatabase = Join-Path $PWD "Backend\rag_system\index_jobs_$liveNamespace.sqlite3"
if (
    (Test-Path -LiteralPath $vectorRoot) -or
    (Test-Path -LiteralPath $jobDatabase) -or
    (Test-Path -LiteralPath "$jobDatabase-wal") -or
    (Test-Path -LiteralPath "$jobDatabase-shm") -or
    (Test-Path -LiteralPath (Join-Path $PWD "data\browser_transcripts\.phase14-2-restore\$liveNamespace"))
) {
    throw "The live namespace is already present. Choose a new suffix (r5, r6, ...) without deleting existing evidence."
}
Remove-Item Env:INDEX_JOB_DB_PATH -ErrorAction SilentlyContinue
$env:RAG_INDEX_NAMESPACE = $liveNamespace
$env:HF_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
$env:RATELIMIT_LIMIT = "60/minute"

.\.venv\Scripts\python.exe -m uvicorn Backend.app:app --reload --host 127.0.0.1 --port 8000
```

The higher rate limit is local test-server configuration only; it is not a production default or a change to RAG behavior.

### Terminal 2 — focused regressions and live smoke

```powershell
$ErrorActionPreference = "Stop"
Set-Location -LiteralPath "C:\Users\Muaviz Khan\OneDrive\Desktop\All Projects\Youtube_Video_ChatSystem"

$liveNamespace = "phase14-2-browser-lifecycle-20261229-r5"
$testNamespace = "phase14-2-browser-lifecycle-tests-20261229"
Remove-Item Env:INDEX_JOB_DB_PATH -ErrorAction SilentlyContinue
$env:RAG_INDEX_NAMESPACE = $testNamespace
$env:HF_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
$env:RATELIMIT_LIMIT = "60/minute"

.\.venv\Scripts\python.exe -m pytest -q tests/test_phase14_2_browser_lifecycle_smoke.py tests/test_extension_caption_ingestion.py tests/test_index_service.py tests/test_index_jobs.py tests/test_browser_transcript_ingestion.py
if ($LASTEXITCODE -ne 0) {
    throw "Phase 14.2 focused smoke-runner regressions failed."
}

Remove-Item Env:INDEX_JOB_DB_PATH -ErrorAction SilentlyContinue
$env:RAG_INDEX_NAMESPACE = $liveNamespace

.\.venv\Scripts\python.exe scripts/phase14_2_browser_lifecycle_smoke.py --timeout-seconds 600 --poll-interval-seconds 1
if ($LASTEXITCODE -ne 0) {
    throw "Phase 14.2 live browser smoke failed. Preserve and inspect its timestamped report."
}
```

The runner refuses to reuse a namespace that already contains either smoke video index. Use a new suffix rather than deleting prior evidence or reusing an occupied namespace. Preserve every timestamped report, including failed attempts.



### Live r3 namespace-collision diagnostic — 2026-12-29

The attempted r3 run is preserved at `evaluation_reports/phase14_2_browser_lifecycle_smoke_20261229-123009_51c21830.json`. It stopped during runner preflight with `quality_passed=false`, zero cases, and zero failed cases because `sCiG6rlk2Bc` already had a directory at `VECTOR_STORE_ROOT / video_id` inside `phase14-2-browser-lifecycle-20261229-r3`. In `_run()`, this check occurs before Chromium launch and before the runner snapshots either staged transcript; this report is a namespace-collision diagnostic, not a caption/indexing attempt or a product failure. The run reported no pending stage restore.

The runner's fail-closed check is intentional. Preserve the r3 directory and report; do not delete or reuse them. The five focused pytest modules in the recorded command do not reference either live smoke video ID, so the available source does not attribute the existing English index to that test command. The local logs do not establish which earlier process populated r3.

### Live r4 smoke — 2026-12-29

Report: `evaluation_reports/phase14_2_browser_lifecycle_smoke_20261229-130642_c0a7f341.json`

- `quality_passed=true`; two cases, zero failed cases, no fatal error.
- English auto-generated track, `youtube_player_timedtext`: 89 segments; exact browser transcript fingerprint matched the pre-run staged backup; index `ready/create`, repeat `ready/reuse`.
- Hindi publisher-uploaded track, `youtube_transcript_panel`: 224 segments; exact browser transcript fingerprint matched the pre-run staged backup; the two-tab same-video test observed overlapping preparation, Tab A navigated away, and Tab B completed; index `ready/create`, repeat `ready/reuse`.
- Both cases reported unchanged persisted FAISS/index metadata files after repeat reuse. Backend logs show each browser transcript upload was accepted with HTTP 202, the configured SentenceTransformers model was loaded, FAISS indexes were saved, and the jobs completed with the matching browser transcript fingerprint.
- Both backend states were terminal `ready`; the original staged transcript backups were restored, `stage_restore_completed=true`, and `stage_restore_pending=[]`.
- Extension identity loaded by Chromium matched the candidate: version `1.5.27`, background build `phase14-2-final-acceptance-20261229-r1`.

This closes the fresh-namespace live browser-to-real-index verification for the fixed EN/HI smoke cases. It does not replace the distinct-video concurrency fixtures or cover the outstanding tab-close and full failure-UX matrix.

### PR #212 A/D lifecycle implementation — 2026-12-29 (verification pending)

The candidate extension identity has advanced to version `1.5.28`, background build `phase14-2-final-acceptance-20261229-r2` so reports/diagnostics distinguish the new behavior from the previous candidate.

**A — Close a tab while its capture is pending:** `test_closing_tab_during_pending_capture_does_not_poison_surviving_video_tab` runs two different video tabs in real Chromium against the actual FastAPI browser-transcript route. Tab A's response is deliberately delayed; Tab B captures a distinct caption. Tab A is closed after its player capture begins. The new `chrome.tabs.onRemoved` handler cancels every flight owned by the removed tab, aborts any active browser-upload/server-fallback request controller, suppresses its late response callback, and leaves other tabs' flights active; the capture handler checks cancellation before browser-transcript upload. The test asserts two flights before close, only Tab B's flight immediately after close, then waits past Tab A's original response delay and asserts exactly one upload (Tab B), the expected video ID/caption/fingerprint, no server fallback, and both service-worker flight maps empty. This supplements the existing cross-video concurrency and navigation-away cases.

**D — Browser-visible failure matrix:** new fixtures drive actual extension UI status for explicit captions-disabled, generic non-playable and login-required private player responses, forced timed-text route HTTP 503, unavailable transcript panel with no control, incomplete transcript panel with no rows, bounded browser-capture timeout, HTTP upload rejection with hostile response text, backend offline, and index-worker failure. Each test checks a stable error code and actionable fixed public message; sensitive diagnostics/paths/tokens/tracebacks must not be visible. Exact track requests must fail closed without either a browser upload or server-selected transcript fallback. The content script now shows only a validated uppercase error code for durable worker failures.

The background worker classifies YouTube's explicit `captionsDisabled` and non-`OK` playability states, and wraps browser acquisition in a 75-second outer timeout. The existing internal timeouts remain; the outer ceiling is deliberately larger than the bounded panel/player sub-operations. Node tests separately continue to verify error normalization and redaction.

The new browser suite has been added to `tests/test_phase14_2_browser_lifecycle.py`. **Do not mark A/D accepted until the latest-head backend + Real Chromium CI and the local Windows Playwright run both pass.**

### Restore after forced interruption

Run recovery without launching another Chromium capture. Use the exact namespace that created the hidden backup, not a newer run suffix:

```powershell
$env:RAG_INDEX_NAMESPACE = "phase14-2-browser-lifecycle-20261229-r5"
$env:HF_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
.\.venv\Scripts\python.exe scripts/phase14_2_browser_lifecycle_smoke.py --restore-staged-backups
```

The runner checks every related backend job and restores only when the job is ready, failed or missing. If the backend cannot be reached or a job remains queued/building, it leaves the backup untouched. Do not manually restore, remove or edit these files.

## Current acceptance evidence and remaining work

The successful r2 live report is preserved as `evaluation_reports/phase14_2_browser_lifecycle_smoke_20261229-043027_aa8575b3.json`. It passed the English timed-text and Hindi transcript-panel live indexing cases, including repeat `ready/reuse`, unchanged original staged files and completed stage restoration. Main CI after PR #211 passed on `2f4e23d0388ec321bb9e3e8af078ed862d7ca55a`.

All new Phase 14.2 changes below are being developed in the single umbrella PR #212. Do not open a separate Phase 14.2 PR for an individual follow-up.

| Area | New PR #212 evidence | Remaining acceptance work |
|---|---|---|
| Same-video navigation isolation | Existing Node dispatcher regression; existing real Chromium same-video + FastAPI upload test; r2 live same-video tab A navigation / tab B success | Latest umbrella-PR CI and remaining page/service-worker lifecycle cases |
| Different-video tab isolation | Two Playwright tests: distinct concurrent video tabs upload distinct caption/fingerprint identities; second test navigates the delayed first tab away while the surviving different-video tab completes | Exact-head CI and local Windows execution; explicit close-while-pending case is still open |
| Fingerprint convergence | New SQLite tests cover identical active revision coalescing, post-ready changed fingerprint queueing a rebuild, and in-flight revision reconciliation before readiness | Exact-head CI; inspect any race exposed by the test suite |
| Durable process recovery | Child-process tests kill during the worker build boundary, inside deterministic embedding, and after actual FAISS staging/metadata validation before publish; restart recovers the same job and verifies valid persisted fingerprint provenance | Exact-head CI and local Windows execution; deterministic test embeddings are not a crash inside the production Hugging Face model |
| Real indexing/provenance | r2 live test used real SentenceTransformers embeddings and FAISS; repeat requests reused indexes | Any new persistence-changing fix needs a fresh isolated Windows namespace/report |
| Failure UX / diagnostic safety | New safe browser-capture error mapping; new Node test proves local paths, tokens and raw diagnostic text are not appended to public error/UI descriptions | Full browser-visible negative matrix for captions disabled/missing, unavailable video, route/timeout, backend/upload and worker errors |
| Extension lifecycle | Existing same-video race and new different-video concurrency regression | Delayed player/panel UI, page close/reload, service-worker suspension/restart/update scenarios where deterministic |

PR #212 exact-source-head CI run [#52502050960](https://github.com/MuavizKhan/Youtube-Chat_System-MZ/actions/runs/52502050960) passed the backend and Real Chromium jobs on code head `91b572290e94608b63eeba34cadcc9be18610d91`. Documentation-only head `b2517fc7726e0ab9a570325c37ce8d6ec1d7a7c4` also passed both jobs ([#52521844004](https://github.com/MuavizKhan/Youtube-Chat_System-MZ/actions/runs/52521844004), [#52521839035](https://github.com/MuavizKhan/Youtube-Chat_System-MZ/actions/runs/52521839035)). Local Windows validation on the code head passed the full suite (1,834 tests), focused lifecycle set (53 tests), smoke-runner/helper set (128 tests), and both Node suites (4 tests each). The r4 live smoke is now accepted; the latest report and tracker update are recorded above. The newest documentation/evidence head is undergoing CI, and A's explicit pending-tab-close test plus D's full browser-visible failure matrix remain open. Keep issue #201 open until every applicable acceptance item is satisfied.

## Guardrails

- Keep Phase 10.11 and Phase 11.0 manifests/reports unchanged.
- Keep the Phase 14.1 manifest, reports, accepted indexes and staged transcript bytes unchanged.
- Preserve every run report, including failures; use unique filenames and isolated RAG namespaces.
- Preserve the accepted embedding model sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 and chunk size/overlap 1000/200.
- Do not change retrieval, generation, answer-quality gates or production defaults to make lifecycle tests pass.
- Do not relax transcript identity, video ID, language, track-variant, acquisition-route, timeline or fingerprint validation.
- Do not add video-ID-specific production behavior or silently switch languages, track variants or acquisition routes.
- Urdu remains unverified until an actual publisher-uploaded Urdu-script track passes end-to-end verification.
- Captionless audio transcription remains out of scope pending a separate product, privacy and legal decision.
