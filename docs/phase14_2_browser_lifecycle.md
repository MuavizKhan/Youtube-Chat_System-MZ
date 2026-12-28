# Phase 14.2 — Browser caption and indexing lifecycle reliability

**Tracking issue:** [#201](https://github.com/MuavizKhan/Youtube-Chat_System-MZ/issues/201)  
**Merged prerequisite:** PR #204 — tab-scoped browser preparation flights  
**Implementation slices:** PR #206 (deterministic browser/SQLite regression tests) and PR #205 (live YouTube-to-index smoke)  
**Status:** In progress. The two PRs are complementary evidence layers; neither alone closes issue #201.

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

Use a fresh namespace for each independent run. The first-run namespace is shown below; for a later run use a new suffix such as phase14-2-browser-lifecycle-20261228-r2. Set the same namespace and model in both terminals.

### Terminal 1 — dedicated backend

```powershell
$ErrorActionPreference = "Stop"
Set-Location -LiteralPath "C:\Users\Muaviz Khan\OneDrive\Desktop\All Projects\Youtube_Video_ChatSystem"

$env:RAG_INDEX_NAMESPACE = "phase14-2-browser-lifecycle-20261227"
$env:HF_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
$env:RATELIMIT_LIMIT = "60/minute"

.\.venv\Scripts\python.exe -m uvicorn Backend.app:app --reload --host 127.0.0.1 --port 8000
```

The higher rate limit is local test-server configuration only; it is not a production default or a change to RAG behavior.

### Terminal 2 — focused regressions and live smoke

```powershell
$ErrorActionPreference = "Stop"
Set-Location -LiteralPath "C:\Users\Muaviz Khan\OneDrive\Desktop\All Projects\Youtube_Video_ChatSystem"

$env:RAG_INDEX_NAMESPACE = "phase14-2-browser-lifecycle-20261227"
$env:HF_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
$env:RATELIMIT_LIMIT = "60/minute"

.\.venv\Scripts\python.exe -m pytest -q tests/test_phase14_2_browser_lifecycle_smoke.py tests/test_extension_caption_ingestion.py tests/test_index_service.py tests/test_index_jobs.py tests/test_browser_transcript_ingestion.py
if ($LASTEXITCODE -ne 0) {
    throw "Phase 14.2 focused smoke-runner regressions failed."
}

.\.venv\Scripts\python.exe scripts/phase14_2_browser_lifecycle_smoke.py --timeout-seconds 600 --poll-interval-seconds 1
if ($LASTEXITCODE -ne 0) {
    throw "Phase 14.2 live browser smoke failed. Preserve and inspect its timestamped report."
}
```

The runner refuses to reuse a namespace that already contains either smoke video index. Use a new suffix rather than deleting prior evidence or reusing an occupied namespace. Preserve every timestamped report, including failed attempts.

### Restore after forced interruption

Run recovery without launching another Chromium capture. Use the exact namespace that created the hidden backup, not a newer run suffix:

```powershell
$env:RAG_INDEX_NAMESPACE = "phase14-2-browser-lifecycle-20261227"
$env:HF_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
.\.venv\Scripts\python.exe scripts/phase14_2_browser_lifecycle_smoke.py --restore-staged-backups
```

The runner checks every related backend job and restores only when the job is ready, failed or missing. If the backend cannot be reached or a job remains queued/building, it leaves the backup untouched. Do not manually restore, remove or edit these files.

## Current acceptance evidence and remaining work

| Area | Evidence provided by these slices | Still required for issue #201 |
|---|---|---|
| Same-video, two-tab navigation isolation | Existing PR #204 Node flight regression; PR #206 real Chromium + actual FastAPI upload fixture | Latest-head CI pass and broader tab/page lifecycle cases |
| Distinct acquisition routes and exact tracks | PR #205 live runner for English generated timed-text and Hindi publisher-uploaded panel tracks | Execute the live smoke and preserve its report |
| Persisted provenance and index reuse | PR #205 runner checks metadata/fingerprint and repeat-index file hashes | Execute the live smoke against the isolated local backend |
| Durable SQLite lease/revision behavior | PR #206 deterministic store-level tests | Real worker interruption/restart during staging, embedding, FAISS persistence and readiness finalization |
| Different-video and concurrent work | Existing unit coverage for portions of the flight-key behavior | Real-browser different-video tabs, active-tab switching and changed-fingerprint concurrent rebuild convergence |
| Extension/page lifecycle | The first deterministic same-video SPA navigation race | Delayed player/panel controls, page reload/close, extension service-worker suspension/restart and update races |
| Failure UX and safe diagnostics | Runner diagnostic redaction tests and fail-closed exact-track behavior | Full stable-code/actionable-message matrix for disabled/no captions, unsupported language, unavailable video, timeouts, HTTP 429, upload and worker failures |

The two PRs are enabling implementation and evidence tools, not a declaration that all acceptance criteria have passed. Keep issue #201 open until the live smoke report and the remaining browser, durable-worker and failure-UX criteria are reviewed against the issue.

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
