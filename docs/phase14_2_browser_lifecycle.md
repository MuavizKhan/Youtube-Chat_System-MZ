# Phase 14.2 — Browser caption and indexing lifecycle smoke

**Tracking:** [Issue #201](https://github.com/MuavizKhan/Youtube-Chat_System-MZ/issues/201)  
**Current implementation slices:** PR #204 (tab-scoped capture flights) and the Phase 14.2 browser smoke runner.  
**Namespace prefix:** `phase14-2-browser-lifecycle-`  
**First-run namespace:** `phase14-2-browser-lifecycle-20261227`

## Purpose

This smoke exercises the actual unpacked Chrome extension in Playwright Chromium against a local FastAPI backend. It does not call the chat/LLM endpoint.

It checks two browser paths:

1. A single-tab English auto-caption capture via `youtube_player_timedtext`.
2. A Hindi publisher-uploaded transcript-panel capture in two tabs showing the same video. Both tabs must start capture independently. Tab A then navigates to the YouTube home page while Tab B is still preparing; Tab B must still upload its own transcript successfully and the backend must reach a ready index.

For each accepted capture, the runner checks staged caption identity, persisted browser-caption provenance, transcript fingerprint, language and track type, ready index state, and repeat-index `ready/reuse` with unchanged persisted files.

The test videos are Phase 14.1 accepted cases U14-01 and U14-12. They are isolated under the Phase 14.2 namespace; the Phase 14.1 vector stores and job database are not used.

## Prerequisites

- Sync the repository to current `main`; extension version 1.5.26 or later must be present.
- Use the project's existing virtual environment.
- Install Playwright only if it is not already present:
  ```powershell
  .\.venv\Scripts\python.exe -m pip install -r requirements-phase14-automation.txt
  .\.venv\Scripts\python.exe -m playwright install chromium
  ```
- Close any older Phase 14.1 automation Chromium instance before starting the new runner. The script uses a distinct persistent Chromium profile and verifies the loaded extension version and immutable service-worker build identity.

## Run

In Terminal 1, start a fresh backend with a dedicated namespace and a temporary higher local request limit. The higher limit prevents two content-script pollers plus the smoke runner from turning this lifecycle test into an unrelated rate-limit test; it does not change any production default or RAG setting. Use a fresh namespace suffix for each independent run. For the first run, use the default below; for a later run use a new suffix such as `phase14-2-browser-lifecycle-20261227-r2`.

```powershell
$ErrorActionPreference = "Stop"
Set-Location -LiteralPath "C:\Users\Muaviz Khan\OneDrive\Desktop\All Projects\Youtube_Video_ChatSystem"

$env:RAG_INDEX_NAMESPACE = "phase14-2-browser-lifecycle-20261227"
$env:HF_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
$env:RATELIMIT_LIMIT = "60/minute"

.\.venv\Scripts\python.exe -m uvicorn Backend.app:app --reload --host 127.0.0.1 --port 8000
```

In Terminal 2, set the **same exact namespace**:

```powershell
$ErrorActionPreference = "Stop"
Set-Location -LiteralPath "C:\Users\Muaviz Khan\OneDrive\Desktop\All Projects\Youtube_Video_ChatSystem"

$env:RAG_INDEX_NAMESPACE = "phase14-2-browser-lifecycle-20261227"
$env:HF_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
$env:RATELIMIT_LIMIT = "60/minute"

.\.venv\Scripts\python.exe -m pytest -q tests/test_phase14_2_browser_lifecycle_smoke.py tests/test_extension_caption_ingestion.py tests/test_index_service.py tests/test_index_jobs.py tests/test_browser_transcript_ingestion.py

if ($LASTEXITCODE -ne 0) {
    throw "Phase 14.2 focused regression tests failed."
}

.\.venv\Scripts\python.exe scripts/phase14_2_browser_lifecycle_smoke.py --timeout-seconds 600 --poll-interval-seconds 1

if ($LASTEXITCODE -ne 0) {
    throw "Phase 14.2 browser lifecycle smoke failed. Preserve and inspect its timestamped report."
}
```

## Data and safety boundaries

- The runner requires a unique namespace beginning with `phase14-2-browser-lifecycle-`, the accepted multilingual embedding model, and chunk size/overlap 1000/200. Each fresh run must use a new suffix (for example, `phase14-2-browser-lifecycle-20261227-r2`); the runner refuses to reuse a namespace that already contains either test video index. Set exactly the same namespace in both PowerShell terminals.
- It writes only to the Phase 14.2 vector-store namespace and matching isolated SQLite index-job database.
- The two test video IDs have existing Phase 14.1 staged browser transcript files. The runner writes crash-recoverable hidden backups under `data/browser_transcripts/`, removes the original video-ID files while capturing, and restores the exact original bytes in a `finally` block after each run. Never manually delete or overwrite the Phase 14.1 staged files as a workaround.
- If the Python process is forcibly terminated and leaves hidden backup files, restore them without launching Chromium. Keep the Phase 14.2 backend running with the **same namespace that created the backup** and the same embedding model, so recovery can verify that each index worker has reached a terminal state. For example, for the first run:
  ```powershell
  $env:RAG_INDEX_NAMESPACE = "phase14-2-browser-lifecycle-20261227"
  $env:HF_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
  .\.venv\Scripts\python.exe scripts/phase14_2_browser_lifecycle_smoke.py --restore-staged-backups
  ```
  Use the namespace from the interrupted run's report or from the hidden backup directory; do not substitute a newer run suffix. Recovery checks every related backend job and restores files only after the job is `ready`, `failed`, or `missing`. If a job remains queued/building or the backend cannot be reached, the backup is left untouched. Once terminal state is confirmed, the runner atomically replaces the temporary Phase 14.2 staged capture with the preserved original Phase 14.1 bytes. If the backup belongs to a different namespace from the running backend, recovery refuses and leaves all files untouched.
- A new timestamped report is created for each run; existing reports are never overwritten.
- The report contains IDs, capture metadata, fingerprints, index status and safe extension diagnostics; it does not contain transcript text, cookies, timed-text URLs, or provider tokens.
- The persistent Chromium profile is retained under the system temporary directory, keyed by extension version and background build ID. This makes diagnostics reproducible and avoids stale-worker confusion.
- No `/chat` request is made, and there are no retrieval, generation, embedding, chunking, corpus or answer-quality changes.

## What this smoke does not close

This first browser smoke covers direct player capture, transcript-panel capture, same-video tab isolation under navigation, staged/indexed provenance and repeat-index reuse. It does not yet prove:

- two different videos in parallel tabs;
- simultaneous changed-fingerprint uploads and rebuild convergence;
- worker interruption during capture, staging, embedding or persistence followed by process restart;
- all stable caption/network/index failure codes and their rendered extension messages;
- multi-tab service-worker suspension/restart and extension update races.

These remain open acceptance work under issue #201. Phase 14.2 is not complete until every acceptance item in that issue is evidenced by deterministic regression tests and an appropriately scoped live report.

## Interpretation

A passing report proves only that the two selected public caption paths and the tested same-video tab-navigation race passed with this extension build and isolated backend namespace. It is not a claim of universal YouTube compatibility, Urdu support, or RAG answer factuality.
