# Phase 14.1 — Unseen-video generalization corpus

**Status:** Execution branch prepared; candidate intake and local acceptance pending.  
**Tracking:** [Issue #199](https://github.com/MuavizKhan/Youtube-Chat_System-MZ/issues/199)  
**Branch:** `phase/14-1-unseen-video-corpus-20261216`  
**Namespace:** `phase14-1-unseen-video-corpus-20261216`

## Objective

Build one reproducible corpus of **30 previously unregistered public YouTube videos**, with six reserve candidates, to test browser-assisted caption ingestion and indexing beyond the five registered benchmark videos and the Phase 11.0 smoke corpus.

This is an indexing/acquisition generalization phase. It does not create new gold-answer annotations or claim answer factuality. The frozen 43-case answer/source benchmark and Phase 11.0 smoke manifest must remain unchanged.

## Frozen selection matrix

| Dimension | Required selection |
|---|---:|
| English | 10 |
| Hindi | 10 |
| Arabic | 10 |
| Auto-generated captions | 5 per language |
| Publisher-uploaded captions | 5 per language |
| Short transcript timelines (≤ 600 s) | 3 per language |
| Medium transcript timelines (> 600 and < 1,800 s) | 4 per language |
| Long transcript timelines (≥ 1,800 s) | 3 per language |
| Education/tutorials | 5 total |
| Interviews/podcasts | 5 total |
| Science/technology | 5 total |
| Business/workplace | 5 total |
| News/explainers | 5 total |
| Culture/history/arts | 5 total |

Use at least 15 distinct channels, with no more than two videos from one channel. Include at least four speaking formats overall and at least two per language. Record accent/variety only when directly audible and reasonably identifiable; use `not_assessed` rather than infer identity or nationality.

Both browser capture routes must appear in the final indexed corpus:
- `youtube_player_timedtext`: ordinary timed-text retrieval from the active player.
- `youtube_transcript_panel`: captions captured from YouTube's rendered transcript panel.

Require at least two examples of each route per language. The extension now persists this distinction additively as `transcript_acquisition_method`; legacy indexes and older extension clients remain compatible.

## Candidate admission

A candidate is accepted only after all of the following are confirmed in the active YouTube player and extension:

1. The video is public, playable in the browser, not a live stream, and exposes a usable caption track.
2. The selected caption language and generated/manual variant match the target matrix. The extension's actual selected language is authoritative; it prefers English, Hindi, Urdu and Arabic in that order, so do not assume the selected language without inspecting the resulting index metadata.
3. The transcript caption timeline falls into the target class. Use caption timestamps, not advertised runtime.
4. The video ID is absent from `VIDEO_BENCHMARKS`, `phase11_0_unseen_video_smoke.json`, and the Phase 14.0 overview validation set (`YcAYmIFtA0o`, `OlLEyrOHiM8`).
5. Record video ID, title, channel name and ID, language, caption label, content domain, speaking format, verification date and notes.
6. Retain unavailable/rejected candidates in intake notes. Replace them only with a reserve candidate that fills the same matrix slot. Never silently substitute or relabel a failing case.

Do not copy or commit complete third-party transcript text. The corpus needs video identifiers, public metadata, caption-track facts, observed index metadata and reports—not redistributed transcript content.

## Local execution

### 1. Sync and verify the branch

From the repository root in PowerShell:

```powershell
git fetch origin
git switch phase/14-1-unseen-video-corpus-20261216
git pull --ff-only
git rev-parse HEAD
git status --short
```

### 2. Validate code and tests

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_browser_transcript_ingestion.py tests/test_indexing_metadata.py tests/test_extension_caption_ingestion.py tests/test_phase14_1_unseen_video_corpus.py -q
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m compileall -q Backend tests scripts
node --check chrome-extension/background.js
node --check chrome-extension/content.js
git diff --check
```

Do not start candidate intake with failing tests or a dirty tree.

### 3. Prepare the isolated backend and extension

Copy `evaluation_data/phase14_1_unseen_video_corpus.template.json` to `evaluation_data/phase14_1_unseen_video_corpus.json`. Fill all 30 target slots with verified candidate metadata and mark each as accepted only after the player/browser checks above. Set `manifest_status` to `ready_for_acceptance` only after the whole selection matrix is satisfied. Commit the ready manifest before running acceptance.

Set the namespace and frozen embedding model **before** starting the backend:

```powershell
$env:RAG_INDEX_NAMESPACE = "phase14-1-unseen-video-corpus-20261216"
$env:HF_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
.\.venv\Scripts\python.exe -m uvicorn Backend.app:app --reload --host 127.0.0.1 --port 8000
```

Reload the unpacked Chrome extension from this same checkout. Open each candidate in YouTube and allow automatic browser-caption capture/index preparation to finish. Do not proceed until status is ready and the selected language and caption type match. Inspect the experiment index's `metadata.json`; do not guess the capture method.

### 4. Run corpus acceptance

With the backend running and the committed ready manifest in the same checkout:

```powershell
$env:RAG_INDEX_NAMESPACE = "phase14-1-unseen-video-corpus-20261216"
$env:HF_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
.\.venv\Scripts\python.exe scripts/phase14_1_unseen_video_corpus.py
```

The runner processes all 30 cases serially. It validates index readiness, persisted FAISS files, transcript source and fingerprint, actual browser acquisition method, language, auto/manual status, timeline, embedding/chunking configuration and repeat-index reuse. For every case, a second `POST /index` must return `ready/reuse` and leave `index.faiss`, `index.pkl` and `metadata.json` unchanged.

The runner makes no Groq chat calls. Provider chat-token quotas are not part of this indexing corpus. It refuses the wrong namespace/model, a dirty checkout, an incomplete or imbalanced manifest, protected video IDs and report overwrites. Each attempt creates a timestamped report and preserves failures.

## Exit criteria

Phase 14.1 closes only when:
- all 30 distinct unseen videos complete successfully;
- language, track-type, timeline, domain and channel matrix passes;
- both browser acquisition methods are observed at least twice per language;
- all indexes have browser-caption source and valid transcript fingerprints;
- every second index request proves `ready/reuse` with unchanged persisted files;
- runner commit, manifest hash and effective configuration are preserved; and
- all reports, rejected candidates and final manifest are reviewed.

A passing corpus means **30 selected, caption-accessible videos passed this indexing corpus**. It does not imply all YouTube videos are captioned or that generated answers are factually correct.

## Out of scope

- Changes to the frozen 43-case suite or Phase 11.0 smoke manifest.
- Changes to accepted retrieval, embedding, chunking or answer-verification thresholds.
- Gold-answer creation or broad answer-quality claims.
- Urdu acceptance; it remains blocked until an actual publisher-uploaded Urdu-script caption track passes end-to-end.
- Audio transcription for videos without usable captions; this is a separate product, privacy and legal decision.

After Phase 14.1 passes, the Phase 14.2 work already described in the roadmap should exercise browser caption/indexing lifecycle reliability across this corpus.
