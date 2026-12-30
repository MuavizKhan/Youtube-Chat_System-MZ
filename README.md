# YouTube Video Chat System

A Chrome extension and FastAPI backend that let a user ask questions about a YouTube video's transcript. Answers are grounded in retrieved transcript chunks and include relevant timestamp ranges drawn from the strongest retrieved source segments; clickable timestamped source segments are also returned for navigation.

## Product flow

1. The user opens a YouTube video.
2. The extension detects the video ID and submits index preparation in the background while keeping the chat panel closed.
3. The backend creates a durable per-video index job, and one worker claims the job through SQLite lease coordination.
4. The worker fetches the transcript, creates timestamp-aware chunks and embeddings, and persists a per-video FAISS index.
5. The extension polls the durable status endpoint and shows whether the video is queued, preparing, ready, or failed.
6. The user opens the chat and asks questions. Chat only uses an already-valid index; it does not build an index as part of the question request.
7. Answers include relevant plain-text timestamp ranges plus source segments with clickable start/end timestamps.

## Architecture

```text
YouTube page
  └─ Chrome content script
       └─ Manifest V3 service worker
            ├─ POST /index       → prepare/reuse/rebuild index
            ├─ GET /index/{id}   → inspect index status
            └─ POST /chat        → retrieve + generate answer

FastAPI
  ├─ index_service.py  → job dispatch, recovery, worker lifecycle
  ├─ index_jobs.py     → durable SQLite state + worker leases
  ├─ indexing.py       → lifecycle policy, validation, safe persistence
  ├─ retrieval.py      → FAISS loading and retrieval
  └─ chain.py          → grounded answer generation
```

## API contract

### `POST /index`

Request:

```json
{
  "video_id": "Gfr50f6ZBvo"
}
```

Accepts a raw 11-character YouTube video ID or a supported YouTube URL. If the index is already valid for the requested language preferences, the endpoint returns `200` immediately. Otherwise it creates or reuses a durable background job and returns `202` without waiting for transcript/embedding work to finish.

To select a transcript language explicitly (for example, Arabic captions), send an ordered `languages` list:

```json
{
  "video_id": "fAd2nKfrDB8",
  "languages": ["ar"]
}
```

Supported codes are `en`, `hi`, `ur`, and `ar`. The list order defines transcript preference. When an existing valid index was built with a different preference list, the service queues a rebuild and records that preference in index metadata instead of silently reusing the old-language index. If another active index job for the same video has conflicting language preferences, the endpoint returns `409 index_language_conflict`; retry after that job finishes. Omitting `languages` keeps the English-first preference for new indexes and reuses any existing valid index regardless of its transcript language.

Queued response (HTTP 202):

```json
{
  "video_id": "Gfr50f6ZBvo",
  "state": "queued",
  "action": "create",
  "ready": false,
  "job_id": "7c7d9d2d..." 
}
```

Ready response:

```json
{
  "video_id": "Gfr50f6ZBvo",
  "state": "ready",
  "action": "create",
  "ready": true,
  "job_id": "7c7d9d2d..."
}
```

The action is one of `create`, `reuse`, or `rebuild`. Queued/building responses include a durable `job_id` for request tracing; clients should continue using `GET /index/{video_id}` for readiness polling.

### `GET /index/{video_id}`

Returns the current state: `missing`, `queued`, `building`, `ready`, `invalid`, `stale`, or `failed`, plus the recommended lifecycle action, a `ready` boolean, and the active/latest `job_id` when one exists.

`queued`, `building`, and `failed` are persisted in SQLite, so multiple FastAPI worker processes on the same shared filesystem observe the same job state. A worker lease expires and can be reclaimed after a process failure.

### `POST /chat`

Request:

```json
{
  "video_id": "Gfr50f6ZBvo",
  "question": "What is the main point of this video?"
}
```

Targeted questions return the final answer synchronously. Explicit full-video
summary requests are accepted as durable jobs and return HTTP `202`:

```json
{
  "job_id": "32-character-job-id",
  "video_id": "Gfr50f6ZBvo",
  "status": "queued",
  "poll_url": "/chat/jobs/32-character-job-id"
}
```

Poll `GET /chat/jobs/{job_id}` until `status` is `completed` or `failed`.
Completed jobs include the normal chat response in `result`. The Chrome
extension performs these short status checks automatically; it does not hold
one background message open for the entire summary.

For Groq Free, the backend uses a persistent SQLite token-reservation ledger,
reconciles it with Groq's token-limit and Retry-After response headers, and
spaces model calls to stay within the configured TPM budget. Whole-video
summaries run in a durable worker and may take longer while the organization's
token window resets. The Free Plan daily token/request caps remain provider
limits and are reported separately when exhausted. See
[Phase 13 overview and quota orchestration](docs/general_video_answer_quality.md).

Chat requires the index to be ready. If preparation is queued or running, the API returns `409 index_not_ready`; if preparation has failed, it returns `503 index_preparation_failed`; missing/invalid/stale indexes return `404 video_not_indexed` until `POST /index` is requested.

## Browser-assisted caption ingestion

The extension first reads caption tracks exposed by the active YouTube player in the user's browser. It sends timestamped caption segments to the local backend, where the existing indexing pipeline creates the same FAISS index used by chat. This avoids relying exclusively on the backend machine's IP for YouTube transcript requests. If browser caption extraction is unavailable, the backend transcript library remains a fallback. A backend IP block is reported distinctly rather than being mislabeled as a video with no captions. The official YouTube Data API caption download methods require OAuth authorization with permission to edit the video, so they are not a general transcript API for arbitrary public videos.

Browser-staged caption files are persistent local cache entries under `data/browser_transcripts/` and are ignored by Git. The current backend does not apply an automatic expiry policy; the explicit discard helper is not part of the normal successful indexing path. Treat these files as transcript content and preserve them while a job/retry/recovery may need them. Browser uploads are bounded separately from normal chat/feedback request bodies (16 MiB, 100,000 segments, and 1.5 million caption characters). Videos that are private, unavailable, blocked in the user's browser, or have no usable caption track still need an audio-transcription fallback; this caption-ingestion path does not claim to solve those cases automatically.

## Transcript language selection and verification

Indexing prefers English captions, then falls back to Hindi, Urdu, and Arabic (in that order) when English is unavailable. The default embedding model is multilingual so English questions can search transcripts in these languages. Live end-to-end acceptance has verified English, Hindi, and Arabic caption paths. Urdu remains unverified against an actual publisher-uploaded Urdu-script caption track; although `ur` can be supplied as a language preference, do not describe Urdu as validated end-to-end support until that track passes. Videos without captions in a usable language may still fail to index.

The embedding model is recorded in each index metadata file. Changing HF_EMBEDDING_MODEL makes indexes built with a different model stale; do not change the production model merely to run an experiment. Use the isolated namespace workflow below to compare models without overwriting the baseline indexes.


### Isolated embedding-model experiments

Use RAG_INDEX_NAMESPACE when evaluating an alternative embedding model. The namespace puts FAISS indexes under `Backend/rag_system/vector_stores/experiments/<namespace>` and gives index-job coordination a separate SQLite database. Leaving the namespace empty preserves the existing production paths. Namespace names must be 1-64 letters, digits, underscores, or hyphens and begin with a letter or digit.

From PowerShell at the repository root, set the namespace and candidate model **before starting the backend or evaluation process** (configuration is read at import time):

```powershell
$env:RAG_INDEX_NAMESPACE = "experiment-bge-m3"
$env:HF_EMBEDDING_MODEL = "BAAI/bge-m3"
.\.venv\Scripts\python.exe -m uvicorn Backend.app:app --reload
```

Stop any other local backend using the same port first. Request index preparation for the benchmark videos while this process is running; then run the evaluation in a process with the same two environment variables. Do not point an experiment at `vector_stores` without the `experiments/<namespace>` segment.

When finished, close the experiment process and clear its variables before returning to the baseline configuration:

```powershell
Remove-Item Env:RAG_INDEX_NAMESPACE
Remove-Item Env:HF_EMBEDDING_MODEL
```

The experiment changes the index location and the embedding model, but leaves chunk size, overlap, retrieval settings, evidence annotations, and quality thresholds unchanged. Record the baseline report before comparing candidate results.

## Local development

### Backend

Create a project-root `.env` based on [`.env.example`](.env.example), including the Hugging Face settings required by the configured inference provider.

Install dependencies in your virtual environment, then run:

```powershell
.\.venv\Scripts\python.exe -m uvicorn Backend.app:app --reload
```

Useful endpoints:

- `http://127.0.0.1:8000/health`
- `http://127.0.0.1:8000/ready`
- `http://127.0.0.1:8000/docs`

### Phase 13 whole-video acceptance on Groq Free

The quota-aware overview path is covered by a durable job endpoint. After the
backend and extension are updated, run the checked-in acceptance script from
the repository root:

```powershell
.\scripts\phase13_free_plan_overview_acceptance.ps1
```

It submits the seven-point whole-video request, polls the durable job until
completion, and then checks claim-audit status, full timeline coverage,
verified point count, and actual end-cap representation. It does not weaken
the answer-quality gates if the job cannot complete.

### Chrome extension

1. Open `chrome://extensions`.
2. Enable Developer mode.
3. Choose **Load unpacked** and select the `chrome-extension` directory.
4. Start the local backend.
5. Open a YouTube video. The extension prepares its index while the chat remains closed.

The extension currently targets the local development backend at `http://127.0.0.1:8000`. The backend URL is centralized in `chrome-extension/config.js`; change that value and review `manifest.json` host permissions before any hosted release.

### Containerized backend — local persistent profile

The repository includes a single-host Docker Compose profile with named volumes for application state, FAISS indexes and browser transcript staging. Compose reads `.env` at runtime, so create it before the first preflight when it is not already present:

```powershell
if (-not (Test-Path -LiteralPath ".env")) {
    Copy-Item .env.example .env
}
notepad .env
```

Set a real provider credential in `.env` (the example contains placeholders), then run the profile:

```powershell
docker compose config --quiet
docker compose up --build -d
docker compose ps
docker compose logs -f backend
```

Keep `.env` local and never commit or share it. `.dockerignore` excludes it from the image build context; Compose still reads it as runtime configuration.

The host API is published only on `127.0.0.1:8000`. The profile sets `APP_ENV=development`, has no API authentication or tenant isolation, and is supported only for one user on a trusted local machine. Do not change the binding to `8000:8000`, attach the container to a shared network, or expose the service to a LAN/public interface.

State is separated into three local Docker named volumes: `app_state` for index/chat/provider-quota/feedback SQLite files and WAL state, `vector_stores` for FAISS indexes, and `browser_transcripts` for staged captions and Phase 14.2 restore backups. The image build context is allowlisted to `requirements.txt` and `Backend/`; local `.env`, transcripts, databases, tests, reports, browser profiles and evaluation data are not sent to the Docker build context.

Use `docker compose stop` or `docker compose down` to stop/remove the container while preserving named volumes. **Do not use `docker compose down -v` or `docker volume prune`** unless you deliberately intend to destroy all persisted application state after an approved backup. A named volume is persistence, not a backup. SQLite-consistent backup/restore, migration from an existing non-Docker checkout, metrics and rollback are still Phase 14.3 acceptance items. This profile is not a production deployment.

## Phase 8: RAG quality and source UX

Phase 8 begins tightening the user-facing trust contract around retrieved evidence:

- The user-facing answer remains grounded in retrieved transcript evidence, with accidental internal source scaffolding stripped defensively.
- Model output is defensively sanitized so accidental internal source labels do not leak into the user-facing answer.
- Video sources are shown as distinct, labeled controls with clean timestamps for easier evidence navigation.
- Regression tests cover the new grounding contract and output sanitization.

The focus of this phase is retrieval quality, grounded answers, and evidence usability before moving into broader deployment architecture.

## Phase 8 — Context-aware retrieval

The next Phase 8 slice expands strong retrieval hits with a small, chronological neighborhood of transcript chunks. The expansion is bounded and configurable so follow-up or multi-part questions can receive nearby evidence without allowing prompt/context growth to become unbounded.

- RAG_CONTEXT_EXPANSION_CHUNKS controls the number of adjacent chunks added on each side of a retrieved anchor (default 1).
- RAG_CONTEXT_MAX_CHUNKS caps the final retrieved context (default 12).
- Anchor chunks are preserved, duplicates are removed, and the final context is returned in chronological order.

This improves continuity for questions that depend on what was said immediately before or after a retrieved passage while keeping the existing FAISS/MMR/lexical retrieval strategy intact.

## Phase 8 — Answer-quality evaluation

The next Phase 8 slice strengthens the deterministic RAG evaluation harness. The live end-to-end evaluator now checks not only the answer text but also the evidence provenance returned by the RAG chain.

- Answerable cases must have retrieved evidence and at least one valid source segment.
- Unanswerable cases must not return retrieved evidence or source segments.
- Source counts, video identity, timestamps, and duration metadata are validated.
- These checks run without another model call, so CI can enforce the contract without consuming inference quota.

The evaluator remains a regression harness rather than a claim of semantic faithfulness; human or model-based evaluation is still needed for deeper answer correctness.

## Phase 8 — Retrieval quality benchmarking

The next slice turns the retrieval regression suite into an explicit quality benchmark with machine-readable metrics and hard thresholds.

- must_retrieve_recall measures how often the 11 required retrieval cases return evidence.
- must_not_retrieve_rejection_rate measures whether the unrelated control case stays empty.
- strict_pass_rate combines the strict positive and negative retrieval contracts.
- strict_max_best_distance records the worst best-match distance for required retrieval cases and keeps it within the existing MAX_DISTANCE contract.
- The JSON evaluation summary includes benchmark metrics, thresholds, and explicit benchmark failures so regressions are visible in CI or manual evaluation output.
- The benchmark remains deterministic and model-free. It does not claim semantic relevance without labeled ground-truth chunks or human/model judgments.

The live evaluator can be run with: python -m Backend.rag_system.evaluation --json

A non-zero exit code indicates either a per-case retrieval regression or a failed benchmark threshold.


## Phase 8 — Gold-evidence retrieval evaluation

This slice moves the retrieval benchmark from "did anything come back?" to "did the retrieved evidence contain the concepts required by the question?"

- `Backend/rag_system/gold_evidence.py` stores human-curated evidence groups for Q01-Q10 using transcript phrases rather than chunk IDs, so the annotations survive chunking changes.
- The annotations were calibrated against the available transcript text for the benchmark video; alternatives are included where automatic-transcript wording varies. The reference transcript used during calibration is the [published transcript copy](https://youtubetotranscript.com/transcript?current_language_code=en&v=MdeQMVBuGgY).
- Each evidence group may contain alternative phrases for the same concept, and each question defines the minimum evidence-group coverage required to pass.
- The **raw-anchor gold benchmark** keeps context expansion disabled and reports Hit@K, evidence-group coverage, MRR, and Precision@K. It is intentionally diagnostic: it tells us how much of the required evidence is found by the initial retrieval anchors.
- The **production-context gold benchmark** scores the final expanded context used by the answer-generation pipeline. It reports evidence presence, mean evidence-group coverage, mean relevance ratio, and case pass rate. This is the evaluator's quality gate because the production system intentionally uses bounded adjacent-context expansion.
- Q11 is evaluated separately by the timestamp-grounded benchmark in Part 6.
- Both gold benchmarks are deterministic and model-free; neither is a semantic-faithfulness judge.

The JSON evaluation summary exposes both `gold_benchmark` (raw-anchor diagnostic) and `gold_context_benchmark` (production-context gate). The evaluator exits non-zero when the production-context gold benchmark or another hard benchmark violates its thresholds.


## Phase 8 — Retrieval fusion improvement

The observed live benchmark showed that semantic retrieval could find the right section only after adjacent-context expansion, while lexical evidence was appended behind semantic results even when it contained exact transcript terminology. This follow-up adds Reciprocal Rank Fusion (RRF) to the semantic + lexical retrieval merge:

- semantic and lexical score scales are not compared directly;
- each branch contributes according to rank using configurable `RAG_RRF_K` (default `60`);
- chunks supported by both semantic and lexical retrieval receive combined rank evidence;
- the existing FAISS distance contract remains unchanged for downstream gating;
- production context expansion remains bounded and unchanged.

This addresses a real ranking weakness rather than relaxing the gold thresholds merely to make the benchmark green.

## Phase 8 — Query-aware hybrid retrieval correction

The live benchmark showed a second retrieval weakness after RRF was introduced: the full conversational question could dilute the embedding signal with speaker attribution and question boilerplate. At the same time, lexical matching treated those generic words as evidence.

The retrieval path now:

- preserves the original question;
- creates a deterministic content-focused query variant;
- retrieves both semantic variants and rank-fuses them with RRF;
- uses content-aware lexical retrieval with lightweight inverse-document-frequency weighting;
- gives stronger weight to rare domain terms and adjacent phrase matches;
- keeps lexical fallback conservative so weak common-word matches do not bypass the semantic evidence gate.

This is a general retrieval improvement. It does not contain benchmark-specific answer phrases, lower evaluation thresholds, or change the production context limit.

The distinction is important: the original query preserves conversational intent, while the focus query improves recall for transcript wording when the same intent is expressed with different language.

## Phase 8 — Evidence-query decomposition and lexical facet fusion

The production benchmark showed that multi-facet questions could still miss evidence that was already present in the index. Increasing semantic and context capacity improved coverage, but the remaining gaps clustered around different evidence dimensions such as financial causes, policy constraints, operational challenges, and brand/marketing details.

The next retrieval slice changes the strategy from generic facet expansion to **evidence-query decomposition**:

- The original user question remains a semantic query so conversational intent is preserved.
- A deterministic content-focused query remains available to recover transcript wording hidden by speaker/question boilerplate.
- Dense questions are classified by broad intent signals such as failure/reasons, challenges/operations, policy/governance, brand/marketing, or business/corporate topics.
- Three compact facet queries are then planned for the detected intent. The facet vocabulary is generic evidence language, not benchmark-specific answer text.
- Each facet is embedded independently rather than appended into one oversized semantic query.
- The lexical retriever now runs against the same facet queries, not only the original user question. This is important because exact transcript terminology such as financial/policy/operational/marketing language can be present even when the user's wording is different.
- Semantic facet rankings and lexical facet rankings are each fused independently with RRF, then combined through the existing semantic+lexical RRF path.
- Existing distance gates, evidence gates, diversified anchor selection, and bounded context expansion remain unchanged.

This keeps the strategy deterministic and free of an additional LLM call while making the retrieval system explicitly search for several possible evidence dimensions of a dense question.

The dense capacity defaults remain:

- `RAG_DENSE_SEMANTIC_K=24`
- `RAG_DENSE_SEMANTIC_FETCH_K=32`
- `RAG_DENSE_ANCHOR_LIMIT=16`
- `RAG_DENSE_CONTEXT_MAX_CHUNKS=16`

The end-to-end diagnostic now exposes the planned lexical facet queries and their per-query results in addition to the semantic stages, so failures can still be localized without changing production benchmark thresholds.

## Phase 8 — Soft facet evidence reranking

The hard facet-anchor routing experiment showed that mandatory per-facet quotas can over-prioritize weak facet candidates and reduce overall evidence quality. This iteration keeps the global hybrid ranking as the primary signal, applies a conservative soft facet bonus, and adds a tightly capped reserve pass: up to two candidates already present in the fused pool can be promoted from strong source-level facet rankings. Unlike hard quotas, the reserve does not require every facet to contribute an anchor.

The dense-question retrieval path now:

- preserves the global semantic+lexical fused ranking as the primary ranking signal;
- applies a bounded rank-based facet bonus with diminishing returns across multiple facets;
- keeps source-level semantic and lexical facet rankings available to the anchor selector;
- allows up to two strong facet-supported candidates, within the top three anchor budgets globally, to replace lower-ranked anchors when transcript-region spacing permits;
- leaves simple questions on the existing ranking path;
- leaves distance gates, evidence gates, semantic/lexical capacity, and context bounds unchanged.

Default:

- `RAG_DENSE_FACET_RERANK_WEIGHT=0.5`

A value of `0` disables the soft facet bonus. The diagnostic output exposes both the original hybrid ranking and the softly reranked candidate list so changes in anchor selection remain inspectable.

The strategy label is `question_aware_soft_facet_rerank`.

## Phase 8 — Focused policy-change evidence facet

The Q09 diagnostic showed two separate retrieval weaknesses: the required policy-change evidence was not recovered by the semantic path, while lexical retrieval could surface it only after global fusion. The earlier experiment broadened the generic `policy_governance` facet with change-oriented vocabulary, but that global change perturbed rankings for other dense questions.

The current retrieval path keeps `policy_governance` unchanged and adds a separate `policy_change` facet only when the question is explicitly policy/government/regulation oriented.

The focused facet contains generic change vocabulary:

- `policy changes`
- `regulatory changes`
- `rules`
- `regulations`

The focused facet participates in the same semantic retrieval, lexical retrieval, RRF fusion, soft facet reranking, anchor selection, and bounded context expansion already used by dense questions.

No benchmark-specific chunk IDs, threshold relaxation, or hard-coded answer text is added. Regression tests verify that policy questions receive the focused facet, non-policy dense questions do not, the original governance facet remains unchanged, and lexical retrieval can surface policy-change evidence.

## Phase 8 — Dense anchor context headroom

The focused Q06/Q09 retrieval diagnostic showed that useful evidence could reach the hybrid ranking but still be dropped by dense-question anchor selection because the anchor budget filled the entire final context capacity.

The dense retrieval budget now reserves room for bounded context expansion:

- `RAG_DENSE_ANCHOR_LIMIT` defaults to `12` while `RAG_DENSE_CONTEXT_MAX_CHUNKS` remains `16`, leaving headroom for nearby transcript evidence.
- `RAG_DENSE_ANCHOR_MIN_CHUNK_GAP` defaults to `2`, allowing adjacent complementary chunks to survive the diversity pass when they are genuinely near a strong anchor.
- Simple-question retrieval keeps the existing diversity gap of `3`.
- No gold-question phrases, chunk IDs, or benchmark-specific routing are added.

The change targets evidence-selection capacity and context expansion rather than changing the embedding model, evidence thresholds, or gold annotations.

## Phase 8 — Evidence-diversified anchor selection

The evidence-gap diagnostics showed that the remaining failures were often retrieval-selection failures: the indexed transcript contained the required evidence, but a bounded anchor budget could concentrate on neighboring chunks from one transcript region. For evidence-dense questions, the retriever now selects anchors in two passes:

- first prefer high-ranked chunks separated by a small transcript chunk gap, so multiple regions can survive the anchor budget;
- then fill any remaining slots using the original ranking, so compact evidence regions are not discarded;
- simple factual questions keep the existing ranking behavior;
- the final RAG_CONTEXT_MAX_CHUNKS bound and evidence gates remain unchanged.

This change targets evidence coverage without using benchmark-specific phrases or question IDs. The diagnostics remain available to verify whether the diversified anchors reach the required evidence groups.


## Phase 8 — End-to-end retrieval diagnostics

The retrieval-gap diagnostics showed that the remaining gold-evidence failures could occur at several different stages. The diagnostic evaluator now traces selected gold chunks through the complete production retrieval path:

- raw FAISS candidates before MMR;
- per-query semantic MMR results;
- semantic-variant RRF;
- lexical retrieval;
- semantic + lexical hybrid RRF;
- diversified anchor selection;
- final context expansion.

For each gold candidate it reports stage ranks and classifies the first observed failure as candidate generation, MMR, fusion, anchor selection, or context selection. This instrumentation does not change production retrieval or benchmark thresholds.

Run a focused diagnostic for the benchmark questions with:

python -m Backend.rag_system.evaluation MdeQMVBuGgY --diagnose Q04 Q05 --json

The focused JSON output can be redirected to a small file for inspection without scrolling through the full regression benchmark.


## Phase 8 — Timestamp-grounded temporal evaluation

Part 6 adds a temporal evidence benchmark for Q11, which asks where Kingfisher Airlines is discussed and what is covered in those sections.

- `Backend/rag_system/temporal_evidence.py` defines chapter-level gold windows for the benchmark video `MdeQMVBuGgY`: **01:07:20–01:35:00** (“Rise & Fall of Kingfisher Airlines”) and **01:59:31–02:16:12** (“Turmoil at Kingfisher Airlines”).
- These are coarse chapter intervals taken from the [published video chapter list](https://socialcounts.org/youtube-video-live-view-count/MdeQMVBuGgY), not word-level or manually verified sentence boundaries. A retrieved chunk is considered temporally relevant only when its timestamp interval overlaps a gold window and its transcript text matches that section’s curated topic phrases.
- The benchmark evaluates raw top-k retrieval anchors with context expansion disabled, and reports temporal Hit@K, section-window coverage, MRR, timestamp-bound validity, and source-video identity validity.
- Missing, non-finite, negative, reversed/zero-length timestamps and sources from a different video cannot earn temporal relevance. The evaluator fails if any retrieved top-k result has invalid timestamp metadata or the wrong video identity.
- `Backend/rag_system/benchmark_registry.py` is the declarative manifest for the current pilot. It records the video ID/URL, benchmark label, transcript language, transcript source, question IDs, gold-evidence cases, temporal cases, and annotation source URLs.
- The Kingfisher entry is currently the only configured benchmark. For an unknown video ID, evaluation returns `benchmark_configuration.status = "not_configured"`, does not run the Kingfisher question set against the unrelated transcript, does not load its vector store, and exits non-zero instead of treating an empty suite as a pass.
- The Q01–Q13 questions and their expectations are scoped to the registered video. Future entries must provide their own question cases and expectations rather than reusing IDs globally.
- This is a deterministic section-level retrieval benchmark. It does not claim word-level timestamp precision, answer faithfulness, or that the answer's prose accurately summarizes the section.

The machine-readable JSON summary includes `temporal_benchmark`; the evaluator exits non-zero if its thresholds fail. Real-video retrieval quality still needs a smoke run against the indexed benchmark video and the configured embedding environment.

## Phase 8 — Dense-question lexical evidence retention

Diagnostics found that exact transcript evidence could be retrieved by the lexical branch but fall below the dense-question anchor cutoff after semantic + lexical fusion. The hybrid RRF now supports `RAG_DENSE_LEXICAL_RRF_WEIGHT` (default `1.25`) to modestly emphasize the *rank contribution* of lexical results for evidence-dense questions.

- The weight is applied to both global hybrid fusion and facet-level hybrid fusion, and the diagnostic path uses the same value.
- Simple questions retain equal semantic/lexical weighting (`1.0`). Set `RAG_DENSE_LEXICAL_RRF_WEIGHT=1.0` to restore equal weighting for dense questions as well.
- The weight changes only RRF contribution; it does not change FAISS distances, semantic distance gates, retrieval candidates, context limits, benchmark thresholds, or answer generation.
- Evaluation JSON records the effective configured value so A/B results can be compared reproducibly.

This is a bounded ranking adjustment, not a hard lexical quota. It should be retained only if the benchmark and real-video checks confirm that improved evidence retention does not create broad precision regressions.

## Phase 8 — Cross-Encoder reranking

The retrieval path now adds a bounded Cross-Encoder reranking stage after semantic + lexical candidate fusion and before final anchor selection.

- `RAG_RERANK_ENABLED` controls the feature and defaults to `false`. Set `RAG_RERANK_ENABLED=true` to opt in to Cross-Encoder reranking.
- RAG_RERANK_MODEL defaults to cross-encoder/ms-marco-MiniLM-L6-v2.
- RAG_RERANK_CANDIDATE_K limits how many already-retrieved candidates are reranked (default 24).
- RAG_RERANK_BATCH_SIZE controls local inference batching (default 16).
- RAG_RERANK_MAX_LENGTH bounds the Cross-Encoder input length (default 512).

The reranker is intentionally conservative:

- it cannot create new candidates;
- it does not change FAISS distances or evidence gates;
- it runs only on the bounded candidate set already produced by the existing retriever;
- if the model cannot be loaded or scored, retrieval fails open and preserves the pre-reranking order;
- existing soft facet reranking, transcript-region diversity, and bounded context expansion remain in place.

The Cross-Encoder is loaded lazily and cached for the process so normal application startup does not initialize the model. Evaluation summaries record the effective reranker flag, model, candidate limit, batch size, and maximum input length. End-to-end retrieval diagnostics expose the hybrid ordering, Cross-Encoder ranking, facet-soft ranking, selected anchors, and final context so ranking regressions can be localized.

## Production hardening

Phase 7 adds several deployment safeguards without requiring a paid service:

- Explicit trusted-host validation through `TRUSTED_HOSTS`.
- A configurable request-body limit through `MAX_REQUEST_BODY_BYTES`.
- Shared CORS and rate-limit configuration remains required for production.
- The extension backend URL is centralized in one non-secret configuration file.
- The Docker image provides a repeatable FastAPI runtime and HTTP health check.

Client-side extension configuration is not a secret. Authentication/identity management for a public multi-user deployment is intentionally still a later phase.

## Tests and CI

Run the full suite:

```powershell
.\.venv\Scripts\python.exe -m pytest
```

CI checks dependency consistency, compiles the Python source, validates Chrome extension JavaScript syntax, and runs pytest.

## Current operational boundaries

See the [Phase 14.3 data inventory and trust model](docs/phase14_3_data_inventory_and_trust_model.md) and [execution plan](docs/phase14_3_execution_plan.md) for the source-backed storage inventory, current local-only trust boundary and production-readiness acceptance gates.

- FAISS indexes are stored on local disk under the backend vector-store directory.
- Durable index jobs are stored in SQLite and coordinate multiple FastAPI workers that share the same filesystem.
- The worker lease, SQLite database, and FAISS directory must all be on shared persistent storage for multi-worker safety.
- Job IDs are diagnostic/request-tracing identifiers; readiness remains keyed by video ID so the extension can safely recover from navigation and repeated requests. Separate containers need an external database and shared object/storage layer before this design can span instances.
- Index preparation is asynchronous from the HTTP client's perspective. Long-running distributed queues, cancellation, autoscaling, external job brokers, and cross-container storage are deployment architecture work.
- The extension currently targets local development at `http://127.0.0.1:8000`. The API has no authentication or authorization and no tenant/user storage boundary; this is a single-user local trust model only. CORS is not authentication, and TrustedHostMiddleware only validates the Host header. Do not expose this API to a LAN, shared network or public internet.
- Clickable source timestamps currently seek the in-page YouTube player. A stronger full-view timestamp deep-link experience remains a planned UX phase.

## Project quality policy

Changes should be made on a phase branch, tested in CI, reviewed in a pull request, and merged only when required checks pass. Passing automated tests is necessary but does not replace testing against real YouTube videos, the configured model provider, and the intended deployment environment.

## Phase 10.3 — Caption-verified pilot corpus

The video-scoped benchmark registry now contains five videos: the existing Kingfisher English regression anchor, a second long-form English workshop, a long-form English AI engineering discussion, a Hindi history lesson, and an Arabic science/education episode. Each new entry records the YouTube video ID and URL, caption language/track type, transcript-source URL, transcript word count and runtime, four transcript-phrase gold cases, and one unrelated retrieval control. The new annotations use video-local IDs and do not alter production retrieval or relax existing Kingfisher thresholds.

Caption/source records:
- [English workshop — How to Improve Your English for Your Career](https://prepublish.ai/youtube-transcript/pOnl-Zndcls), English auto-generated captions, 54:40.
- [English AI engineering discussion — Ex-Apple dev reveals his Agentic Engineering Workflow](https://prepublish.ai/youtube-transcript/A-JBaNvv3Tk), English auto-generated captions, 1:11:05.
- [Hindi history lesson — Rajasthan peasant movement](https://prepublish.ai/youtube-transcript/INpnuL7qnzY), Hindi auto-generated captions, 40:20. The search-indexed caption excerpt exposed the phrases used for the gold annotations, but a full-page fetch was unavailable during curation; this limitation is recorded in the registry metadata.
- [Arabic episode — الدحيح | هل الصمت التام راحة؟](https://prepublish.ai/youtube-transcript/fAd2nKfrDB8), Arabic captions published by the channel, 24:03.

**Urdu remains an explicit sourcing blocker, not a benchmark.** We did not confirm a candidate whose YouTube caption track is available in Urdu script and can be checked against the source video. YouTube's [documented automatic-caption language list](https://support.google.com/youtube/answer/6373554?hl=en-GBAnd) does not include Urdu; therefore a candidate must have publisher-uploaded Urdu captions and those captions need to be verified before adding gold phrases. We have not substituted translated or unverified captions. The blocker is exposed as `BENCHMARK_CURATION_BLOCKERS` in `benchmark_registry.py` so it can be resolved in a later curation update.

The available captions are source material for a pilot, not a claim that caption error rates are uniform across languages. Deterministic phrase matching demonstrates evidence presence only; it does not establish semantic answer faithfulness. The new video benchmarks should be run against their actual indexed stores before drawing retrieval-quality conclusions.


## Phase 10.4 — Multi-video evaluation and versioned reports

`Backend/rag_system/multi_video_evaluation.py` runs the benchmark registry entries in sequence and builds one machine-readable report. It does not call the generation model or download transcripts; each video's existing local FAISS index must already be available. An index or evaluator error is recorded against that video, processing continues for the remaining entries, and the report cannot claim a full pass when a video could not be evaluated.

Run the registered five-video pilot from the repository root:

```powershell
.\.venv\Scripts\python.exe -m Backend.rag_system.multi_video_evaluation --output evaluation_reports/phase10_4_multivideo_baseline_v1.json
```

To run a subset, pass exact registered video IDs after `--videos`. The command prints the JSON report to standard output and, when `--output` is supplied, writes the same report to that path. The report includes a schema version, run ID, timestamp, each video's status and retrieval configuration, raw-anchor metrics, production-expanded-context metrics, temporal metrics where annotated, per-language aggregates, and case-level failure diagnostics. The process exits non-zero if any video cannot be evaluated or fails the existing production quality gates; the report is still saved so failures can be investigated.

Aggregation reports both:
- **Macro-average by video:** each successfully evaluated video contributes equally, regardless of transcript length or question count.
- **Case-weighted average:** each gold question case contributes equally, weighted by its video's case count.

The raw-anchor benchmark remains diagnostic as in the single-video runner. The existing production-context and temporal hard gates are preserved; this phase does not weaken thresholds or tune retrieval. Failed evidence cases identify the video, language, question, stage, matched/missing evidence-group indexes, annotated transcript phrases, and available index-candidate trace. The report labels unavailable indexes and failed evaluations rather than representing them as zero-valued performance.

The initial JSON is a versioned *run report*, not an automatically committed baseline. Capture the baseline on the machine with the real pilot indexes present, review the per-video statuses and failures, then retain the resulting `evaluation_reports/phase10_4_multivideo_baseline_v1.json` as the baseline artifact. Urdu remains a documented curation blocker until an Urdu-script YouTube caption track and evidence phrases can be verified; the runner does not create a synthetic Urdu entry.

## Phase 10.6 — Embedding-experiment provenance

Multi-video evaluation reports use schema `1.4.0` and report ID
`phase10_6_experiment_provenance_v1`. The top-level `experiment_metadata`
records the configured embedding model, index namespace and paths, Python
version, Git commit, whether tracked files differed from that commit, index
chunk/language settings, and the effective retrieval configuration (including
the threshold and recovery settings). Paths inside the repository are written
relative to the project root; external index-job database overrides remain
explicit.

A report produced outside a Git checkout can still be evaluated, but its Git
revision fields are `null`. For a reproducible confirmation run, use a clean
tracked working tree, save the exact report, and verify that
`experiment_metadata.embedding_model` is `BAAI/bge-m3`,
`experiment_metadata.index_namespace` is `experiment-bge-m3`, and
`experiment_metadata.effective_retrieval_config.max_distance` is `1.12`.

The raw-anchor gold benchmark remains a diagnostic, not a hard release gate.
The overall pass flag continues to depend on the existing retrieval contract,
production-context evidence, temporal checks where configured, and complete
evaluation of the selected videos. A passing report does not imply that every
raw-anchor diagnostic passes or that the generated answer is semantically
faithful.

### Raw-anchor trace auditing

The end-to-end diagnostic includes each gold candidate's text preview and
timestamp bounds, its rank through the retrieval stages, and an explicit
raw_anchor_top_k_limit. The group-level raw_anchor_top_k_status separates
evidence in the scored top-K anchors from evidence selected only beyond that
cutoff or added only by bounded context expansion. These fields are diagnostic
only: they do not change candidate ranking, the raw-anchor metric, or the
production-context quality gate.

## Phase 10.8 — Answer/source audit and citation-policy experiment

The local answer-source audit captures the real `POST /chat` response for Q07, AR03, and AR08 without passing the response through PowerShell's object/console encoding path. The Python harness decodes the HTTP body explicitly as UTF-8, writes JSON with Python's `ensure_ascii=False` setting, records the runner commit, and takes the effective retrieval configuration from each API response rather than from environment variables in the separate audit process. It flags likely mojibake; it does not try to silently rewrite model text.

The API response's `retrieval_config` includes the embedding model, configured index namespace, and citation policy used by the running backend. This reports runtime configuration; it is not a substitute for separately validating the registered/local index metadata.

Run the baseline with the already-indexed BGE-M3 namespace and unchanged retrieval settings. Start the server in one PowerShell terminal from the repository root:

```powershell
$env:RAG_INDEX_NAMESPACE = "experiment-bge-m3"
$env:HF_EMBEDDING_MODEL = "BAAI/bge-m3"
$env:RAG_MAX_DISTANCE = "1.12"
$env:RAG_RECOVERY_MAX_DISTANCE = "1.60"
$env:RAG_TOP_K = "4"
$env:RAG_MMR_FETCH_K = "10"
$env:RAG_MMR_LAMBDA = "0.7"
$env:RAG_DENSE_SEMANTIC_K = "24"
$env:RAG_DENSE_SEMANTIC_FETCH_K = "32"
$env:RAG_DENSE_ANCHOR_LIMIT = "12"
$env:RAG_CITATION_INCLUDE_CONTEXT_NEIGHBORS = "false"
.\.venv\Scripts\python.exe -m uvicorn Backend.app:app --reload
```

In a second terminal, run the audit:

```powershell
.\.venv\Scripts\python.exe -m scripts.chat_answer_source_audit --suite phase10_10 --output evaluation_reports/phase10_8_answer_source_audit_anchor_only.json
```

Then stop the server with Ctrl+C, change only the citation policy to opt in to context-neighbor sources, and restart the server:

```powershell
$env:RAG_CITATION_INCLUDE_CONTEXT_NEIGHBORS = "true"
.\.venv\Scripts\python.exe -m uvicorn Backend.app:app --reload
```

Run the same three cases with a separate output path:

```powershell
.\.venv\Scripts\python.exe -m scripts.chat_answer_source_audit --suite phase10_10 --output evaluation_reports/phase10_8_answer_source_audit_expanded_context.json
```

Compare `effective_server_configuration.citation_policy`, each case's `annotated_evidence_groups`, `returned_source_chunk_ids`, `plain_text_timestamp_ranges`, source time ranges, and `answer_text_encoding_suspect`. The experimental mode changes source-link selection only; the generated answer and retrieved context may still vary slightly because each call invokes the model, so compare evidence and citation coverage rather than judging a single wording difference.

Phase 10.10 validated expanded-context citation selection against real video answers, so `RAG_CITATION_INCLUDE_CONTEXT_NEIGHBORS=true` is now the default. The selector cites only chunk IDs that survived the generation-context budget; if prompt-inclusion trace metadata is unavailable, it safely falls back to selected anchors. In expanded mode, selected anchors remain merged, while context-only neighbors are returned as individual chunk-sized intervals so a source link does not stretch across neighboring chunks. Neighbor intervals can overlap anchor links by design. Set the flag to `false` only for controlled anchor-only comparisons or rollback. This policy changes source-link selection only; it does not change retrieval ranking, thresholds, or generation context.

## Phase 10.8.1 — Preserve transcript caption boundaries

The caption-boundary experiment preserves original non-empty transcript snippets through timestamp-aware chunking and into the RAG generation context. The embedding text, chunk size, chunk overlap, retrieval ranking, retrieval thresholds, and source-link policy remain unchanged.

Each indexed chunk stores the ordered caption snippets that overlap its original character range. A caption carries its stable transcript-local segment ID, start/end times, and exact caption text. When retrieved chunks overlap, context formatting deduplicates repeated copies by segment ID and restores chronological order. The formatted lines explicitly identify these as caption snippets, not verified speaker turns. This improves access to dialogue structure but does not identify speakers or guarantee correct attribution.

Index metadata includes a separate `transcript_segment_schema_version`. Existing indexes without this marker are treated as stale and rebuilt through the normal index lifecycle; this is a compatibility migration, not evidence that the legacy FAISS files are corrupt. During context formatting, if any retrieved chunk lacks segment metadata or duplicate copies conflict, the entire source group falls back to the established whole-chunk formatter so transcript text is not silently lost. Index rebuilding uses the existing staged-publication path, which protects an older index if a replacement fails.

For a controlled live evaluation, use a fresh namespace rather than overwriting the existing baseline:

```powershell
$env:RAG_INDEX_NAMESPACE = "experiment-caption-segments"
$env:HF_EMBEDDING_MODEL = "BAAI/bge-m3"
.\.venv\Scripts\python.exe -m uvicorn Backend.app:app --reload
```

Request indexing for the benchmark videos using the normal `POST /index` endpoint and wait for each index status to become `ready` before running the answer/source audit. Evaluate Q07, AR03, and AR08 with the existing retrieval settings. Compare the generated answer, available transcript context, source intervals, and timestamps against the Phase 10.8 baseline. Do not claim the attribution issue is fixed solely because the new metadata exists or unit tests pass.


## Phase 10.8.2 — Timestamp each reconstructed caption line

The follow-up to Phase 10.8.1 keeps the original caption start/end times visible to the generation model. Each reconstructed caption line is prefixed with its own timestamp range, while caption order and overlap deduplication remain unchanged. The outer source interval, returned source objects, embedding text, index metadata, chunk size/overlap, retrieval candidates, ranking, thresholds, and citation policy are unchanged; existing indexes can be reused.

Per-caption timestamps provide temporal cues for following nearby dialogue, not verified speaker labels. They cannot identify a voice or prove that a line is spoken by the guest rather than the interviewer. No speaker labels are inferred or added. The change is experimental until a fresh live-model audit shows better claim attribution without regressions; passing unit tests alone does not establish that outcome.

After merging this change, start the backend with the existing isolated `experiment-caption-segments` namespace and unchanged retrieval settings, and rerun Q07, AR03, and AR08 using a new audit output path. Reindexing is not required for this formatter-only change. Inspect Q07 amounts claim-by-claim against transcript wording and source timestamps. AR08's answer-language mismatch is a separate generation requirement and is not claimed to be fixed by this change.

## Phase 10.8.3 — Transient inference retries and response language

The generation layer retries recognized transient Hugging Face and Groq provider failures within configured retry budgets, while authentication, permission, unsupported-model, and malformed-request errors fail fast. Server-side retry logs include safe status/type metadata, not prompts, transcript text, or credentials.

The system prompt also instructs the model to answer in the question's language even when the transcript is in another language. Live validation is still required: a successful HTTP response alone does not prove answer quality or language fidelity.

## Phase 10.8.4 — Generation context budget

The Q07 live audit showed a provider request rejected at 12,732 requested tokens against an 8,000-token-per-minute allowance. This was a prompt-size/budget error, not a retrieval failure. `RAG_GENERATION_CONTEXT_MAX_CHARS` defaults to `8000` characters and caps only the transcript context passed to generation.

The first whole-group packer resolved the oversized request, but the following live audit exposed a quality problem: a few large groups could crowd other answer-bearing transcript regions out of the prompt. Phase 10.8.5 improves context packing by selecting multiple relevant groups and excerpting caption lines under per-group shares.

Retrieval candidates, ranking, thresholds, citation selection, clickable sources, and index files remain unchanged. The API's `observability.generation.context_budget` diagnostics expose original/final context character counts and source-group counts. The character ceiling is a conservative size guard, not an exact tokenizer or a guarantee against account-level TPM limits. Reindexing is not required for this generation-only change.

## Phase 10.8.5 — Evidence-aware context packing

Live audits showed that an API-level success is not enough to establish answer quality: after the generation ceiling was introduced, Q07 completed, but AR03 returned the fallback despite available evidence and AR08 answered that relevant information was absent. The packer now selects up to eight source groups using retrieval distance as the dominant signal, with conservative query-term and monetary-evidence bonuses. The selected groups receive bounded per-group context shares and are restored to chronological order.

When a source must be excerpted, caption lines that overlap the question are preferred; for amount-focused questions, transcript lines containing monetary figures receive an additional selection bonus. When question and transcript languages differ, the excerpt selector samples across the source timeline rather than always taking only the opening captions. Legacy unsegmented chunks use sentence-level selection as a fallback. The answer prompt also explicitly prohibits reconciling garbled/disputed numbers or calling one figure a "misreading" unless the transcript supports that relationship.

The original retrieved candidates and source metadata remain intact for the response and citation path. These rules affect only the generation prompt. Tests cover preserving relevant later captions, retaining distinct financial-amount passages across regions, and preventing a single large group from crowding all other selected groups out. A new live audit must still verify Q07 attribution and AR03/AR08 answer quality; tests and HTTP 200 alone are not acceptance criteria.


## Phase 10.8.6 — Final answer-faithfulness and source-timestamp acceptance

This final closure slice strengthens claim-by-claim financial attribution and complete same-language answers for transcript-enumerated lists. When a broad financial question exceeds the generation budget, context packing preserves distinct material monetary claims before filling remaining space by relevance. Budgeted excerpt selection bridges Arabic and English bodily-sound questions to the transcript vocabulary. A single corrective generation pass is triggered when a draft omits material money amounts, introduces unsupported amounts, misattributes an amount to the wrong financial claim, fails to explicitly preserve an unclear relationship between DRT and debt-certificate figures, or leaves out source-supported items from a bodily-sound list; the transcript context remains the only source of facts. Timestamp selection uses lightweight English/Arabic word normalization and marginal evidence coverage to prefer complementary intervals; financial claim alignment keeps valid matches even if another draft amount is unsupported. Timestamp intervals always come from returned source metadata.

The Phase 10.8 audit now distinguishes transport/API success from semantic quality. Its versioned report (report ID **phase10_8_6_answer_source_audit**, schema **1.1.0**) includes per-case checks for:
- Q07's separately attributed ₹3,000-crore investment, ₹4,999-crore DRT debt figure, ₹6,203-crore debt-certificate figure, and ₹14,100-crore recovery report; the report fails when these claims are omitted, misattributed, silently reconciled, or unsupported by the timestamp summary.
- AR03 and AR08 question-language fidelity and coverage of the transcript-supported heartbeat, blood movement, lung/breathing, stomach, and eyelid-blinking concepts.
- Annotated evidence presence in the actual generation-context chunk set when prompt-packing diagnostics are available, returned sources, and plain-text timestamp summary. For shortened caption-aware sources, chunk IDs are recorded only when complete timestamped caption rows from that chunk survive the context budget; older response traces retain a retrieval-based fallback.
- UTF-8/encoding integrity, generation context-budget diagnostics, and consistent server retrieval configuration.

The script exits with code **1** if any HTTP request fails **or** any acceptance check fails. The cases_succeeded field continues to describe successful HTTP responses only; quality_passed is the separate release gate. The audit evidence groups were initially curated against the `experiment-caption-segments` namespace and were revalidated against the Phase 10.10 MiniLM acceptance namespace on 24 October 2026. These chunk IDs are not a transferable annotation format: when adding another namespace, verify its actual transcript chunks and source timings rather than copying IDs blindly.

After CI passes, start the local backend with the unchanged experiment-caption-segments namespace and existing retrieval configuration. Run the audit from a second terminal with a fresh output path:

    .\.venv\Scripts\python.exe -m scripts.chat_answer_source_audit --suite phase10_10 --output evaluation_reports/phase10_8_6_answer_source_audit_20261019.json

**Final closure criteria:** all three requests return valid responses; quality_passed is true; retrieval configuration is consistent; all answer-content, evidence-source, timestamp-alignment, encoding, and context-budget checks pass; and the full CI suite is green. A report with cases_succeeded: 3 but quality_passed: false is a failed acceptance run and must not be treated as Phase 10.8 completion. This phase changes prompt guidance, generation-context prioritization and truncation diagnostics, a bounded corrective generation pass, response timestamp selection, audit annotations/checks, tests, and documentation. Embeddings, retrieval ranking, retrieval thresholds, source-link policy, and index format remain unchanged, so reindexing is not required. The corrective pass can incur one additional inference request for an answer that fails its completeness check; clean drafts use the existing single-generation path.


## Phase 10.8.8 — Source-bound financial attribution and cross-lingual timestamp coverage

The follow-up to the Phase 10.8.7 live audit hardens two answer/source contracts without changing retrieval ranking, thresholds, embeddings, citation policy, or index format:

- **Financial fallback is source-bound.** If the corrective generation pass still fails, the extractive fallback is allowed only when it can find the four distinct claim families in the supplied context: Kingfisher investment, DRT judgment debt, debt-certificate figure, and Ministry/Finance recovery report. When a caption puts the report attribution and amount on adjacent rows, they may be joined only inside the same `[SOURCE n]` block. A broad text clause that spans source blocks is not enough to attribute a recovery figure to a report. Before reserving other amount/topic pairs, generation-context packing also reserves the strongest available source-local Finance/Ministry recovery claim so a greedy pass cannot crowd it out with noisy ASR financial numbers. If the required source-local attribution cannot be established, the fallback declines rather than inventing the relationship. Bare values such as `6203` may be formatted as `6,203` for readability, but no unit or scale is inferred.
- **Cross-lingual timestamp matching recognizes concise eye references without broadening source evidence.** An English or Arabic caption can support an eye/eyelid sound claim even when it omits a repeated blink/closing verb, but the source must still contain an acoustic cue near the eye reference (for example, sound/hearing language). Bare anatomy mentions such as eye colour or eyelid irritation do not establish a sound claim. The timestamp still comes from returned source metadata; the text matcher does not generate timecodes or label a speaker.

Focused regression tests cover report attribution split across neighboring caption rows, rejection of report labels borrowed from a different source block, and cross-lingual alignment to the verified chunk-2 eyelid phrase, including a coordinated English sound list whose hearing cue precedes the eyelid phrase.

- **Fail-closed financial draft handling.** If a financial answer still fails the deterministic repair check and the strict source-bound extractor cannot prove the required claims, the pipeline suppresses the invalid generated draft instead of returning malformed or unsupported figures. It returns a cautious verification message and retains retrieved sources for inspection. This safe failure is not counted as a quality pass; the live audit must still pass all Q07 content and attribution checks.

Run the full backend suite after CI dependency/compile checks:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Then start the backend against the already-indexed `experiment-caption-segments` namespace with the existing retrieval configuration and run a fresh audit:

```powershell
.\.venv\Scripts\python.exe -m scripts.chat_answer_source_audit --suite phase10_10 --output evaluation_reports/phase10_8_8_answer_source_audit_20261019.json
```

**Phase 10.8 is not complete until the live report passes.** Require `cases_succeeded = 3`, `cases_failed = 0`, consistent effective server configuration, `quality_passed = true`, and an empty `quality_failures` array. In Q07, confirm the recovery amount remains explicitly attributed to the source report and malformed amounts are absent. In AR03 and AR08, confirm the plain-text timestamp summary uses the exact returned-source interval that contains chunk 2: this may be `00:13–03:37` when the returned source groups chunks 0–2, or `02:33–03:37` when chunk 2 is returned alone. The indexed caption places the eyelid phrase in chunk 2; chunk 11 (`09:49–10:58`) discusses sound-wave propagation and must not be used as the eyelid source. No reindexing is expected for these generation/attribution/timestamp changes. The five-video retrieval benchmark is a separate gate and must be reviewed from its own saved multi-video report; a passing answer/source audit does not imply that every pilot-video retrieval case passes.

## Phase 10.9 — Targeted multilingual retrieval reliability

Phase 10.9 adds narrowly scoped retrieval corrections for three observed failure patterns without a broad global-parameter sweep:

- Reject weak same-language semantic-only matches when no lexical candidate supports the query, and preserve the rejection through query recovery so an unrelated question such as Hindi `HI10` does not regain irrelevant evidence through rewriting.
- Improve evidence recall for English comparative phrasing and selected Arabic lexical variants; use a bounded Arabic query variant for English questions only when persisted index metadata identifies Arabic transcript text, while retaining the original query.
- Keep citation selection bounded to chunks included in the generation prompt when that trace is available, with a safe anchor-only fallback when included-chunk IDs are missing.

### Validation snapshot — 23 October 2026

- Post-merge [Backend CI run #855](https://github.com/MuavizKhan/Youtube-Chat_System-MZ/actions/runs/39962020724) passed: dependency consistency, Python compilation, Chrome-extension JavaScript syntax checks, and **589 automated tests passed** (4 warnings).
- The saved five-video comparison reports five videos evaluated, zero evaluation errors, and zero quality failures after the Phase 10.9 changes. Across 86 comparable question/stage outcomes, 10 changed from fail to pass and none changed from pass to fail. The newer registry contributes 26 outcomes without a matching prior outcome.
- Target checks confirm `HI10` is rejected as unrelated, `AI01` evidence reaches production context, and Arabic `AR03`, `AR04`, and `AR09` meet the production-context evidence checks. **AR03 still has a raw-anchor gold-evidence miss**, retained as a non-gating diagnostic; production context contains the required evidence.
- The live answer/source audit passed for Q07, AR03, and AR08, including AR08 source/timestamp alignment. That audit used an experimental namespace and different settings, so it is supplemental and not counted as the five-video retrieval comparison.

### Remaining limitations

- Urdu remains a source-verification blocker until a genuine Urdu-script caption track and its evidence phrases can be verified.
- Legacy indexes missing `transcript_segment_schema_version` remain stale/not production-ready; read-only diagnostic compatibility is not permission to bypass index-readiness checks or rebuild indexes during a comparison.
- The original 17 October baseline report lacks `experiment_metadata`. The 20 October metadata-bearing triage report was used to recover the recorded key configuration; the 22 October comparison report agrees on the recorded retrieval settings and default namespace. The original report does not prove a historical index fingerprint, so exact 17 October index identity cannot be claimed.

This snapshot records the merged Phase 10.9 state; it does not mark the broader cross-phase audit or public-deployment requirements complete.

## Phase 10.10 — MiniLM multilingual retrieval and citation acceptance

### Scope and implementation

Phase 10.10 uses the isolated `phase10-10-acceptance-minilm-20261023` index namespace and the multilingual embedding model `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`. It does not overwrite the default index or change the acceptance index's chunking, distance threshold, or top-K settings.

- PR [#120 — Fix Hindi lexical and cross-lingual retrieval](https://github.com/MuavizKhan/Youtube-Chat_System-MZ/pull/120) fixes Devanagari lexical tokenization by retaining combining marks with their words and adds bounded English-to-Hindi query expansion only when persisted index metadata identifies Hindi transcript text. Cross-lingual query variants use the lexical retrieval channel in both production retrieval and diagnostics.
- The five-video acceptance remains separate from answer-generation/citation acceptance. Raw-anchor misses are retained as diagnostics; production-context gold evidence remains the retrieval release gate.
- Live answer/source validation covers the financial-attribution case Q07 and English/Arabic bodily-sound cases AR03/AR08. It checks answer content, generation-context evidence, returned source chunks, timestamp summaries, encoding integrity, and effective configuration consistency.
- Citation selection now defaults to the chunks actually included in the generation prompt. If prompt-inclusion trace metadata is absent, selection falls back to the explicit anchor set rather than broadening links without evidence.

### Recorded acceptance evidence — 24 October 2026

The post-PR #120 five-video MiniLM acceptance report is `evaluation_reports/phase10_10_crossphase_acceptance_minilm_20261024_20261024-064619.json`. It records all five registered videos evaluated, zero evaluation errors, zero quality failures, and `overall_passed = true`. The 34 production-context evidence cases passed with 100% evidence presence and 100% mean group coverage. Raw-anchor diagnostics remain imperfect (88.2% aggregate hit rate and 81.4% group coverage); these are non-gating diagnostics and must not be improved by relaxing thresholds or weakening evidence requirements.

The expanded-context live answer/source report is `evaluation_reports/phase10_10_answer_source_audit_context_citations_20261024-095758.json`. It records Q07, AR03, and AR08 as three successful requests, zero request failures, `quality_passed = true`, no quality failures, and a consistent effective server configuration using the same MiniLM acceptance namespace. Its captured runtime label is `expanded_context_experiment`, the name used before this closure change. The earlier anchor-only run failed AR08's evidence/source/timestamp alignment because required context evidence was not exposed as a source. The expanded policy passed that case without changing retrieval configuration.

The final post-merge report, `evaluation_reports/phase10_10_answer_source_audit_final_20261024-103321.json`, confirms the merged commit `7015da098733343948d8fea799fac14dbe4f2475`, a clean tracked working tree, all three requests successful, no quality failures, consistent configuration, and the final `prompt_included_chunks` policy label. The Phase 10.10 acceptance gate is therefore satisfied; subsequent wider coverage belongs to Phase 10.11.

### Final closure gate

Do not rebuild or overwrite the acceptance index. Phase 10.10 is closed only after all of these are true:

1. GitHub CI passes for the citation-default and audit-report metadata changes.
2. The full local test suite passes on the merged commit.
3. A fresh live answer/source audit after the merge reports `cases_attempted = 3`, `cases_succeeded = 3`, `cases_failed = 0`, `quality_passed = true`, an empty `quality_failures` array, consistent effective server configuration, and `citation_policy = prompt_included_chunks` in all cases.
4. The fresh report records the merged commit and clean tracked working tree; the namespace and model match the manifest.
5. Hindi unrelated-query controls HI05/HI10 remain rejected, and all five videos remain green in the saved MiniLM acceptance report.

The real Urdu-caption evidence blocker remains open: no Urdu-script acceptance result is claimed until a genuine publisher-uploaded Urdu caption track and its evidence phrases are verified. Revisit broader live answer/source coverage in the next phase rather than silently treating this three-case audit as complete multilingual coverage.

## Phase 10.11 — Multi-video answer/source citation acceptance

### Objective and boundaries

Phase 10.11 extends the live answer/source gate beyond the three Phase 10.10 closure cases. It remains separate from the deterministic five-video retrieval benchmark: the retrieval report proves transcript evidence reaches production context, while this live suite checks generated answers, abstention behavior, timestamps, and clickable-source provenance. It makes no ranking, threshold, MMR, chunking, embedding, index, or gold-annotation changes.

The suite uses the five registered pilot videos and 16 representative live cases sourced from `Backend/rag_system/benchmark_registry.py`:

| Pilot video | Transcript language | Live cases |
|---|---|---|
| Kingfisher interview (`MdeQMVBuGgY`) | English | Q07 financial claims; Q13 unrelated control |
| English workshop (`pOnl-Zndcls`) | English | EW01 answerable; EW05 unrelated control |
| Agentic engineering interview (`A-JBaNvv3Tk`) | English | AI01 answerable; AI05 unrelated control |
| Rajasthan history (`INpnuL7qnzY`) | Hindi | HI04 English query; HI05 English unrelated control; HI09 Hindi query; HI10 Hindi unrelated control |
| Quiet room episode (`fAd2nKfrDB8`) | Arabic | AR03, AR04 and native Arabic AR08/AR09 answerable cases; AR05/AR10 unrelated controls |

The live report lists every question in the canonical registry as either live-audited or retrieval-benchmark-only, instead of implying the representative sample covers all 43 registry questions. The report also records the blocked Urdu-caption verification status. Urdu is not included as a successful live language until a genuine publisher-uploaded Urdu-script caption track and evidence have been verified.

### Hard checks

- **Answerability:** answerable questions require a substantive answer, registered concept checks where appropriate, and the expected answer script for English, Hindi, or Arabic.
- **Abstention:** unrelated controls require an explicit abstention, no clickable sources, and no source timestamp claims. A guessed answer such as “Canberra” fails even if the source list is empty.
- **Prompt-bound citation provenance:** under `prompt_included_chunks`, every returned source chunk ID must be in `observability.generation.context_budget.included_chunk_ids`. If prompt-inclusion IDs are missing on a legacy trace, the checker accepts only the selected-anchor fallback and rejects context-neighbor links that cannot be proved prompt-visible.
- **Timestamp integrity:** answerable cases require at least one source and timestamp summary; every timestamp range in the summary must exactly match a returned source interval. The existing question-specific evidence checks for Q07 and AR03/AR08 remain in place.
- **Configuration and provenance:** all cases must report the same effective configuration, matching the expected MiniLM namespace/model, `prompt_included_chunks` citation policy, and recorded retrieval parameters. Each report stores the report schema/ID, runner commit, tracked-tree cleanliness, expected and effective configuration, case outcomes, and registry coverage accounting.
- **Coverage accounting:** a hard gate requires all five registered videos to have at least one answerable case and one unrelated control. Other registered questions are listed explicitly as not live answer/source audited in this slice; their separate retrieval results remain available in the five-video benchmark report.

### Reproducible run

Start the backend using the Phase 10.10 isolated MiniLM acceptance namespace and the settings recorded in its manifest. Do not call `POST /index` and do not rebuild or overwrite the acceptance index. Ensure `RAG_CITATION_INCLUDE_CONTEXT_NEIGHBORS=true` (the default) and restart the backend so the process loads it.

From a second terminal, run the expanded suite with a fresh report path:

```powershell
$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$output = ".\evaluation_reports\phase10_11_multivideo_answer_source_audit_$stamp.json"
if (Test-Path -LiteralPath $output) { throw "Refusing to overwrite $output" }

.\.venv\Scripts\python.exe -m scripts.chat_answer_source_audit `
    --suite phase10_11 `
    --base-url "http://127.0.0.1:8000" `
    --output $output

if ($LASTEXITCODE -ne 0) { throw "Phase 10.11 answer/source acceptance failed." }

$report = Get-Content -LiteralPath $output -Raw | ConvertFrom-Json
$report | Select-Object report_schema_version, report_id, runner_git_commit,
    runner_working_tree_clean, cases_attempted, cases_succeeded, cases_failed,
    quality_passed, effective_server_configuration_consistent_across_cases,
    effective_server_configuration_matches_expected
```

For the Phase 10.10 three-case closure audit, select `--suite phase10_10` explicitly. The Phase 10.11 CLI defaults to the expanded suite and fails closed on configuration or representative-coverage mismatches.

### Acceptance criteria

1. GitHub CI and the complete offline test suite pass.
2. The live report has 16 attempted cases, zero transport/parse failures, no quality failures, and `quality_passed = true`.
3. Effective configuration is identical across all 16 responses and matches the acceptance manifest, including `citation_policy = prompt_included_chunks`.
4. Each returned source chunk is prompt-visible; if prompt-inclusion trace is unavailable, the selected-anchor fallback is proven and no non-anchor neighbor is returned.
5. Every answerable case passes its response-content/language and source/timestamp checks; every unrelated control abstains without clickable source links or timestamp claims.
6. The coverage manifest accounts for all five videos, all registry questions and the Urdu blocker. Unselected question cases are labeled as not live-audited rather than silently passed.
7. The saved five-video retrieval acceptance remains a separate gate. Raw-anchor misses remain diagnostic and must not be “fixed” by relaxing thresholds.

The live 16-case run is intentionally an explicit acceptance step; no inference calls are made by CI. If a case fails, classify the failure as answer quality, abstention, prompt/source provenance, timestamp mismatch, configuration drift, or retrieval/context evidence, and fix only the demonstrated cause.


## Phase 11.1 — English response contract and overview routing

The answer-generation contract now requires English for the main answer regardless of question or transcript language. Specialized repair paths and the live answer/source audit enforce the same rule, and Hindi/Arabic transcript benchmark questions are now English. A single bounded evidence recheck is attempted when the model abstains despite receiving transcript context; it answers supported portions only and preserves abstention when evidence is still insufficient. Enumerated answers must keep distinct proposals separate and must not invent items to satisfy a requested count. If the provider ignores an English-language repair, the application fails closed to the English abstention. Short exact Hindi, Arabic, or Urdu transcript excerpts may be included only as supporting evidence with an immediate English meaning. Abstention and provider-failure fallbacks remain English. Natural short overview questions (for example, "What is in this video?" and "What is he talking about?") route through representative transcript coverage instead of ordinary similarity retrieval. When initial candidates do not pass the normal strong semantic evidence gate, the system makes one bounded query rewrite attempt and accepts it only if the rewritten evidence passes that same gate; otherwise the original candidates are retained. This phase does not change embeddings, indexes, retrieval ranking, MMR, thresholds, or citation provenance; no reindexing is required.

See [Phase 11.1 design and validation notes](docs/phase11_1_english_response_and_overview_routing.md). CI and live multilingual answer/source validation remain release gates.

## Phase 11.2 — Retrieval routing and provider resilience

- Prevent planner-generated overview intent from downgrading evidence-dense analytical questions.
- When query understanding is unavailable, retry the original question through bounded retrieval and the existing strong semantic evidence gate; never substitute overview samples for a specific question.
- Record Groq finish reason and token usage to distinguish complete responses from output-limit truncation.
- Preserve the production retrieval/index configuration; no reindexing or unvalidated token-limit increase.

See [Phase 11.2 design and validation gates](docs/phase11_2_retrieval_provider_integrity.md).

