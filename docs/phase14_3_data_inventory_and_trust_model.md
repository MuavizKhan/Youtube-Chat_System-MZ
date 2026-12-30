# Phase 14.3 — Data inventory and deployment trust model

**Tracking issue:** [#202](https://github.com/MuavizKhan/Youtube-Chat_System-MZ/issues/202)  
**Umbrella PR:** Phase 14.3 production readiness (single PR unless a distinct workstream requires separation)  
**Baseline audited:** `843d2e0d8cc6b291132dcde080c2e78928ca0c0c` (Phase 14.2 merge, 2026-12-30)  
**Status:** Initial code inventory and local-deployment trust boundary documented. Retention and identity decisions are proposals, not implemented policies. No destructive cleanup is authorized by this document.

## 1. Executive conclusion

The current repository is a **single-user, local-development system**. It has useful operational foundations—durable SQLite jobs, worker leases, provider token pacing, request-size limits, trusted-host validation, configurable CORS and rate limiting—but it is **not a shared-user or internet-facing service**.

The application has no API authentication or authorization dependency on its routes, no authenticated principal, no tenant identifier in job/index/feedback storage, and no per-user storage namespace. CORS and TrustedHostMiddleware do not provide identity or authorization. The Chrome extension points at `http://127.0.0.1:8000`; its backend URL is intentionally visible and is not a secret.

**Current deployment decision:**

- Supported for local, single-user development on a trusted machine.
- A local Docker run is acceptable only when the host port is explicitly published on loopback.
- Shared LAN, multi-user, multi-tenant, and public internet deployment are **NO-GO** until authentication, authorization, storage isolation, HTTPS, abuse controls and operational recovery have been implemented and tested.
- Do not set `APP_ENV=production` and assume that CORS/host/rate-limit configuration makes an unauthenticated API safe.

This is a boundary assessment, not a certification or penetration test.

## 2. Repository and application data inventory

Paths below are resolved from the current code/configuration. Runtime files may be absent from Git because generated state is intentionally ignored.

| Artifact | Current location / owner | Contents and sensitivity | Current lifecycle observed | Phase 14.3 treatment |
|---|---|---|---|---|
| Browser transcript staging | `data/browser_transcripts/{video_id}.json`; `Backend/rag_system/browser_transcripts.py` | Plaintext timestamped transcript, video ID, language, generated/manual flag, acquisition method, optional video metadata, SHA-256 fingerprint | Written atomically by `stage_browser_transcript`. No expiry is implemented. `discard_browser_transcript` exists, but repository search found no production caller. | Treat as user/content data. Never purge while an index job is queued/building or while a recovery/rebuild depends on it. Define post-terminal retention and explicit delete semantics before implementing cleanup. |
| Phase 14.2 staged-file recovery backups | `data/browser_transcripts/.phase14-2-restore/{namespace}/`; smoke runner | Original staged transcript bytes copied to protect accepted local staging during live tests | Created/restored by the Phase 14.2 smoke runner; restore is gated on terminal index state. | Historical test-recovery artifacts; preserve until restore is proven complete. A general cleanup tool must not treat this path as ordinary cache. |
| Production FAISS indexes | `Backend/rag_system/vector_stores/{video_id}/` | `index.faiss`, `index.pkl`, `metadata.json`; embeddings, stored document/chunk content and provenance. The pickle file must be treated as trusted executable serialization input. | Persistent local filesystem; no general TTL or user deletion API is present in the reviewed path. | User data. Preserve accepted indexes. Define backup/restore and explicit per-owner deletion only after identity/storage ownership is settled. |
| Experiment FAISS indexes | `Backend/rag_system/vector_stores/experiments/{RAG_INDEX_NAMESPACE}/{video_id}/` | Same classes of data as production indexes | `RAG_INDEX_NAMESPACE` creates a separate experiment root. No retention scheduler is present. | Mark experiments separately; do not let cleanup cross namespace boundaries or touch frozen benchmark indexes. |
| Index-job SQLite | Default: `Backend/rag_system/index_jobs.sqlite3`; namespaced: `Backend/rag_system/index_jobs_{namespace}.sqlite3` | Video ID, job ID, state/action, language preferences, attempts, error, timestamps, lease/worker and browser transcript fingerprint | Durable WAL database with leases/recovery. No job-history retention policy or bounded table cleanup was found. | Operational state. Active jobs/leases must be protected. Terminal history needs an explicit retention and audit requirement. Back up database plus WAL safely. |
| Chat-job SQLite | Default: `Backend/rag_system/index_jobs.sqlite3`; override: `CHAT_JOB_DB_PATH` | Video ID, question, conversation history, result/answer, status/error and lease metadata | Durable queue with leases and de-duplication. No automatic TTL was found. | Contains user content and answer material. Needs a user-visible retention/deletion decision and active-lease-safe cleanup. |
| Shared default index/chat database | `Backend/rag_system/index_jobs.sqlite3` when no namespace/override is used | Separate `index_jobs` and `chat_jobs` tables in one SQLite file | The default index-job path and default chat-job path resolve to the same file. A non-empty index namespace moves only the index-job database; chat jobs remain on their product-level path. | Documented coupling. Any migration or cleanup must inspect tables and sidecars rather than assuming one database equals one subsystem. |
| Provider quota SQLite | Default: `data/groq_token_quota.sqlite3`; configurable through `GROQ_QUOTA_DB_PATH` | Model-level quota state, token reservations, token estimates, timestamps and leases; no prompts or API keys are intentionally stored | Shared across RAG namespaces. Old reservation rows are pruned as the token window advances; model quota-state rows persist. | Operational metadata. Preserve cross-process quota coordination; any pruning must retain live reservation leases and provider reset state. |
| Feedback SQLite | Default: `data/feedback.sqlite3`; configurable through `RAG_FEEDBACK_DB_PATH` | Rating/reason/comment; optionally question, answer, up to six conversation turns and source timing metadata when `share_context=true` | Created lazily on feedback writes. Context is opt-in in the schema, but no retention/deletion policy was found. | Potentially sensitive user-generated content. Consent is not a retention policy; add export/delete/expiry semantics and tests. |
| Evaluation manifests and reports | `evaluation_data/`, `evaluation_reports/` | Video IDs/URLs, case outcomes, configurations, evidence references and acceptance history; report contents vary by runner | Several accepted manifests and reports are tracked. Some private assessment data is explicitly gitignored. | Benchmark/acceptance evidence is immutable by default. Never let operational cleanup delete tracked/frozen evidence. Review report schemas before publication because not every report class has the same privacy profile. |
| Runtime logs | Process stdout/stderr (Uvicorn/Python logging); host/container logging owns persistence | Request IDs, methods/paths/status/duration, video/job IDs, exception tracebacks and operational diagnostics | No application-managed file rotation/retention policy was found in the reviewed startup path. | Treat host logs as sensitive operational data. Audit every log path for transcript, prompt, answer, token, cookie, local path and exception leakage before shared deployment. Configure rotation/retention at the chosen runtime. |
| Environment secrets | Repository-root `.env` (gitignored); injected process/container environment | `GROQ_API_KEY`, `HF_TOKEN` and other provider credentials/configuration | `.env` is excluded by `.gitignore` and `.dockerignore`. | Keep secrets server-side. Add secret scanning and rotation/revocation runbooks; never copy secrets into extension config or reports. |
| Extension configuration/profile | `chrome-extension/config.js`, manifest, browser profile under user/temporary profile storage | Backend URL, extension version/permissions, browser session state; no API secret is currently configured | Backend URL is a public client-side constant. Playwright acceptance runs use isolated profiles; profile cleanup/retention is run-specific. | Client config is not a secret. Review minimal permissions, host permissions, profile disposal and release/update procedures. |
| Container writable state | Container filesystem unless explicit volumes are attached | Runtime SQLite, FAISS and staged/cache data written by the backend | Dockerfile copies backend code and dependencies; it does not bake in the local vector store, SQLite files or `.env`. Current documented run command has no persistent mounts. | Container restart/recreate can lose local runtime state unless mounts are deliberately configured. Design named persistent mounts and backup/restore before calling this restart-safe. |

### Important lifecycle facts

1. Browser staging is a persistent cache. The code exposes an explicit discard function, but there is currently no production call site. Do not describe the cache as automatically temporary until an actual policy/cleanup job exists.
2. The chat-job row stores questions, conversation history and completed results. A completed job is not automatically deleted after the extension reads it.
3. Feedback can persist full Q&A/context only after explicit `share_context=true`; those rows still need a retention/deletion policy.
4. SQLite uses WAL in the index/chat/quota stores. A valid backup procedure must account for WAL/checkpoint consistency; copying only the main `.sqlite3` file while a writer is active is not an accepted backup strategy.
5. The vector-store index includes `index.pkl`. Keep this directory trusted and writable only by the backend/service account; never load user-supplied pickle artifacts.
6. No cleanup routine may delete reports, accepted indexes, private annotation data, or Phase 10.11/11/14.1 baseline evidence by globbing a broad parent directory.

## 3. Trust boundaries and data flows

### Local development trust model

```text
Trusted local user / desktop
  ├─ Chrome + YouTube page
  │    └─ unpacked extension
  │         └─ HTTP to 127.0.0.1:8000 (no API authentication today)
  ├─ local FastAPI process
  │    ├─ transcript staging / FAISS / SQLite on local disk
  │    └─ outbound calls to Groq or Hugging Face
  └─ local .env secrets and host logs
```

The loopback address reduces network exposure when the host process is bound/published only to loopback. It is not a substitute for authentication, OS account isolation, origin validation or a reviewed browser threat model.

### Current security controls (verified)

- `CORS_ALLOW_ORIGINS`: development defaults to `*`; production requires an explicit list and rejects an empty list.
- `TRUSTED_HOSTS`: Starlette TrustedHostMiddleware validates the Host header; production must supply a non-empty list.
- `MAX_REQUEST_BODY_BYTES`: request middleware rejects oversized requests when a valid Content-Length is supplied; the browser transcript route has a separate larger bounded payload.
- SlowAPI: rate limits are configurable; production rejects `memory://` storage and requires shared storage such as Redis.
- Secret separation: `.env` is gitignored and Docker-ignored; the extension URL/config is intentionally non-secret.
- Durable state: SQLite WAL, atomic claims, worker leases/heartbeats and provider quota reservations support a single shared filesystem deployment.

### Missing controls / explicit non-claims

- No API authentication or route authorization was found. API callers are not associated with a user/principal.
- No tenant/user ownership key is present in index path selection, job tables, feedback rows or provider quota reservations. Current video-ID and request-fingerprint keys are not tenant isolation.
- CORS is a browser cross-origin policy, not API authorization. TrustedHostMiddleware is host validation, not identity. Rate limiting is not a substitute for either.
- No HTTPS termination/certificate or trusted reverse-proxy deployment contract is included in the current local extension path.
- Per-IP/global rate limiting does not deliver per-user fairness or cross-tenant quotas.
- Request-size middleware currently relies on Content-Length; streaming/chunked-body behavior needs explicit test coverage before claiming a hard request-byte ceiling for every transport.
- Server exception logging uses tracebacks for diagnostics. Public error responses are more constrained than internal logs; logs still need an explicit redaction and retention audit.
- Health/readiness endpoints report service/config state; they are not authenticated administrative endpoints and do not prove the full storage/worker/provider path is operational.
- No supported multi-container/shared-storage topology, migration protocol or automated restore exercise is currently documented as accepted.

## 4. Proposed retention classes — pending approval and implementation

The following values are **proposals for review**, not current behavior and not yet an authorization to delete data. The read-only inventory CLI reports filesystem metadata but deliberately does not yet determine whether a durable SQLite job or recovery lease still references each file; that correlation is a remaining prerequisite for cleanup.

| Data class | Proposed starting point | Mandatory preservation rule |
|---|---:|---|
| Browser transcript stage cache | 30 days after the latest associated index job becomes terminal | Never delete while queued/building, lease active, retry/recovery needed, or a backup restore is pending. Provide explicit pin/retain and delete controls. |
| Completed/failed chat jobs | 30 days after terminal completion | Never delete queued/running jobs or jobs with a live lease. Export/delete behavior must be defined before expiry is enabled. |
| Feedback | 90 days, with an explicit user deletion path | Context-sharing consent must remain separate from retention consent; do not export shared context to evaluators by default. |
| Provider reservation rows | Keep only the provider accounting window plus a safety margin | Never remove a live reservation lease or current model reset state. This is operational quota data, not a user-content archive. |
| Provider quota-state rows | Retain latest state per model; remove only obsolete model rows under an explicit migration policy | Do not reset provider quota state on RAG namespace changes. |
| FAISS indexes | No automatic TTL initially; explicit per-owner deletion only | Never delete active/referenced indexes or accepted benchmark/baseline namespaces. |
| Frozen evaluation manifests/reports | Indefinite immutable archive | Exclude from all runtime cleanup. |
| Operational logs | 30 days as an initial host-level proposal | Redact secrets/content before storage; legal/incident hold overrides normal expiry. |
| Temporary browser profiles / smoke artifacts | 7 days unless a failure investigation requires a hold | Only delete profiles created by the owned test run; never remove a user's normal browser profile. |

Before implementing any TTL, confirm whether the retention periods meet the product's intended use, storage capacity, privacy expectations and any applicable legal obligations. The initial cleanup implementation should support dry-run, explicit roots, active-job protection, audit output, idempotency and recovery from interruption.

## 5. Prioritized findings

| Priority | Finding | Risk | Planned response |
|---|---|---|---|
| P0 | No API authentication/authorization or tenant ownership | Anyone who can reach the API can submit work/read status/chat against known video IDs; no account-level data boundary | Keep supported profile local-only now. Design identity, authorization and storage ownership before enabling shared access. |
| P0 | Docker example binds host port on all interfaces | Local unauthenticated API can be reachable from LAN depending on host firewall/network | The README example is changed in this PR to publish only on host loopback. Add a deployment check and security test. |
| P1 | User content and staged transcripts have no general expiry | Transcript, Q&A, job results and feedback can accumulate indefinitely | Approve retention schedule; implement safe inventory/dry-run cleanup only after ownership and live-job guards exist. |
| P1 | Container example does not mount durable state | Recreated container can lose jobs/indexes/staged data | Specify persistent volumes, SQLite/WAL-safe backup, restore and a restart exercise. |
| P1 | Error tracebacks/logging need a data-leak audit | Internal logs may reveal paths/provider details that API redaction hides | Add structured redaction tests and logging retention configuration. |
| P1 | Global/IP quota controls, no tenant fairness | Not adequate for shared deployment or abuse resistance | Add queue admission/capacity limits and user/provider quota model after identity exists. |
| P2 | Extension URL and packaging are development-oriented | Manual unpacked deployment; no signed release/update/rollback runbook | Define versioned build artifact, permissions review, install/update and rollback rehearsal. |
| P2 | Health/readiness are shallow | A healthy HTTP process can still lack storage/worker capacity or provider reachability | Define liveness/readiness semantics and safe operational diagnostics. |

## 6. Non-negotiable preservation constraints

- Keep the Phase 14.1 accepted 30/30 corpus, manifest, reports, accepted indexes and original staged bytes unchanged.
- Keep Phase 10.11 and Phase 11 benchmark reports/thresholds unchanged.
- Keep the accepted embedding model `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, chunk size `1000`, overlap `200`, and all retrieval/generation behavior unchanged.
- Do not change prompts, reranking, answer generation or RAG quality gates in Phase 14.3.
- Do not add audio-to-text fallback or claim Urdu support; those are separate decisions/evidence.
- Every cleanup/migration/backup exercise must use an isolated test root and preserve the original data.

## 7. First implementation gate

The first safe implementation gate is limited to the local trust boundary and inventory baseline:

1. Record this inventory and the no-auth/local-only deployment decision.
2. Change the documented Docker port publishing example to bind host loopback only.
3. Clarify in `.env.example` that `APP_ENV=development` and the current unauthenticated API are local-only.
4. Add a Phase 14.3 execution plan and keep Issue #202 open until all acceptance criteria are implemented, tested and reviewed.

Do **not** implement global deletion, multi-tenant claims, or public deployment as part of the inventory-only gate.

## 8. Read-only inventory command

A read-only metadata inventory is available at `scripts/phase14_3_storage_inventory.py`.

Run it from the repository root:

```powershell
.\\.venv\\Scripts\\python.exe scripts/phase14_3_storage_inventory.py
```

The default script mode writes JSON to stdout and does not open SQLite. The optional --inspect-sqlite mode opens only stable, checkpointed databases through immutable read-only SQLite URIs, queries allowlisted aggregate state columns, and never changes the database or filesystem. It inventories a fixed allowlist of application roots, reports file names/sizes/modified times and aggregate totals, enumerates SQLite main/WAL/SHM files separately, deduplicates paths shared by index/chat stores, and records whether a path is missing, external or skipped.

Safety limits:
- It never follows POSIX symlinks or Windows reparse points.
- It does not scan configured database paths outside the repository root; those appear as `external_path_not_scanned` without revealing the absolute path.
- Each root is capped by `--max-entries-per-root` (default 20,000); truncated roots are flagged.
- It does not print file contents or environment-variable values. File names can include video IDs, so treat saved inventory JSON as local operational metadata.
- It is an inventory only, not a cleanup tool. The opt-in SQLite pass is a point-in-time aggregate and filename correlation; an unavailable, WAL-skipped, unstable, schema-mismatched or truncated result is unknown. It must never be used by itself as proof that a file is safe to delete. A symlink/reparse entry or filesystem access warning also makes the correlation incomplete and suppresses missing-file counts.

The inventory tool is tested for no-content disclosure, no mutation, default/namespaced DB paths, index/chat shared-path behavior, external-path exclusion, symlink refusal, entry-limit truncation and SQLite sidecar discovery.

**Verified by CI on implementation head `ed8eb425b5df7b2673c55532a3dabd3bef4c065b`:** nine inventory regressions passed as part of 1,840 backend tests; the separate Real Chromium lifecycle job passed all 15 tests. PR run [#52751347496](https://github.com/MuavizKhan/Youtube-Chat_System-MZ/actions/runs/52751347496), push run [#52751339058](https://github.com/MuavizKhan/Youtube-Chat_System-MZ/actions/runs/52751339058).

The inventory script uses path overrides present in the current process environment only. It intentionally does not parse `.env`, because that file may contain provider secrets. If `RAG_INDEX_NAMESPACE`, `INDEX_JOB_DB_PATH`, `CHAT_JOB_DB_PATH`, `GROQ_QUOTA_DB_PATH` or `RAG_FEEDBACK_DB_PATH` is defined only in `.env`, the CLI will show its default candidate path rather than the effective runtime path. Review those non-secret path settings manually before treating the inventory as exhaustive.

The optional SQLite snapshot uses immutable read-only mode and skips a database whenever its WAL, SHM or rollback-journal sidecar is present or unsafe. It checks the database main-file signature and sidecar state before/after the query; a changed snapshot is discarded. It reports only status counts, lease counts, reservation counts, feedback context-sharing counts and aggregate active browser-job-to-stage/backup matches. Expired-but-not-yet-recovered index jobs remain active/protected. It does not select questions, answers, conversation history, transcript text, feedback comments, error messages, provider model names or credentials.


## 9. Local single-host Docker profile

The first supported container topology for this phase is a single local container on a trusted host, with loopback-only API publishing and three named volumes:

| Volume | Container mount | Data class |
|---|---|---|
| `app_state` | `/var/lib/youtube-chat` | Index/chat job SQLite, provider quota and feedback databases, including WAL/SHM sidecars |
| `vector_stores` | `/app/Backend/rag_system/vector_stores` | FAISS indexes and their metadata |
| `browser_transcripts` | `/app/data/browser_transcripts` | Browser-acquired transcript cache and Phase 14.2 restore backups |

Compose pins the host binding to `127.0.0.1:8000:8000` and explicitly sets `APP_ENV=development`. The API remains unauthenticated; this is not safe for LAN/shared/public exposure. The image build context is allowlisted to `requirements.txt` and `Backend/`, preventing local `.env`, databases, browser transcripts, evaluation data/reports, tests and profiles from being sent to the Docker daemon.

Named volumes survive `docker compose down` but are removed by `docker compose down -v`; do not use `-v` or `docker volume prune` as routine cleanup. Named volumes are persistence, not backup. No automatic cleanup or TTL is enabled. SQLite-consistent backup/restore, migration from an existing local checkout, health/metrics/alerting and rollback exercises remain outstanding. The repository-root inventory CLI scans only the host checkout's explicit allowlisted roots; it does not mount or inspect Docker named-volume contents. A successful host inventory therefore says nothing about the contents or retention safety of `app_state`, `vector_stores` or `browser_transcripts` volumes.

**CI verification on `a484ca0c934efb2596338706de669925c436b3c4` (2026-12-30):** PR run [#52760441475](https://github.com/MuavizKhan/Youtube-Chat_System-MZ/actions/runs/52760441475) and push run [#52760433740](https://github.com/MuavizKhan/Youtube-Chat_System-MZ/actions/runs/52760433740) passed. Backend: **1,852 passed, 1 skipped, 78 warnings**; separate Real Chromium: **15 passed, 8 warnings**. The new deployment-config tests verify loopback-only publishing, persistent mount mappings and the Docker build-context allow-list. Windows Docker Compose configuration and stop/start volume persistence still require local execution.
