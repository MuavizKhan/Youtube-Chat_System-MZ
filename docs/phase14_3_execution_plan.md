# Phase 14.3 — Production readiness execution plan

**Tracking issue:** [#202](https://github.com/MuavizKhan/Youtube-Chat_System-MZ/issues/202)  
**Umbrella PR:** `phase/14-3-production-readiness-20261230`  
**Baseline:** Phase 14.2 merge `843d2e0d8cc6b291132dcde080c2e78928ca0c0c`  
**Status:** Active and incomplete. Source-backed inventory, immutable read-only SQLite summaries, and the local single-user Docker Compose profile are implemented. The exact current PR head `d6f30eddd4ff57cf8b96298846c9ecf81934669b` passed both Backend and Real Chromium jobs in PR run [#52763045542](https://github.com/MuavizKhan/Youtube-Chat_System-MZ/actions/runs/52763045542) and push run [#52763037890](https://github.com/MuavizKhan/Youtube-Chat_System-MZ/actions/runs/52763037890): Backend **1,852 passed, 1 skipped, 78 warnings**; Real Chromium **15 passed, 8 warnings**. The Playwright module is skipped in the Backend job because that job does not install Playwright, and is exercised by the separate Real Chromium job. Warnings include non-fatal SQLite `ResourceWarning`s in the provider quota pacer and claim-verification store; track the provider-pacer fix under [#207](https://github.com/MuavizKhan/Youtube-Chat_System-MZ/issues/207) / [#208](https://github.com/MuavizKhan/Youtube-Chat_System-MZ/issues/208), not as a passing connection-lifecycle check. Windows Compose execution, retention approval, cleanup, identity/isolation, backup/restore, operations and final deployment go/no-go remain. Issue #202 must remain open.

## Objective

Move from a reliable local caption/index lifecycle to a system with a reviewed data lifecycle, safe identity/access boundaries, predictable operational behavior, reproducible extension delivery and tested recovery/deployment procedures.

This phase is **not** a RAG quality phase. Do not modify retrieval, reranking, embeddings, chunking, prompting, generation or frozen answer-quality thresholds.

## Operating decision at phase start

Until authentication, authorization and storage ownership exist, the only supported profile is single-user local development on a trusted machine. Public, shared-LAN, multi-user and multi-tenant deployment remain NO-GO. The first PR changes the documented Docker host-port mapping to loopback-only and records the unauthenticated API boundary. It does not claim that this completes production security.

## Workstreams in the single umbrella PR

### 14.3.1 — Data inventory, classification and retention

**Current state:** Initial source-backed inventory is in [the data inventory and trust model](phase14_3_data_inventory_and_trust_model.md). The CLI `scripts/phase14_3_storage_inventory.py` has two explicit modes: default filesystem metadata-only mode (does not open SQLite) and opt-in `--inspect-sqlite` mode. The opt-in mode uses SQLite `mode=ro&immutable=1`, refuses to open a database when a WAL, SHM or rollback journal exists, verifies the main database signature before/after inspection, and queries only allowlisted status/lease/count columns. It never selects question, answer, transcript, comment, error-payload or credential columns. It correlates active browser-index rows to staged/recovery filenames using counts only. This remains observational evidence, not a deletion-safety decision tool or cleanup authorization.

Run the default filesystem-only inventory from the repository root:

```powershell
.\.venv\Scripts\python.exe scripts/phase14_3_storage_inventory.py
```

For an optional safe SQLite metadata snapshot:

```powershell
.\.venv\Scripts\python.exe scripts/phase14_3_storage_inventory.py --inspect-sqlite
```

Both modes write JSON to stdout and do not create a report or mutate files. The SQLite mode opens only in immutable read-only URI mode, skips a DB when a WAL, SHM or rollback journal exists, and discards a snapshot if the main file or sidecars change during inspection. It summarizes safe status/lease aggregates and browser-stage filename matches by count only; it never selects question, answer, transcript, comment, error-message, or credential columns. A skipped/unstable/incomplete result is unknown, never proof that a file is unused. Use shell redirection only when deliberately saving a local inventory snapshot.

**CI verification on initial Phase 14.3 implementation head `ed8eb425b5df7b2673c55532a3dabd3bef4c065b` (2026-12-30):** both PR run [#52751347496](https://github.com/MuavizKhan/Youtube-Chat_System-MZ/actions/runs/52751347496) and push run [#52751339058](https://github.com/MuavizKhan/Youtube-Chat_System-MZ/actions/runs/52751339058) passed. Backend suite: **1,840 passed, 1 skipped, 78 warnings**; separate Real Chromium lifecycle suite: **15 passed, 8 warnings**. The one backend skip is the Playwright module, which runs in the separate Chromium job.

**Current exact-head CI (`a484ca0c934efb2596338706de669925c436b3c4`, 2026-12-30):** PR run [#52760441475](https://github.com/MuavizKhan/Youtube-Chat_System-MZ/actions/runs/52760441475) and push run [#52760433740](https://github.com/MuavizKhan/Youtube-Chat_System-MZ/actions/runs/52760433740) passed both jobs. Backend: **1,852 passed, 1 skipped, 78 warnings**; Real Chromium: **15 passed, 8 warnings**. The backend run includes 18 `test_phase14_3_storage_inventory.py` cases and three `test_phase14_3_deployment_config.py` cases. The Playwright browser module is skipped only in the backend job and is executed in the separate Real Chromium job.

Remaining work:
- Confirm proposed retention periods for browser transcript caches, chat jobs/results, feedback, provider quota state, operational logs and test profiles.
- Define data-owner/source-of-truth and legal-hold semantics for each class.
- [x] Extend the inventory with opt-in immutable read-only SQLite summaries for index/chat jobs, quota reservations, feedback counts and active browser-stage/recovery filename correlation; regressions verify no WAL/journal access, no content-column disclosure, no external-path access, no database mutation and expired leases remain protected.
- [ ] Verify the optional SQLite snapshot on Windows with the backend stopped/checkpointed; active WAL/SHM/journal databases must continue to report skipped. Preserve skipped/incomplete output as unknown, not deletion evidence.
- [ ] Run `docker compose config --quiet` and the local named-volume restart exercise on Windows; the static tests do not replace Docker Desktop execution. A filesystem correlation containing symlink/reparse entries, access warnings or truncation is incomplete and must leave missing-file counts unknown.
- Implement allowlisted cleanup with explicit root constraints, active-job/lease protection, report/baseline exclusion, dry-run default, JSON audit report and idempotent interruption recovery.
- Test locked files, WAL sidecars, OneDrive/Cloud Files placeholders, symlinks/reparse points, concurrent workers and a second cleanup run.
- Add a separate explicit user deletion workflow only after identity/ownership is defined.

**Acceptance:** No active job, staged transcript needed for recovery, accepted index, frozen benchmark or report can be deleted by automated cleanup. A dry-run is non-mutating; the real cleanup is auditable, idempotent and fault-tested on Windows and CI.

### 14.3.2 — Privacy, authentication, authorization and isolation

**Current state:** CORS, TrustedHostMiddleware, request-size controls and rate limiting exist. API authentication, principals and tenant ownership do not.

Remaining work:
- Decide the first supported hosted topology and identity provider/authentication mechanism before coding.
- Introduce a server-verified identity dependency for every non-public API route; define narrowly scoped health/readiness exceptions.
- Add ownership checks for videos/indexes, index/chat jobs, feedback and any future user-managed artifacts.
- Design storage keys/paths with tenant/user ownership. Do not treat a video ID or shared bearer token as a tenant boundary.
- Define extension credential storage and refresh/revocation without embedding secrets in `config.js` or reports.
- Require HTTPS at the supported deployment edge; document trusted proxy headers only when the proxy boundary is configured and tested.
- Audit request-body streaming/size enforcement, CORS, Host validation, error responses, diagnostics and logs.
- Add cross-user negative tests for read, write, poll, cancel, export and delete paths.

**Acceptance:** Every authenticated resource is owned and authorized; a user cannot read, mutate or infer another user's jobs/indexes/feedback. Public deployment remains disabled until end-to-end extension/API auth and isolation tests pass.

### 14.3.3 — Queue capacity, quotas, fairness and recovery

**Current state:** Index/chat SQLite job stores, leases, recovery and Groq organization-level token pacing exist. Current limits are not per-user because identity does not exist.

Remaining work:
- Define maximum queued/running jobs and explicit overload responses.
- Define global and per-principal admission budgets after 14.3.2.
- Keep provider organization budgets separate from user budgets; API-key rotation must not multiply organization quota.
- Add stuck-job observability, bounded retries, dead-letter/terminal-state policy and operator recovery commands.
- Add concurrency/load tests for SQLite contention, worker restart, provider 429s, backpressure and fairness.
- Define distributed worker/storage support only if the selected deployment topology requires it; do not claim cross-container safety from same-filesystem SQLite.

**Acceptance:** The system degrades predictably at capacity, does not accept unbounded work, preserves idempotency/leases, and reports retryable versus terminal failures clearly.

### 14.3.4 — Extension packaging and lifecycle

**Current state:** The Manifest V3 extension is manually loaded unpacked and configured for local `127.0.0.1:8000`.

Remaining work:
- Define build/package versioning and reproducible release artifact checksums.
- Review every permission and host permission; preserve least privilege.
- Document local installation separately from hosted backend configuration.
- Test update, service-worker restart, stale tabs, reinjection, rollback and backend compatibility.
- Add a supported credential lifecycle if hosted API authentication is introduced.
- Provide user-facing recovery instructions and known compatibility constraints.

**Acceptance:** A clean browser profile can install/update/rollback a versioned artifact with minimal permissions and verified backend compatibility.

### 14.3.5 — Deployment, storage, monitoring and recovery

**Current state:** A single-host local-only `compose.yaml` now publishes on loopback and persists application state, FAISS vector stores and browser transcript staging in separate named Docker volumes. The image build context is allowlisted to `requirements.txt` and `Backend/` so local secrets, transcripts, databases, evaluation reports and browser profiles are not sent to the Docker daemon. This is a local single-user profile, not an authenticated hosted deployment.

Remaining work:
- Select and document one supported topology (initially a single host/container with persistent local volumes is preferred over premature distributed architecture).
- Separate liveness from readiness and include checks for required storage, job dispatch and provider configuration without exposing secrets.
- [x] Define local Docker named volumes for vector indexes, SQLite databases/WAL and staged transcripts; restrict the build context to runtime source only.
- Define a separate migration/restore procedure for existing non-Docker state; do not copy live SQLite main files without WAL-aware backup.
- Implement SQLite-consistent backup using a supported backup/checkpoint strategy; do not copy live database files blindly.
- Exercise restore into an isolated namespace and verify jobs, metadata and vector indexes.
- Add operational metrics for queue depth/age, active leases, failures, provider waits/429s, disk usage and readiness without recording user content.
- Define log redaction, rotation/retention, alerts, deployment, migration, rollback and incident response.
- Run a controlled restart/rollback exercise and record a timestamped report.

**Acceptance:** A fresh deployment can be backed up, restarted, restored and rolled back using documented steps; operational signals detect overload and unavailable dependencies without leaking content/secrets.

### 14.3.6 — Production-readiness decision

Create a timestamped report with:
- deployment topology and threat model;
- implemented/tested controls by criterion;
- test runs and environment/commit identifiers;
- unresolved risks and explicit limitations;
- go/no-go decision for the exact deployment profile.

A go decision for local single-user does not imply a go decision for multi-tenant/public service. Those are separate profiles and require their own acceptance.

## Sequencing and dependency rules

1. Finish inventory and retention decisions before enabling deletion.
2. Decide identity/principal model before tenant-scoped queues or storage paths.
3. Implement per-user fairness only after a trustworthy identity exists.
4. Define storage topology before claiming multi-container durability.
5. Package and update the extension only after backend URL/auth compatibility is stable.
6. Run cleanup, backup/restore and rollback tests only in isolated roots; preserve accepted evidence.
7. Keep one umbrella PR for the Phase 14.3 workstreams. Split into a separate PR only if a workstream becomes an independently deployable/security-sensitive change that needs its own review/rollback boundary.

## Phase 14.3 acceptance checklist

- [ ] Data inventory reviewed and retention schedule approved.
- [x] Filesystem metadata inventory and opt-in immutable SQLite job/lease/quota/feedback summary with active browser-stage/recovery correlation implemented and regression-tested; this is not cleanup authorization.
- [ ] Active-job/lease-aware dry-run cleanup inventory and safe cleanup tools implemented and tested.
- [ ] Active-job, backup, WAL, accepted index and frozen-report protections tested.
- [ ] Deployment trust model and threat model reviewed.
- [ ] Authentication and authorization implemented for the selected shared/hosted profile.
- [ ] Per-user storage/job/feedback isolation tested with cross-user negative cases.
- [ ] CORS, trusted hosts, request limits, extension permissions, secrets and logging reviewed.
- [ ] Queue admission, concurrency, fairness, quota/backpressure and stuck-job controls tested.
- [ ] Extension package/install/update/restart/rollback is reproducible.
- [x] Persistent local storage is defined by the Compose profile; restart/restore backup safety is still pending.
- [ ] Health/readiness, metrics, alerts, SQLite-consistent backup/restore and rollback are exercised.
- [ ] Timestamped production-readiness report records residual risks and go/no-go per deployment profile.
- [ ] Focused and full CI pass on the final clean commit; frozen RAG settings and quality thresholds remain unchanged.

## Explicit out of scope

- Retrieval/reranking, prompts, generation, embedding/chunk changes or answer-quality threshold changes.
- New language-support claims or audio-to-text fallback.
- Treating CORS, Host validation, a shared static API key or a video ID as user/tenant isolation.
- Public internet exposure before HTTPS, authentication, authorization, storage isolation and abuse controls are accepted.
