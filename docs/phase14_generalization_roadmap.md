# Phase 14 — Post-merge acceptance, generalization, and production readiness

**Status:** Phase 14.0 complete — all five acceptance gates passed on 2026-12-16  
**Closeout PR:** [#198](https://github.com/MuavizKhan/Youtube-Chat_System-MZ/pull/198)  
**Acceptance record:** [Phase 14.0 gate evidence](phase14_0_acceptance_record.md)  
**Next milestone:** [Phase 14.1 — unseen-video generalization corpus](https://github.com/MuavizKhan/Youtube-Chat_System-MZ/issues/199)  
**Principle:** validate the integrated system before changing production behavior.

## Why this order

Phase 13 changed whole-video answer generation, timeline recovery, and technical-identifier handling. The correct next step is not to close the older Phase 11.0 issue or start another feature implementation. First, establish that the merged system still passes its existing acceptance contracts. Then broaden the test population, harden browser/indexing behavior, and address production-operational concerns based on observed evidence.

The Phase 14.0 post-merge checks are now complete; see the [acceptance record](phase14_0_acceptance_record.md). Issue [#142](https://github.com/MuavizKhan/Youtube-Chat_System-MZ/issues/142) is a separate Phase 11.0 tracking item and is not closed by this Phase 14.0 closeout. Its original issue-level acceptance criteria must be reviewed independently before that issue is closed.

## Phase 14.0 — Fresh post-merge acceptance

**Goal:** demonstrate that the merged code passes the known contracts without changing the accepted RAG configuration or overwriting pilot indexes.

### Gate 0 — Reproducible runner and regression baseline

1. Sync this branch and confirm a clean working tree.
2. Record the full 40-character runner SHA. The backend and all audit batches must use that same checked-out commit.
3. Run the complete automated suite, bytecode compilation, and whitespace/diff checks:
   - `.\.venv\Scripts\python.exe -m pytest -q`
   - `.\.venv\Scripts\python.exe -m compileall -q Backend tests`
   - `git diff --check`
4. Do not begin live acceptance if the tree is dirty, the tests fail, or the backend is running code from another commit.

### Gate 1 — Fresh 43-case answer/source audit

Use the frozen Phase 10.11 acceptance index and configuration only:

- Namespace: `phase10-10-acceptance-minilm-20261023`
- Embedding model: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
- Citation policy: `prompt_included_chunks`
- `top_k=4`, `fetch_k=10`, `lambda_mult=0.7`, `max_distance=1.3`
- Context expansion/max chunks: `1/12`
- Dense semantic k/fetch k: `24/32`
- Dense anchor limit/min gap: `12/2`
- Dense context max chunks: `16`
- Dense facet rerank weight: `0.5`
- Reranker disabled

Follow the nine-batch procedure in [Phase 11.6 resumable live acceptance](phase11_6_resumable_live_acceptance.md). Use unique report filenames and keep every original report. All batches and retries must use the same clean runner commit and the same effective provider model and RAG configuration. A provider quota limit may require a FastAPI restart and API-key rotation; this is permitted as a recorded session boundary only when the runner commit, model, and all tested RAG settings remain unchanged. Do not rerun a successful HTTP response to select a more favorable stochastic answer. Reconcile only the cases that failed because of a transport or provider-quota condition, and label the resulting report as a multi-session reconciliation rather than a native single-process run.

**Pass criteria:** one consolidated report with exactly 43 unique cases, 43 successful requests, no missing/duplicate cases, all per-case quality checks passing, consistent effective configuration, and an exact match to the frozen configuration. The consolidated report may be native single-run or a clearly labelled reconciliation of source reports, provided all source reports identify the same clean runner commit and effective configuration and the reconciliation replaces only failed transport/quota cases. A subset report is diagnostic only and cannot pass this gate.

### Gate 2 — Isolated unseen-video indexing smoke

Run the existing five-case manifest and runner documented in [Phase 11.0 unseen-video generalization](phase11_0_unseen_video.md). Both the backend and smoke process must use:

```powershell
$env:RAG_INDEX_NAMESPACE = "phase11-0-unseen-video-smoke"
```

Save the report to a unique Phase 14 filename rather than overwriting the historical default report. The required evidence is:

- all five manifest cases pass;
- at least two previously unregistered videos pass;
- both auto-generated and publisher-uploaded caption tracks are observed;
- short and long caption timeline classes are observed from transcript timestamps;
- every repeated index request returns `ready/reuse` and leaves the persisted index file hashes unchanged;
- the stable transcript failure behavior remains covered by automated tests or a verified, correctly classified live negative case.

Do not weaken the manifest's coverage requirements to make a run pass. If a candidate video no longer provides the expected caption track or timeline class, record that result and replace it only with a verified candidate.

### Gate 3 — Whole-video overview and technical-identifier checks

Run the Phase 13 whole-video acceptance script against more than one already-indexed video, including different transcript lengths and content types. Use a dedicated validation namespace such as:

```powershell
$env:RAG_INDEX_NAMESPACE = "phase14-0-overview-smoke-20261205"
```

Do not run overview experiments against the frozen Phase 10.11 benchmark namespace or the unseen-video smoke namespace. Capture the complete diagnostics for each video, not only the final pass/fail line.

For every overview run, inspect:

- answer-evidence verification completed;
- verified timeline coverage is 1.0;
- at least seven distinct verified points are retained for the seven-point acceptance prompt;
- terminal/end-cap requirements pass whenever a substantive end-cap candidate exists;
- source chunk IDs and timestamps resolve to the indexed transcript;
- any recovery attempt reports which missing buckets were recovered and whether batches remain unprocessed.

Also run a positive technical-identifier check using a video whose title/chapter metadata contains the correct technical name (the Ollama example already used in development) and a negative control that contains a legitimate plural such as “actors”. Confirm the metadata improves spelling fidelity without becoming factual evidence and without changing valid grammar.

For spoken or incomplete CLI commands, keep transcript fidelity separate from canonical-command normalization. A normalization is permitted only when a verifier-supported transcript passage establishes both the spoken form and its operation, video metadata confirms the tool identity, and an authoritative vendor CLI reference confirms the canonical syntax. The answer must explicitly label the canonical command as a correction rather than a verbatim quote. An isolated or ambiguous token must not be expanded (for example, never apply a global `R -> rm` rule).

A passing result on a few videos is representative evidence only. It does not establish that every YouTube video works.

### Gate 4 — Provenance and no-contamination review

For the videos indexed during Phase 14, inspect their `metadata.json` and confirm that:

- `transcript_source` identifies the actual acquisition path;
- `transcript_fingerprint` is present and corresponds to the staged/indexed transcript;
- transcript language, generated/manual status, and timestamp statistics match the observed track;
- repeat indexing reuses the same index and does not rewrite its persisted files.

The current Phase 11.0 smoke runner reports language/track/timeline statistics and repeated-index hashes, but it does not yet make transcript provenance a pass/fail assertion. Therefore provenance must be reviewed explicitly in Phase 14.0; a later runner improvement may automate it once the expected provenance contract is confirmed from actual index metadata.

Keep these namespaces distinct:

| Test | Namespace |
|---|---|
| 43-case answer/source audit | `phase10-10-acceptance-minilm-20261023` |
| Unseen-video indexing smoke | `phase11-0-unseen-video-smoke` |
| Whole-video overview / identifier validation | `phase14-0-overview-smoke-20261205` |

Do not rebuild or mutate the five accepted pilot indexes as part of the smoke or overview tests.

### Phase 14.0 exit decision

Phase 14.0 completion was accepted on 2026-12-16 after the regression baseline, reconciled 43-case report, unseen-video smoke, two whole-video overview runs, CLI positive/negative controls, and transcript provenance review passed together. Detailed source report names, exact configuration, per-gate results, and the quota-session exception are recorded in [the Phase 14.0 acceptance record](phase14_0_acceptance_record.md). Any future failure must be classified before code changes:

- transport/quota failure: retry only the affected transport-failed case within the documented retry policy;
- semantic/quality failure: inspect the answer, prompt-visible evidence, retrieval trace, and verifier result; fix the root cause on a new commit, then rerun the affected regression and the full required acceptance on that new commit;
- caption/indexing failure: preserve the failed report and acquisition diagnostics; do not silently substitute another transcript source;
- configuration/provenance mismatch: stop the run and correct the environment/index provenance before continuing.

Do not close issue #142 until its original criteria are demonstrably satisfied on the integrated code. Urdu remains unverified and must not be advertised as supported until an actual publisher-uploaded Urdu-script caption track has passed end-to-end verification. That limitation is recorded explicitly and is not waived by English/Hindi/Arabic results.

## Phase 14.1 — Unseen-video generalization corpus

**Complete; PR #200 merged on 2026-12-27 and issue #199 closed.** The 30-case acceptance report `phase14_1_unseen_video_corpus_20261227-114106.json` records 30/30 successful cases, zero failures, 29 unique channels, complete language/track/timeline/domain/route coverage, and byte-identical index files after repeat `ready/reuse`. The frozen target matrix, admission rules, local procedure and exit criteria remain in [the Phase 14.1 execution document](phase14_1_unseen_video_corpus.md). The independent runner's HTTP-status/429 reliability fix was tested against the real local backend: two rate-limited cases recovered by honoring `Retry-After`, and the final run passed all 30.

The acceptance target is 30 previously unregistered public videos plus six reserve candidates: ten each in English, Hindi and Arabic; five auto-generated and five publisher-uploaded tracks per language; and short/medium/long caption timelines distributed 3/4/3 per language. Six content domains receive five videos each. The corpus must use at least 15 channels (no more than two videos per channel), at least four speaking formats overall, and both browser acquisition routes at least twice per language.

A dedicated namespace and separate manifest/report family protect the frozen 43-case answer/source benchmark and the Phase 11.0 smoke manifest. Candidate acceptance requires verification in the active YouTube player; the selected track language, type, actual acquisition route and transcript timestamp span must be inspected from the ready index, not inferred from advertised video runtime or a third-party transcript copy.

A small backward-compatible extension/backend change records whether browser captions came from player timed-text or YouTube's rendered transcript panel. The new optional Playwright bulk-intake runner automates YouTube candidate discovery, launches a dedicated Chromium session with the unpacked extension, requests exact language/track variants, indexes candidates sequentially, and writes the manifest incrementally. It requires the staged browser transcript and ready index to share the same fingerprint before accepting a candidate. The separate acceptance runner validates the complete staged transcript against index provenance and statistics, frozen embedding/chunking configuration, and repeat-index `ready/reuse` with byte-identical persisted files. These tools make no Groq chat calls and do not alter retrieval or answer generation. Domain and speaking-style fields created by automated intake are explicitly marked as metadata-based inferences; accent/variety remains unassessed.

A passing result means only that the selected 30 caption-accessible videos passed this indexing corpus. It does not establish universal YouTube compatibility or answer factuality. The objective remains to expose generalization failures, retain every rejection and failure report, and avoid video-ID-specific production behavior.

## Phase 14.2 — Browser caption and indexing lifecycle reliability

**Implementation and acceptance testing complete on the current implementation head; closeout remains active under [issue #201](https://github.com/MuavizKhan/Youtube-Chat_System-MZ/issues/201) and single umbrella [PR #212](https://github.com/MuavizKhan/Youtube-Chat_System-MZ/pull/212).** The merged foundation includes PR #204 (tab-scoped capture flights), #206 (deterministic Chromium-to-FastAPI lifecycle tests), #205 (live browser/real-index smoke runner), and Windows recovery/publication hardening in #209–#211. All remaining Phase 14.2 implementation and documentation stays on PR #212.

**Latest live verification — 2026-12-30 r6:** report `evaluation_reports/phase14_2_browser_lifecycle_smoke_20261230-090749_81a29916.json`, namespace `phase14-2-browser-lifecycle-20261229-r6`, extension `1.5.28` / build `phase14-2-final-acceptance-20261229-r2`. The fixed live EN/HI pair passed with real local SentenceTransformers embeddings and FAISS:
- English auto-generated player timed-text (`youtube_player_timedtext`): 89 segments / 9 chunks; index `ready/create`, repeat `ready/reuse`.
- Hindi publisher-uploaded transcript panel (`youtube_transcript_panel`): 224 segments / 31 chunks; index `ready/create`, repeat `ready/reuse`. Same-video two-tab overlapping preparation was observed; Tab A navigated away and Tab B completed.
- Both staged transcript fingerprints matched the browser captures; both repeat requests were HTTP 200 and left persisted FAISS/index metadata hashes unchanged. Backend terminal states were `ready`, stage restoration completed and no pending backups remained.

The preceding r5 report, `evaluation_reports/phase14_2_browser_lifecycle_smoke_20261229-171958_ee55cb62.json`, remains preserved as a partial diagnostic: EN passed, while the HI transcript-panel preparation failed before upload with `TRANSCRIPT_PANEL_TRACK_MISMATCH`. The report did not contain enough structured diagnostics to identify the exact internal validation check. Both original staged files were restored. r5 is not acceptance evidence and its namespace must not be reused.

**A–D regression tracks passed on implementation head `f04793de033f91d7b8d66ae4124aeab92e204563`:**
1. **A — Tab and video isolation:** Real Chromium/FastAPI fixtures cover same-video and different-video concurrent preparations, distinct transcript identities, navigation-away behavior, and closing a tab while capture is pending. Tab-owned flights are cancelled without poisoning surviving tabs; Node regressions check cancellation/abort behavior.
2. **B — Fingerprint convergence:** SQLite/service tests cover duplicate active revision coalescing, identical ready-revision reuse without restaging, changed-fingerprint rebuild, in-flight revision reconciliation and stale-ready rejection.
3. **C — Durable interruption/restart:** Child-process tests kill the worker at injected build, deterministic embedding and post-FAISS-staging/pre-publish boundaries. Restart recovers the same SQLite job and checks final index provenance. The embedding/FAISS fault injections use deterministic test embeddings; they do not simulate a crash inside the production Hugging Face model's internal execution.
4. **D — Failure taxonomy and safe extension UX:** Browser-visible tests cover captions disabled, unavailable video, forced timed-text failure, missing/incomplete transcript panel, capture timeout, upload rejection, backend offline and index-worker failure. They assert stable safe messages and fail-closed exact-track behavior. Node tests cover diagnostic redaction and actionable safe error mapping.

**CI on implementation head `f04793de`:** Backend CI PR run [#52574965265](https://github.com/MuavizKhan/Youtube-Chat_System-MZ/actions/runs/52574965265) and push run [#52574961398](https://github.com/MuavizKhan/Youtube-Chat_System-MZ/actions/runs/52574961398) both passed. Backend suite: **1,831 passed, 1 skipped, 79 warnings**. Separate Real Chromium lifecycle job: **15 passed, 8 warnings**.

**Local Windows verification on the same implementation head (2026-12-30):**
- Smoke-runner / caption-ingestion / index-service related focused modules: **129 passed**.
- Browser + durable lifecycle modules: **25 passed**, including real Playwright/Chromium execution.
- Node extension-flight and safe-browser-failure suites: **9 passed**.

The documentation records r5 and r6 report lineage and the limits of each evidence set. PR #212 was merged on 2026-12-30 as merge commit `843d2e0d8cc6b291132dcde080c2e78928ca0c0c`; Issue #201 is closed. The implementation and report limitations remain documented below.

Keep browser acquisition, durable job processing, transcript provenance, persisted index integrity and RAG answer quality as separate evidence stages. The r6 smoke does not call /chat or evaluate generated answers. Preserve the Phase 14.1 corpus and all prior reports. Do not alter the accepted embedding model/chunk configuration, retrieval, prompting, generation or Phase 10.11/11 baselines. Urdu remains unverified; do not imply universal YouTube compatibility.

The [Phase 14.2 runbook](phase14_2_browser_lifecycle.md) and [final acceptance tracker](phase14_2_final_acceptance.md) contain the full test matrix, report lineage, commands and closeout checklist.

## Phase 14.3 — Production readiness

**Active; tracking issue [#202](https://github.com/MuavizKhan/Youtube-Chat_System-MZ/issues/202), single umbrella PR [#213](https://github.com/MuavizKhan/Youtube-Chat_System-MZ/pull/213).** The initial audit is based on Phase 14.2 merge `843d2e0d8cc6b291132dcde080c2e78928ca0c0c`. The first PR revision records the data inventory/trust boundary, clarifies the current local-only deployment profile, makes the documented Docker port binding loopback-only, and adds the read-only metadata inventory CLI with regression tests. A follow-up adds opt-in immutable SQLite aggregate/lease summaries and active browser-stage/recovery filename correlation; this remains observational and does not enable cleanup. The current implementation also adds a local-only Docker Compose profile with loopback publishing, separate persistent volumes and an allowlisted Docker build context. Backup/restore and hosted security remain outstanding. Exact-head CI on `d6f30eddd4ff57cf8b96298846c9ecf81934669b` passed both Backend and Real Chromium jobs: Backend **1,852 passed, 1 skipped, 78 warnings** and Real Chromium **15 passed, 8 warnings** (PR run [#52763045542](https://github.com/MuavizKhan/Youtube-Chat_System-MZ/actions/runs/52763045542); push run [#52763037890](https://github.com/MuavizKhan/Youtube-Chat_System-MZ/actions/runs/52763037890)). The Backend skip is the Playwright module, run separately in Real Chromium. The logs retain non-fatal SQLite `ResourceWarning`s, including the open quota-pacer connection tracked separately by #207/#208. Windows Docker execution, retention approval, SQLite backup/restore, operations and a final deployment decision remain outstanding. Backend CI passed **1,840 tests (1 skipped)** and the separate Real Chromium job passed **15 tests** on implementation head `ed8eb425b5df7b2673c55532a3dabd3bef4c065b` (PR run [#52751347496](https://github.com/MuavizKhan/Youtube-Chat_System-MZ/actions/runs/52751347496); push run [#52751339058](https://github.com/MuavizKhan/Youtube-Chat_System-MZ/actions/runs/52751339058)). Phase 14.3 is not complete; Issue #202 remains open until the acceptance checklist passes.

The initial code review found durable SQLite index/chat jobs and provider quota coordination, CORS/TrustedHost/request-size/rate-limit controls, and a Manifest V3 extension configured for a local backend. It also found persistent transcript staging without an active automatic expiry path, user-content-bearing chat/feedback databases without retention, no API authentication or tenant ownership, and no restart-safe Docker volume/backup procedure. CORS and Host validation are not authentication. Shared/LAN/public deployment remains NO-GO until identity, authorization, storage isolation, HTTPS and abuse controls are implemented and tested.

Execution order and acceptance gates are recorded in [the Phase 14.3 execution plan](phase14_3_execution_plan.md); the source-backed paths, sensitivity classes and proposed retention schedule are in [the data inventory and trust model](phase14_3_data_inventory_and_trust_model.md).

Workstreams stay in the same umbrella PR unless a separate independently deployable/security-sensitive change requires its own review and rollback boundary:

1. Data inventory and retention policy; dry-run inventory and safe cleanup.
2. Privacy, authentication, authorization and per-user storage isolation.
3. Queue admission, quota fairness, backpressure, stuck-job recovery and operational diagnostics.
4. Extension packaging, least privilege, update/restart/rollback and credential lifecycle.
5. Deployment topology, persistent volumes, health/readiness, metrics, logging, backup/restore and rollback exercise.
6. Timestamped production-readiness report with explicit go/no-go per deployment profile.

A video with no available caption track cannot be processed by the current caption path. An audio-to-text fallback is a separate product/privacy/legal decision and is not part of Phase 14.3.

## Change-control rules for all Phase 14 work

1. Preserve the accepted Phase 10.11 configuration and frozen 43-case suite unless a separately reviewed decision explicitly changes them.
2. Keep every live report, including failed reports; never overwrite evidence.
3. Do not mix reports from different runner commits or effective backend configurations. A quota-driven process restart or credential rotation is permitted only under the same-commit/same-model/same-RAG-config rule and must be recorded as a separate session in a lineage-aware reconciliation.
4. Do not retry successful semantic responses merely to obtain a better stochastic answer.
5. Keep test namespaces isolated and verify the backend and runner agree on the namespace before indexing.
6. Prefer a minimal root-cause fix with regression coverage over a video-specific patch.
7. Report exactly what was tested. “Passed this corpus” is not equivalent to “works for all YouTube videos”.
