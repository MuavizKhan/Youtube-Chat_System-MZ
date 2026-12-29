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

**Active; acceptance tracked by [issue #201](https://github.com/MuavizKhan/Youtube-Chat_System-MZ/issues/201).** The merged foundation includes PR #204 (tab-scoped capture flights), #206 (deterministic Chromium-to-FastAPI upload and SQLite lifecycle tests), #205 (live browser/real-index smoke runner), and Windows recovery/publication hardening in #209–#211.

**Latest live baseline:** 2026-12-29 r2 smoke passed both real local-index cases:
- EN auto-generated captions via `youtube_player_timedtext` (89 segments / 9 chunks);
- HI publisher-uploaded captions via `youtube_transcript_panel` (224 segments / 31 chunks);
- both indexes reached `ready`, both repeat requests returned `ready/reuse`, source staged files were unchanged, and stage restore completed with no pending backups.
The preserved report is `evaluation_reports/phase14_2_browser_lifecycle_smoke_20261229-043027_aa8575b3.json`.

**Latest live verification (2026-12-29 r4):** report `evaluation_reports/phase14_2_browser_lifecycle_smoke_20261229-130642_c0a7f341.json` passed both fixed browser/index cases on real local SentenceTransformers embeddings and FAISS. English auto-generated player timed-text (89 segments) and Hindi publisher-uploaded transcript-panel (224 segments) both reached `ready/create`, repeat `ready/reuse`, retained identical persisted file hashes, and restored the original staged transcript bytes with no pending backups. Same-video two-tab overlapping preparation and Tab A navigation / Tab B completion also passed. PR #212 now explicitly cancels every pending preparation flight owned by the removed tab through `chrome.tabs.onRemoved`, aborts active tab-owned requests, suppresses late responses to the removed content-script port, checks cancellation before upload, and adds a separate real Chromium pending-tab-close regression. It also adds browser-visible failure UI coverage for disabled captions, generic unavailable and login-required private videos, forced timed-text route failure, missing transcript-panel control, incomplete transcript panel, capture timeout, upload rejection, backend offline, and index-worker failure. The candidate identity is version 1.5.28 / build phase14-2-final-acceptance-20261229-r2. These A/D additions remain pending exact-head CI and local Windows Playwright validation under Issue #201 / PR #212.


A later r3 attempt on 2026-12-29 is preserved as the diagnostic report `evaluation_reports/phase14_2_browser_lifecycle_smoke_20261229-123009_51c21830.json`. It stopped before Chromium launch because the fixed English smoke video's index directory already existed in the selected r3 namespace; zero live cases ran and no stage restore was pending. This is a namespace collision, not a caption/indexing failure. Preserve that namespace and report. The runbook now isolates regression-test state from the live-smoke namespace and requires a verified-empty new suffix for each live run.

**Single completion PR:** [#212 — Phase 14.2: complete lifecycle acceptance matrix](https://github.com/MuavizKhan/Youtube-Chat_System-MZ/pull/212), branch `phase/14-2-final-acceptance-20261229`. Candidate extension identity is version `1.5.28`, background build `phase14-2-final-acceptance-20261229-r2`. All remaining revisions and fixes for issue #201 belong in this one umbrella PR; do not open additional Phase 14.2 PRs while it is active.

The four remaining verification tracks are:
1. Different-video and cross-tab isolation using real Chromium tabs, distinct caption content and the actual FastAPI upload route.
2. Identical-fingerprint idempotency and changed-fingerprint rebuild/reconciliation, including preventing stale workers from marking the latest revision ready.
3. Abrupt worker-process interruption, durable SQLite lease recovery and truthful replacement-worker completion. Be explicit about whether interruption occurs at a deterministic build boundary or during actual embedding/FAISS persistence.
4. Stable failure codes and safe actionable extension UX for caption, route, timeout, backend/upload and indexing failures, without exposing paths, credentials, raw provider responses or tracebacks.

PR #212 currently contains regression implementation for all four tracks: a different-video Chromium fixture test; SQLite fingerprint convergence tests; a subprocess test that kills the real worker inside an injected build boundary and verifies lease recovery; safe browser capture/upload error mapping with Node redaction and actionable retry-message tests, and a real Chromium no-caption exact-track UI test proving fail-closed behavior and no server fallback. Service-level tests additionally prove an identical already-ready browser revision is reused without restaging and a changed ready revision queues a rebuild. These are **implementation in progress**, not completed acceptance until exact-head CI passes and the local/live evidence is reviewed. The process test does not simulate a crash during real embeddings or FAISS directory publication; the browser UI failure test covers a missing exact-language track only, not the entire browser-visible negative matrix. The paired different-video tests prove overlapping independent uploads and that navigating the delayed first tab away does not poison the surviving tab; closing a tab while pending is not yet separately tested.

Keep browser acquisition, durable job processing, transcript provenance, persisted index integrity and answer-quality acceptance as separately observable stages. Preserve the Phase 14.1 corpus and all prior evidence. Do not alter the accepted embedding model/chunk configuration, retrieval, prompting, generation or Phase 10.11/11 baselines. Keep issue #201 open until the single PR's acceptance checklist and required local evidence are complete.

The [Phase 14.2 runbook](phase14_2_browser_lifecycle.md) and [final acceptance tracker](phase14_2_final_acceptance.md) carry the detailed test matrix, report lineage and safety constraints.

## Phase 14.3 — Production readiness

**Queued; tracking issue [#202](https://github.com/MuavizKhan/Youtube-Chat_System-MZ/issues/202). Starts after Phase 14.2 lifecycle reliability is accepted.

Review and implement, as separately scoped changes:

- bounded retention and cleanup for `data/browser_transcripts` and related temporary data;
- privacy, data isolation, authentication, request limits, and safe logging for any shared deployment;
- provider quota budgeting, queue fairness, durable-job recovery, and operational diagnostics;
- extension installation/update flow, permissions, user-facing status, and recovery guidance;
- deployment, monitoring, and rollback procedures.

A video with no available caption track cannot be processed by the current caption path. An audio-to-text fallback is a separate product/legal/privacy design decision; it must not be quietly implied by the phrase “any video”.

## Change-control rules for all Phase 14 work

1. Preserve the accepted Phase 10.11 configuration and frozen 43-case suite unless a separately reviewed decision explicitly changes them.
2. Keep every live report, including failed reports; never overwrite evidence.
3. Do not mix reports from different runner commits or effective backend configurations. A quota-driven process restart or credential rotation is permitted only under the same-commit/same-model/same-RAG-config rule and must be recorded as a separate session in a lineage-aware reconciliation.
4. Do not retry successful semantic responses merely to obtain a better stochastic answer.
5. Keep test namespaces isolated and verify the backend and runner agree on the namespace before indexing.
6. Prefer a minimal root-cause fix with regression coverage over a video-specific patch.
7. Report exactly what was tested. “Passed this corpus” is not equivalent to “works for all YouTube videos”.
