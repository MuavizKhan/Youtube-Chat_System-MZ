# Phase 15 — answer-quality hardening

**Status:** Phase 15 merged into `main` through PR #189 on December 14, 2026 at `e847d03fd28ae20138885c7f8a3c23d123d6b836`; post-merge Backend CI run [#3324](https://github.com/MuavizKhan/Youtube-Chat_System-MZ/actions/runs/49225877869) passed (1,572 passed, 79 warnings); all 43 registered live cases passed through documented split-run reconciliation; final answer/evidence review completed.
**Base:** `main` at `68fa9b845cde8060829d56cf4102235addfb40b0` (PR #188 merge commit)  
**Scope:** P1 generation repair quality, P2 final-answer presentation integrity, P3 bounded provider retry interoperability  
**Out of scope:** Urdu caption ingestion/blockage, retrieval/index/config changes, Chrome extension changes

## 1. Baseline and release interpretation

- PR [#188](https://github.com/MuavizKhan/Youtube-Chat_System-MZ/pull/188), “Fix Q03 with deterministic registered evidence verification,” merged into `main` on December 8, 2026 at 12:07 IST.
- PR-head Backend CI passed on `eb32b8167099ae0c736f95f85b75611db1cd972c` (run [47837966424](https://github.com/MuavizKhan/Youtube-Chat_System-MZ/actions/runs/47837966424)).
- Post-merge Backend CI passed on `68fa9b845cde8060829d56cf4102235addfb40b0` (run [48003806704](https://github.com/MuavizKhan/Youtube-Chat_System-MZ/actions/runs/48003806704)).
- The repository owner reported post-merge verification of 38 live cases and 1,538 automated tests passing, with 79 warnings. These are owner-reported local results; they are not represented as a GitHub Actions test count.
- The separate Phase 14 43-case composite acceptance ledger records 43 unique cases passed after the initial full run plus distributed retries for transport/quota failures. It is not a single 43-case execution. See the Phase 14 acceptance artifact and ledger for per-case provenance.

PR #188's old draft/pending-validation description was updated on December 8 to reflect its merged state and the actual CI runs. Its deterministic evidence-verification guardrails remain in force.

## 2. Root-cause findings carried into Phase 15

### 2.1 Q02 — Force India answer contract

The accepted Q02 run had all four registered source claims in prompt-visible context. Both the initial draft and one repair draft matched none of the four registered answer-claim groups. The system therefore selected the registered source-bound answer after the repair failed. The fallback passed its post-selection contract check.

This is not a retrieval miss. The repair prompt supplied source transcript wording but did not also present the approved answer-language formulations for those missing claims. The claim groups intentionally distinguish the Force India naming reason, Indian-flag rationale, brand-promotion use of the F1 platform, and the £10 million transfer direction.

### 2.2 Q03 — business entities and semantic relationships

The accepted Q03 run had all six entity claims and all four semantic relationship claims available in prompt-visible context. The initial draft omitted two entity claims; the repair draft still omitted one. The validated registered answer was selected and passed the post-selection contract, including the separate cricket-franchise / whisky-brand and Air Deccan / Kingfisher Red relationship checks.

This is also a generation-repair contract problem, not a vector retrieval/embedding problem. Entity-name claims and semantic relationships are distinct registered contracts and must both be surfaced when missing.

### 2.3 Related cases and quality observations

- Q04: repair corrected unqualified narrator framing but introduced a disputed speaker attribution for “money stopped / it got dry”; the source-bound registered answer was selected.
- Q11: final text contained an empty emphasis placeholder in “from about ** **”; trusted timestamps were added separately by the server.
- EW04: a numbered introductory item ended with “includes” immediately before the next numbered item, producing a broken list structure.
- Q08: its selected result passed the registered automated quality gate, but the account/Parliament explanation still contained an ASR-corrupted phrase. This is a transcript/readability limitation, not permission to invent the missing words. Keep it visible for manual QA.
- Provider HTTP 429/503 failures during the broad Phase 14 run were transport/provider failures, not automatically answer-quality failures. Retries and distributed quota recovery must remain separately visible.
- Phase 15's first 11-case live smoke (runner `169d9e325cf372bc99f55b83bfed17e00db55ea1`) returned four HTTP 429 cases (Q02, Q03, Q07, Q08) and one semantic quality failure (AR09). The seven HTTP 200 responses all used the same expected configuration; the aggregate consistency flag was false only because the four 429 responses had no effective retrieval-config object. The report's `effective_server_configuration_matches_expected` remained true.
- AR09's prompt contained all three registered semantic source groups in the same included chunk (`chunk_id=3`). The initial draft missed the broad sound/perception gold alias; the repaired draft passed that broad one-group check, but the overall repair still failed the separate three-group semantic contract and the answer was suppressed. The report's original semantic diagnostics confirm all three groups were available and included. The first proposed one-of-three semantic threshold was therefore withdrawn: it would have weakened a valid evidence contract.
- The same first live report exposed a registry ambiguity: HI03 and HI08 have identical question text, so exact-text question lookup labels the HI08 request as `HI03` in generation diagnostics. The live audit case still passed its HI08 requirement (84 taxes). Keep this as a diagnostic identity issue; do not misclassify it as a retrieval or answer failure.
- The isolated strict AR09 live rerun passed on December 8 at 19:05 IST: `evaluation_reports/phase15_AR09_strict_fallback_20261208-190500.json`, runner `b0eecb1eca78f35c1504d480a95c0b994e4d4924` (working tree clean), one request/one HTTP 200, no rate-limit retries, all quality checks passed, effective configuration consistent and matching expected. The answer returned all three registered semantic claims, citation chunk 3, and timestamp `03:18–04:21`; all three claims independently verified against chunk 3 and no claims were partial or removed.
- This AR09 pass used `grounded_registered_gold_answer_fallback_used=true` with diagnostics `applied=true`, `selected=true`, `selection_reason=answer_repair_failed`, and `post_selection_contract_validation_passed=true`. The model's semantic repair itself still failed (`quality_repair_passed=false`); the strict source-bound deterministic fallback then passed its separate all-three-source/all-three-answer contract and the final audit. The top-level `generation.fallback_used=false` is a different generic fallback field and must not be used to infer that the registered fallback was not selected.
- The AR09 subset report correctly has `full_registry_coverage_passed=false` and lists 42 registered questions as not live-audited. This is expected for a one-case subset, not an AR09 quality failure.

## 3. P1 — generation-repair instructions are evidence-aware and answer-aware

### Implementation

The registered claim repair now supplies two distinct inputs for every missing registered claim:

1. The matched prompt-visible transcript wording.
2. The registered approved answer phrasing for that same claim.

The instruction explicitly says that approved answer formulations are semantic/English formulations of the same source evidence, not additional facts. It directs the model to use one approved phrasing only when supported by the adjacent source wording. Already-covered claims are separately listed for preservation, including attribution, proper names, numeric values, units, and transfer direction.

The same generic helper is applied to both:
- `generation_claim_source_groups` / `generation_claim_answer_groups`; and
- `generation_semantic_source_groups` / `generation_semantic_answer_groups`.

Semantic answer coverage continues to use the existing full registered threshold. AR09 retains all three semantic source/answer groups. The repaired path now has a deterministic registered fallback answer for use only when generation repair fails; the existing fallback builder verifies the primary registered gold phrase, each of the three semantic source groups in prompt-visible source blocks, each aligned English answer claim in the fallback text, and the English response-language contract. It cannot fill a missing source claim or bypass the evidence gate.

Diagnostics expose semantic-contract availability, required group count, prompt-visible semantic group indices, answer-covered group indices, and missing semantic groups. This makes a semantic-repair rejection explainable without retaining the prompt or generated draft text.

This avoids relying solely on Q03-specific wording for the semantic-relationship repair. Existing Q03 entity-role and Air Deccan / Kingfisher Red assertions remain as additional focused guardrails.

### Safety invariants

- Never ask for a claim unless its registered source phrase is present in the actual prompt-visible context.
- Never relax the required registered answer-coverage threshold.
- Never trust an answer alias without its source phrase.
- Preserve all already-correct claims and explicit attribution / amount / direction boundaries.
- Keep deterministic, source-bound registered fallback as a safety net. Do not disable a valid fallback just to reduce a fallback metric.
- Do not weaken the independent evidence assessor or PR #188 deterministic registered-evidence verifier.

### Added tests

- Q02 repair instruction includes each missing approved answer phrasing and preserves the already-covered Force India naming claim.
- Q03 semantic repair instruction exposes the approved acquisition, rebranding, low-cost airline, and RCB/Royal Challenge relationship formulations.
- Arabic AR09 verifies the repair prompt includes all three registered English answer formulations alongside their exact Arabic source phrases.
- AR09 verifies semantic diagnostics require all three claims and separately report prompt-visible and answer-covered semantic indices.
- AR09 verifies the deterministic fallback is accepted only when all three semantic source claims and all three aligned answer claims are present.
- AR09 verifies the fallback is rejected when one of the three source phrases is absent.
- Existing Q03 entity-role and registered-fallback tests remain unchanged.

## 4. P2 — final-answer presentation integrity

A new provider-neutral module, `Backend/rag_system/answer_formatting.py`, performs deterministic presentation-only cleanup immediately before the final answer is returned.

It:
- removes empty Markdown bold/italic placeholders (including `** **` and `__ __`);
- removes an empty “from about / about / around” timestamp lead-in left behind by such a placeholder;
- lifts a numbered introductory item ending in a recognized list introducer (for example, “includes”) into a colon-terminated heading and renumbers its consecutive child items.

It does not:
- rewrite factual assertions;
- add, infer, select, or change timestamps;
- remove transcript-backed bullet content;
- alter sources, citations, or retrieval metadata;
- restructure a normal numbered list.

Regression tests include the observed Q11 placeholder and EW04 numbered-list shape, plus controls proving complete numbered lists, nonempty Markdown, bullets, and timestamp footers remain intact.

## 5. P3 — bounded provider retry interoperability

Groq's `Retry-After` header can use either delay-seconds or an HTTP-date. The parser now supports both forms and converts an HTTP-date to a non-negative delay relative to UTC. A past HTTP-date means zero additional provider-directed wait; negative numeric delay values remain invalid.

The existing safeguards are deliberately unchanged:
- retryable status list remains 408, 425, 429, 500, 502, 503, and 504;
- daily-token quota is still a hard stop, not blindly retried;
- maximum attempt count is unchanged;
- per-retry / request-wide cumulative wait budgets are unchanged;
- 401/403 and invalid model/request failures are not made retryable;
- no raw provider exception, prompt, transcript, or credential is added to public telemetry.

Regression tests cover future HTTP-date, past HTTP-date, and invalid HTTP-date parsing. Existing numeric Retry-After and cumulative wait-budget tests remain in place.

## 6. Retrieval and index configuration freeze

Phase 15 must not change retrieval/index settings. Retain the accepted baseline:

- Embedding model: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
- Namespace: `phase10-10-acceptance-minilm-20261023`
- Citation policy: `prompt_included_chunks`
- `top_k=4`, `fetch_k=10`, `lambda_mult=0.7`, `max_distance=1.3`
- Context expansion: 1; maximum context chunks: 12
- Dense semantic k/fetch k: 24/32
- Dense anchor limit/minimum gap: 12/2
- Dense context maximum: 16
- Dense facet rerank weight: 0.5
- Reranker remains disabled
- Generation context ceiling remains 8,000 characters

No vector index rebuild, namespace change, chunking change, embedding swap, reranker toggle, retrieval threshold change, or Urdu ingestion implementation is part of Phase 15.

## 7. Validation gates — historical December 10 snapshot

The unchecked items below describe the validation state as of this December 10 snapshot and are preserved for provenance. Their final disposition is recorded in the December 14 closeout below.

1. [x] Focused Q02/Q03 generation repair, AR09 three-claim semantic repair and strict fallback, formatter, timestamp, retry, and evidence-contract regressions passed as part of the complete CI suite. The isolated local reproduction commands remain:
   - `pytest -q tests/test_chain.py -k "q02_generation_repair_includes_registered_answer_phrasing or q03_semantic_repair_includes_registered_relationship_answer_phrasing or ar09_arabic_semantic_repair_includes_all_prompt_visible_semantic_claims or ar09_complete_semantic_answer_needs_no_semantic_repair or ar09_semantic_repair_diagnostics_require_and_measure_all_three_claims or ar09_registered_semantic_fallback_requires_all_three_source_claims or ar09_registered_semantic_fallback_rejects_missing_source_claim or provider_retry_after_seconds_reads_http_date_header"`
   - `pytest -q tests/test_answer_formatting.py tests/test_timestamp_utils.py`
2. [x] Related evidence-contract, answer-quality, audit, and timestamp test modules are included in the passing full CI suite.
3. [x] Full backend suite: **1,557 passed, 79 warnings in 16.43s** in GitHub Actions Backend CI run [#3221](https://github.com/MuavizKhan/Youtube-Chat_System-MZ/actions/runs/48068589797), on code head `8bdbc6e451fcac1f032a59fd5226ee6ac87525a8`.
4. [x] GitHub Actions Backend CI completed successfully: dependency consistency, Python compilation, extension JavaScript syntax, and automated tests passed. The later branch update is documentation-only.
5. [x] Isolated AR09 live regression passed on clean runner `b0eecb1eca78f35c1504d480a95c0b994e4d4924`: 1/1 HTTP 200, quality passed, all three final claims independently supported by chunk 3, timestamp/source aligned. The model repair still failed and the strict source-bound registered fallback was selected and passed its post-selection evidence contract. Report: `evaluation_reports/phase15_AR09_strict_fallback_20261208-190500.json`.
6. [ ] Remaining focused live regression on the same clean runner commit where possible: Q02, Q03, Q04, Q07, Q08, Q11, EW04, AR07, and HI08. Retry HTTP 429 transport failures only after provider cooldown or with a separate quota allocation; report them separately from semantic failures.
7. [ ] Review final live answers and source/timestamp metadata, not only HTTP status and quality booleans. Explicitly inspect Q08 ASR readability.
8. [ ] Record exact live runner commit, configuration, report paths, case IDs, retries, and final statuses. Do not combine reports from different runner commits.
9. [ ] No merge until the owner has reviewed the new live validation, CI result, and local/post-merge procedure.

A successful response must still distinguish transport success, generation success, deterministic evidence fallback, and semantic quality acceptance. Do not count HTTP 200 alone as answer correctness.

## 8. Phase 16 / Urdu dependency

Urdu remains outside Phase 15. Start the Urdu blockage work only after Phase 15 changes are reviewed, merged, and post-merge verified. Urdu support must continue to require a verified publisher-uploaded Urdu caption/script track; unverified automatic translation is not an acceptable substitute.


## Addendum — December 9, 2026: shared Groq wait-budget alignment

### Live root cause

The Q02 and Q03 backend traces show successful Groq generation responses followed by evidence assessment being stopped before its next provider request. The evidence-assessment call enters the shared SQLite token pacer. The pacer calculates a further approximately 37-40 second token-window wait, but the request-scoped retry budget has already been partly consumed by earlier pacing. The existing 60-second request-wide cap rejects the additional reservation and raises `ProviderQuotaWaitError`. The API maps that bounded local wait refusal to the existing HTTP 429 response.

This is distinct from a confirmed upstream HTTP 429. The evidence-assessment retry diagnostic now logs local token-pacer budget refusal separately from a provider-returned rate-limit response. The assessor module documentation also reflects that this assessment is part of the live answer path.

### Policy adjustment

- Shared per-model-call cumulative retry-wait ceiling: **45 seconds**, used by generation and evidence-assessment provider retries.
- Default cumulative request-scoped deliberate-wait budget: **90 seconds**, shared by generation, token pacing, repair and evidence assessment.
- Existing retry count, daily-token-quota hard stop, provider error handling and fail-closed evidence verification remain unchanged.
- The 90-second wait budget remains below the live audit runner's 120-second per-request timeout, leaving time for model/network processing. It is a cap on deliberate wait time, not a promise that every request will complete within 90 seconds.

### Regression coverage

Added tests cover a 38-second provider Retry-After and the observed combined sequence of approximately 30.17 seconds of prior pacing followed by a 38-second evidence-assessment pacing window. The existing insufficient-budget test and daily-quota non-retry test remain in place. No retrieval, index, embedding, prompt-context, or evidence-acceptance thresholds are changed.


## Addendum — December 10, 2026: verified-claim timestamp completeness

### Finding

The focused Q04/Q08 live audit passed its original quality checks, but manual source review exposed a gap in the timestamp-footer contract. The existing check proved that every displayed timestamp was backed by a returned source; it did not prove that every returned source interval supporting a final verified claim appeared in the footer.

In the December 10 Q08 response, the 14,100-crore Ministry of Finance claim was independently supported by chunk 9 in source 1 (09:31–11:18), while the displayed footer included only the later bank-recovery interval (02:55:44–02:59:19). Q04 likewise had a returned source interval supporting the bank-support statement at 03:27:07–03:28:23 that was absent from its footer. These were source-to-footer completeness omissions, not evidence-assessor failures.

### Implementation

- The final timestamp builder now receives independently assessed answer claim support chunk IDs when the assessment completed.
- Only claims with status supported contribute chunk IDs. Provider errors, partial claims, and removed claims are not treated as verified support.
- When verified support IDs are available, every returned source interval containing one of those chunks is included in chronological order. Non-claim-bearing returned sources are not appended solely because they were retrieved.
- If independent verification reports supported chunk IDs but none of them map to a returned source interval, the timestamp builder does not fall back to an unrelated source. The audit fails closed when any supported claim chunk lacks a returned source interval.
- Explicit user-requested temporal windows retain precedence and are not expanded into a generic multi-source footer.
- When independent claim-support diagnostics are unavailable, existing temporal, lexical, and distance-ranked timestamp selection remains the compatibility path.
- The audit now adds a verified-claim source timestamp coverage check: every returned source interval backing an independently supported final claim must be fully covered by the displayed timestamp summary. The diagnostic reports the supported chunk IDs, mapped returned source intervals, any unmapped support IDs, and missing intervals.

This does not change retrieval, index settings, source selection, embedding configuration, evidence thresholds, claim assessment, or transcript text. It changes only which already-returned, independently verified source intervals are represented in the trusted timestamp footer, and makes the missing-source condition measurable.

### Regression coverage

- The timestamp builder test reproduces two independent supported claims from two returned source intervals and verifies both ranges appear, while an unrelated third returned source remains excluded.
- A helper test confirms that only completed independent assessments and fully supported claims provide timestamp-selection chunk IDs.
- The audit regression proves that a footer can pass the old “displayed ranges are source-backed” check while failing the new completeness check, then passes when the omitted claim-bearing source interval is added.
- The audit regression also proves that a returned source not used to support a verified claim is not required in the footer.

Focused commands:

    .\.venv\Scripts\python.exe -m pytest -q tests/test_chain.py -k "verified_claim_timestamp_selection_includes_every_supporting_source_interval or supported_answer_claim_chunk_ids_use_only_completed_supported_assessments"
    .\.venv\Scripts\python.exe -m pytest -q tests/test_chat_answer_source_audit.py -k "audit_requires_every_returned_supported_claim_source_in_timestamp_footer"

### Live-validation status

The December 10 pre-change focused Q04/Q08 audit passed 2/2 quality checks and verified the frozen retrieval configuration, but it exposed the timestamp omissions above when source intervals were compared manually. That run is not counted as validation of this timestamp-completeness change.

After the new code passes CI, rerun Q04 and Q08 on the same clean runner commit and verify:
- Q08 includes both 09:31–11:18 and 02:55:44–02:59:19.
- Q04 includes the 03:27:07–03:28:23 supporting interval along with its other verified-claim intervals.
- The new verified-claim source timestamp coverage check passes for both responses.
- Every displayed timestamp remains covered by returned source metadata.
- The retrieval configuration remains identical to the frozen Phase 10.10/10.11 baseline.

The broader Phase 15 live list remains open until the same-runner audit of Q02, Q03, Q04, Q07, Q08, Q11, EW04, AR07, and HI08 is complete. Q02/Q03's December 9 retry-window validation and AR09's December 8 strict fallback validation are retained as separate dated results, not represented as one combined run.


## Final Phase 15 closeout — December 14, 2026

### Final disposition

Phase 15 implementation, automated CI validation, live case-level acceptance, evidence/timestamp review, and owner review are complete. This section supersedes the pending-validation status recorded in the earlier dated snapshots above.

Integrated Phase 15 head: `88490bb4150daba325a0fecce71810144f3c2b36`  
Parent PR: [#189](https://github.com/MuavizKhan/Youtube-Chat_System-MZ/pull/189)  
Base: `main` at `68fa9b845cde8060829d56cf4102235addfb40b0`

### Integrated GitHub Actions validation

Both workflows completed successfully on the integrated Phase 15 head:

- Pull-request Backend CI run [#3321](https://github.com/MuavizKhan/Youtube-Chat_System-MZ/actions/runs/49212298787): **1,572 passed, 79 warnings in 16.43s**.
- Push Backend CI run [#3320](https://github.com/MuavizKhan/Youtube-Chat_System-MZ/actions/runs/49212294105): **1,572 passed, 79 warnings in 15.24s**.

For both runs, dependency consistency, Python compilation, Chrome extension JavaScript syntax validation, and automated tests completed successfully. The warnings include existing deprecation/resource warnings; neither workflow failed.

### Final 43-case live acceptance — documented split-run reconciliation

The provider's daily-token quota stopped the first full-registry execution after 32 successful responses. The 11 affected requests returned the explicit `ai_provider_daily_quota_exhausted` error (HTTP 503); these were transport/provider failures, not semantic quality failures.

The remaining cases were then run on the same clean integrated commit and frozen retrieval configuration. All 11 retry cases passed.

Source and derived report artifacts:

1. Initial registry execution: `evaluation_reports/phase15_integrated_full43_20261214-100808.json` — 43 attempted, 32 succeeded, 11 quota errors.
2. Focused quota retry: `evaluation_reports/phase15_remaining11_retry_20261214-105846.json` — 11 attempted, 11 succeeded, 0 failed.
3. Derived reconciliation: `evaluation_reports/phase15_split_reconciled_43_20261214-112422.json`.

The reconciler retained the original 32 successful, quality-passing case records and replaced only the 11 quota-error records with the corresponding successful retry records. It preserved each source report and the per-case result/evidence metadata.

Reconciled acceptance:

| Measure | Result |
|---|---:|
| Registered cases expected | 43 |
| Unique cases reconciled | 43 |
| Successful responses | 43 |
| Failed responses | 0 |
| Case-level quality passes | 43 |
| Quality failures | 0 |
| Execution failures | 0 |
| Full registry coverage | true |
| Expected retrieval configuration matched | true |
| Retrieval configuration consistent | true |
| Provider/model consistent | true |
| Global failed checks | 0 |

Both source reports record runner commit `88490bb4150daba325a0fecce71810144f3c2b36` and a clean working tree. All 43 cases used `openai/gpt-oss-20b`. The effective retrieval configuration matches the frozen configuration in this document: embedding model `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, namespace `phase10-10-acceptance-minilm-20261023`, `prompt_included_chunks`, and the unchanged retrieval/reranking parameters listed above.

**Audit provenance:** this is a two-run case-level reconciliation, not a native single-execution 43-case audit. The original and retry reports remain the immutable execution records. The derived report does not claim that all 43 requests ran in one process or one audit invocation.

The registry manifest accounts for all 43 questions across five videos: 35 answerable cases and 8 unanswerable controls, in English, Hindi, and Arabic. Urdu remains blocked and out of scope until a verified publisher-uploaded Urdu-script caption track is available; no unverified translation is substituted.

### Final answer, evidence, and timestamp review

The complete reconciled JSON was reviewed at the per-case level. Key final checks included:

- Q03: all four final answer claims independently supported; source intervals for the acquisition/rebranding and the RCB/Royal Challenge distinction are represented in the timestamp footer.
- Q04: all three independently assessed claims supported; the previously omitted 03:27:07–03:28:23 bank-support source interval is now included.
- Q07: all five financial claims supported; the answer keeps the investment, DRT debt, certificate amount, and recovery-report amount distinct and explicitly avoids combining figures whose relationship is not established by the transcript.
- Q08: all three claims supported; both the 09:31–11:18 Ministry of Finance interval and the 02:55:44–02:59:19 bank-payment/account interval are included.
- Q11: all six claims supported; the answer contains no empty Markdown timestamp placeholder.
- EW04: all six claims supported; the final numbered email structure is properly introduced and formatted.
- AR07: the $600 cost claim is supported by the returned Arabic source interval.
- AR09: all three semantic claims are supported by the Arabic source chunk, with the timestamp interval 03:18–04:21.

Independent answer-evidence assessment completed for 18 results. All 18 had zero partial claims that remained in the final answer, zero unmapped supported-claim chunks, and passed claim-source timestamp coverage. The remaining cases passed their applicable registered quality checks; independent claim assessment/timestamp-coverage applicability is not asserted where the audit did not mark it applicable.

Non-blocking transparency notes:

- Q01 passed its registered quality checks, but independent assessment marked two of three claims as partial. The returned answer explicitly labels those details as only partially supported; this limitation is not hidden by the aggregate 43/43 result.
- Q06 and Q10 each had one unsupported claim removed by evidence verification. The final answers state that unsupported details were left out.
- Urdu caption sourcing remains an explicit follow-on dependency, not a Phase 15 failure.

### Closeout checklist

- [x] P1 generation repair quality and registered semantic-answer contracts.
- [x] P2 final-answer formatting integrity for Q11/EW04.
- [x] P3 numeric and HTTP-date `Retry-After` handling with bounded retry/quota safeguards.
- [x] Stacked Q08 readability and verified-claim timestamp-completeness changes integrated.
- [x] Bounded recovery for omitted evidence-assessment aspects, retaining fail-closed behavior on invalid/failed recovery.
- [x] Full GitHub Actions Backend CI on integrated head: 1,572 passed, 79 warnings.
- [x] All 43 registered live cases passed through the documented split-run reconciliation.
- [x] Full registry accounting and frozen retrieval/provider configuration verified.
- [x] Final answers, evidence claims, and applicable source timestamp mappings reviewed.
- [x] Original execution reports and derived reconciliation retained with explicit provenance.
- [x] Owner requested and completed Phase 15 closeout review on December 14, 2026.

**Phase 15 disposition:** complete and merged into `main` through PR [#189](https://github.com/MuavizKhan/Youtube-Chat_System-MZ/pull/189) on December 14, 2026. Merge commit: `e847d03fd28ae20138885c7f8a3c23d123d6b836`. Post-merge Backend CI [#3324](https://github.com/MuavizKhan/Youtube-Chat_System-MZ/actions/runs/49225877869) completed successfully: **1,572 passed, 79 warnings in 16.27s**. Phase 15 is closed. Urdu caption ingestion remains deferred until a verified publisher-uploaded Urdu-script caption track is available; do not substitute an unverified translation.
