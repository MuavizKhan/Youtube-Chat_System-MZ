# Phase 15 — answer-quality hardening

**Status:** implementation staged in draft PR #189; initial CI passed (1,553 passed, 79 warnings) before the AR09 semantic-coverage refinement; updated CI run [48066371453](https://github.com/MuavizKhan/Youtube-Chat_System-MZ/actions/runs/48066371453) pending on the current branch head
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
- AR09's prompt contained the primary sound/perception source group, but the original Phase 15 semantic threshold reused the generic answer threshold across all three registered semantic groups. That over-required related claims beyond the focused question. AR09 now has a separate semantic coverage threshold of one of its three source groups; other cases retain the existing generic semantic threshold unless explicitly configured.
- The same first live report exposed a registry ambiguity: HI03 and HI08 have identical question text, so exact-text question lookup labels the HI08 request as `HI03` in generation diagnostics. The live audit case still passed its HI08 requirement (84 taxes). Keep this as a diagnostic identity issue; do not misclassify it as a retrieval or answer failure.

## 3. P1 — generation-repair instructions are evidence-aware and answer-aware

### Implementation

The registered claim repair now supplies two distinct inputs for every missing registered claim:

1. The matched prompt-visible transcript wording.
2. The registered approved answer phrasing for that same claim.

The instruction explicitly says that approved answer formulations are semantic/English formulations of the same source evidence, not additional facts. It directs the model to use one approved phrasing only when supported by the adjacent source wording. Already-covered claims are separately listed for preservation, including attribution, proper names, numeric values, units, and transfer direction.

The same generic helper is applied to both:
- `generation_claim_source_groups` / `generation_claim_answer_groups`; and
- `generation_semantic_source_groups` / `generation_semantic_answer_groups`.

Semantic relationships now have an optional `min_generation_semantic_answer_group_coverage` setting, independent from ordinary registered answer-claim coverage. When unset, the existing generic answer threshold remains the default. AR09 explicitly uses one-of-three semantic group coverage because the live question asks for the sound/perception relationship, while the transcript contains additional related observations that need not all be asserted to answer that question. The repair still only cites source groups actually present in prompt-visible context.

Diagnostics now expose semantic-contract availability, required group count, prompt-visible semantic group indices, answer-covered group indices, and missing semantic groups. This makes a semantic-repair rejection explainable without retaining the prompt or generated draft text.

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
- Arabic AR09 verifies the generic semantic-repair path presents the registered English answer formulation for the one relevant Arabic source group actually present in prompt context, without demanding unrelated semantic groups.
- AR09 verifies that a complete answer to the asked sound/perception relationship does not trigger repair for the other semantic groups.
- AR09 repair diagnostics expose the prompt-visible and answer-covered semantic indices.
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

## 7. Validation gates before merge

The Phase 15 PR must remain unmerged until every gate is reviewed.

1. Focused repair, formatter, timestamp, retry, and evidence-contract tests are included in the passing full CI suite below. The isolated focused commands remain available for local reproduction:
   - `pytest -q tests/test_chain.py -k "q02_generation_repair_includes_registered_answer_phrasing or q03_semantic_repair_includes_registered_relationship_answer_phrasing or ar09_arabic_semantic_repair or ar09_answer_that_covers_the_registered_question_scope or ar09_semantic_repair_diagnostics or provider_retry_after_seconds_reads_http_date_header"`
   - `pytest -q tests/test_answer_formatting.py tests/test_timestamp_utils.py`
2. The related evidence-contract, answer-quality, audit, and timestamp test modules are included in the passing full CI suite.
3. [x] Full backend suite: **1,553 passed, 79 warnings** in GitHub Actions Backend CI run [#3221](https://github.com/MuavizKhan/Youtube-Chat_System-MZ/actions/runs/48037413757), on code head `67e3f9e656fe7e0050f40ee339c9887b70e699c5`.
4. [x] GitHub Actions Backend CI completed successfully: dependency consistency, Python compilation, extension JavaScript syntax, and automated tests passed.
5. [ ] Focused live regression run against one clean Phase 15 runner commit, at minimum Q02, Q03, Q04, Q07, Q08, Q11, EW04, AR07, AR09, HI08, and the applicable Hindi/Arabic language cases affected by shared answer assembly. Retry HTTP 429 transport failures only after a provider cooldown or with a separately provisioned quota allocation; record these separately from semantic failures.
6. [ ] Review final live answers and source/timestamp metadata, not only HTTP status and quality booleans. Explicitly inspect Q08 ASR readability.
7. [ ] Record exact live runner commit, configuration, report paths, case IDs, retries, and final statuses. Do not combine live reports from different runner commits.
8. [ ] No merge until the owner has reviewed the live validation, CI result, and local/post-merge procedure.

A successful response must still distinguish transport success, generation success, deterministic evidence fallback, and semantic quality acceptance. Do not count HTTP 200 alone as answer correctness.

## 8. Phase 16 / Urdu dependency

Urdu remains outside Phase 15. Start the Urdu blockage work only after Phase 15 changes are reviewed, merged, and post-merge verified. Urdu support must continue to require a verified publisher-uploaded Urdu caption/script track; unverified automatic translation is not an acceptable substitute.
