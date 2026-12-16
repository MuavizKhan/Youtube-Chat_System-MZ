# Phase 14.0 — Acceptance and closeout record

**Disposition:** Complete; all five gates accepted on 2026-12-16.  
**Closeout PR:** [#198](https://github.com/MuavizKhan/Youtube-Chat_System-MZ/pull/198)  
**Next phase:** [Phase 14.1 — unseen-video generalization corpus](https://github.com/MuavizKhan/Youtube-Chat_System-MZ/issues/199)

This record captures the live and automated evidence reviewed for Phase 14.0. The raw JSON/text reports remain in the local `evaluation_reports/` working directory unless separately committed; the filenames below are the source artifact identifiers and must not be mistaken for files stored in GitHub.

## Gate 0 — Runner and regression baseline

**Accepted.**

- The full automated suite and Python compilation passed in the Phase 14 remediation preflight.
- GitHub Backend CI run [#3361](https://github.com/MuavizKhan/Youtube-Chat_System-MZ/actions/runs/49722082432) completed successfully on PR #198 head `01bc5537fb34d33a0451d1a395ed7c265cd2ebdb`.
- That run completed dependency consistency validation, Python compilation for `Backend` and `tests`, Chrome-extension JavaScript syntax checks, and the automated test suite.
- The PR patch was reviewed for added trailing whitespace; none was found. The GitHub Actions job used a clean checkout of the exact head SHA.

## Gate 1 — Frozen 43-case answer/source acceptance

**Accepted as a quota-limited, two-session reconciliation — not a native single-process run.**

Frozen configuration:
- Namespace: `phase10-10-acceptance-minilm-20261023`
- Embeddings: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
- Provider/model: `openai/gpt-oss-20b`
- Citation policy: `prompt_included_chunks`
- Retrieval: `top_k=4`, `fetch_k=10`, `lambda_mult=0.7`, `max_distance=1.3`
- Context expansion/max chunks: `1/12`
- Dense semantic k/fetch k: `24/32`
- Dense anchor limit/min gap: `12/2`
- Dense context max chunks: `16`
- Dense facet rerank weight: `0.5`; reranker disabled.

Source reports:
1. `phase15_integrated_full43_20261214-100808.json`: 43 attempted; 32 succeeded; 11 failed due to provider quota exhaustion.
2. `phase15_remaining11_retry_20261214-105846.json`: the 11 failed cases were retried; 11/11 succeeded.
3. `phase15_split_reconciled_43_20261214-112422.json`: 43 unique cases reconciled; 43 succeeded; 0 failed; all 43 per-case quality checks passed; no missing or duplicate cases; exact expected/effective RAG configuration; consistent provider model and effective configuration.

Both source runs report the same clean runner commit: `88490bb4150daba325a0fecce71810144f3c2b36`. The backend process was stopped and restarted and the API key was rotated between sessions because the provider's free-tier quota was exhausted. No model or tested RAG setting changed. The consolidated report has `is_native_single_run_audit=false` and `source_run_count=2`; this limitation is preserved rather than represented as one uninterrupted process.

**Acceptance rule clarified:** batches must use the same clean runner commit, provider model, and effective RAG configuration. A quota-driven backend restart or credential rotation is allowed when it is documented as a new session and does not change those settings. Preserve all source reports, retry only transport/quota-failed cases, and reconcile only those failed cases. Never rerun successful semantic responses just to obtain a preferred stochastic answer.

## Gate 2 — Isolated unseen-video indexing smoke

**Accepted.**

Source report: `phase14_0_unseen_video_smoke_20261215-191028.json`.

- Five manifest cases passed; zero failed.
- Four previously unregistered videos passed.
- Both auto-generated and publisher-uploaded caption tracks were observed.
- Three transcript timeline classes were observed (short, medium, and long).
- Required coverage and overall quality flags passed.
- The runner's repeated-index check requires the second `POST /index` to return `ready/reuse` and verifies that `index.faiss`, `index.pkl`, and `metadata.json` hashes remain unchanged.
- Stable transcript failure behavior remains covered by the automated test suite, including the known transcript-disabled, unavailable/no-transcript, and invalid-video failure paths.

The smoke was isolated under `phase11-0-unseen-video-smoke`; the frozen benchmark namespace was not repurposed.

## Gate 3 — Whole-video overview and technical-identifier checks

**Accepted.**

Whole-video overview results:
- Video `YcAYmIFtA0o`: 185 indexed chunks, 8 sections, 8 map calls, 7 verified points, timeline coverage `1.0`; the terminal end-cap finding was verified.
- Video `OlLEyrOHiM8`: 31 indexed chunks, 7 sections, 10 map calls, 7 verified points, timeline coverage `1.0`; verified end-cap findings were retained.

Technical-identifier positive control:
- The Hindi auto-caption Ollama case returned the documented `ollama pull` and `ollama rm` spellings.
- The answer explicitly disclosed that `ollama rm` is a canonical normalization of the speaker's “R”, not a verbatim transcript quote.
- Diagnostics recorded the authoritative vendor CLI reference, `transcript_rewritten=false`, and `verbatim_quote=false`; transcript evidence and timestamps were not rewritten.

Negative control:
- The AI-actors case in `OlLEyrOHiM8` preserved the plural “actors”.
- No unrelated `ollama pull` or `ollama rm` normalization was applied; normalization count was zero.

Both live controls passed. Unit tests also cover the positive command cases and negative/ambiguous cases.

## Gate 4 — Transcript provenance and no-contamination review

**Accepted.**

The provenance review is recorded in `phase14_0_gate4_provenance_20261216-143645.txt`.

- `YcAYmIFtA0o`: source `youtube_browser_captions`; fingerprint `298ddf56f93bfd4c07bc48d5206c2b2e7a925d6ce6d8b884ef0d6ebda6bf3dd3`; Hindi auto-generated track; 1,302 segments; 140,645 characters; timeline 0–10,171 seconds; 185 chunks.
- `OlLEyrOHiM8`: source `youtube_browser_captions`; fingerprint `e62eeb25f435e7d9dc09aecb10ef9a7e270a18ca7bd0c3d6b2da25c47a7b6c0f`; English auto-generated track; 192 segments; 24,314 characters; timeline 0–1,504 seconds; 31 chunks.
- For both videos, staged/indexed fingerprints and language/track/statistics matched, index status was `ready`, repeat indexing returned `ready/reuse`, and SHA-256 hashes for `index.faiss`, `index.pkl`, and `metadata.json` remained unchanged.

## Limitations and non-closure items

- Urdu remains unverified. Do not claim validated Urdu support until an actual publisher-uploaded Urdu-script caption track passes end-to-end verification.
- Videos without an accessible caption track are not covered by this caption-based pipeline; an audio-transcription fallback remains a separate product/privacy/legal decision.
- Issue [#142](https://github.com/MuavizKhan/Youtube-Chat_System-MZ/issues/142) is a separate Phase 11.0 issue. This record closes Phase 14.0 acceptance, but does not silently close #142; review its original issue-level criteria separately.

## Decision

Phase 14.0 acceptance is complete. The next milestone is Phase 14.1, tracked in [issue #199](https://github.com/MuavizKhan/Youtube-Chat_System-MZ/issues/199).