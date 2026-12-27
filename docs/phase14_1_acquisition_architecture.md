# Phase 14.1 acquisition architecture

**Purpose:** make the 30-video acquisition corpus reproducible without weakening transcript, route, or index acceptance requirements.

## Root-cause diagnosis

1. **Discovery depended too heavily on one search phrase.** YouTube search is a ranking surface, not a catalogue API. An empty result for one phrase must not end candidate discovery. Search results are untrusted candidate IDs; active-player metadata and caption timestamps decide admission.
2. **Modern panel parsing made an unsupported cross-array index assumption.** The previous parser indexed a separate timed-marker array with each panel item's `index`, then required a millisecond time to match an integer-second seek command. The transcript item's own `timelineItemViewModel.timestamp` is the stable start anchor. Parse that item-owned timestamp rather than assume two separately emitted arrays share indexing.
3. **The continuation VSSID is the selector the extension sent.** Its echo proves the selector round-trip, not independently that the panel selected the requested language and generated/manual variant. Response-owned selected language/kind evidence or the exact player timed-text witness is still required.

## Target architecture

```mermaid
flowchart TD
    A[Slot requirements] --> B[Query plan builder]
    B --> C[Search phrases x duration buckets]
    C --> D[Deduplicate candidate IDs]
    D --> E[Active player inspection]
    E --> F{Exact language, variant, domain and feasible runtime?}
    F -- no --> X[Record rejection]
    F -- yes --> G{Requested acquisition route}
    G -- player timed-text --> H[Capture exact player track]
    G -- transcript panel --> I[Select exact track + transient witness]
    I --> J[Native get_panel request]
    J --> K[Worker-side item timestamp parser]
    K --> L{Panel-owned track proof?}
    L -- yes --> M[Verify transcript completeness]
    L -- no --> N[Compare with exact player witness]
    N --> O{99.5% ordered coverage and timestamps pass?}
    O -- no --> X
    O -- yes --> M
    H --> P[Stage browser transcript]
    M --> P
    P --> Q[Existing frozen index pipeline]
    Q --> R[Fingerprint + metadata + reuse proof]
    R --> S[Corpus matrix and route quotas]
    S --> T[Accept case]
```

## Component responsibilities

| Component | Responsibility | Must not do |
|---|---|---|
| Candidate query planner | Generate independent language/domain phrases and applicable duration buckets; report result/empty/error per phrase | Decide language, track type, domain or final timeline |
| Player inspector | Verify video identity, title/description clues, exact caption language and variant; runtime screens impossible timeline classes only | Trust search-card metadata as player proof |
| Player timed-text route | Capture the exact active-player track | Silently substitute language or track |
| Transcript-panel route | Request native panel; parse item-owned text/timestamps; preserve panel provenance | Label player timed-text content as panel content |
| Player witness | Corroborate panel content when panel-owned selected-track evidence is absent | Enter staged transcript or report |
| Browser staging/index | Preserve transcript fingerprint, source route, track metadata and frozen config | Change retrieval, generation, chunking or namespace |
| Acceptance runner | Verify frozen quotas and repeat-index reuse | Relax matrix or infer missing evidence |

## Capture state machine

1. `DISCOVERED`: candidate ID from one or more search phrases.
2. `PLAYER_VERIFIED`: player confirms video, language/variant and domain; runtime only screens impossible durations.
3. `ROUTE_CAPTURED`: explicitly requested route returns transcript content; no route substitution.
4. `TRACK_VERIFIED`: panel-owned selected language/variant evidence proves panel track, or panel text/timestamps pass exact player-witness comparison.
5. `INDEX_READY`: staged and persisted fingerprints, route, track metadata and timeline agree.
6. `REUSE_PROVED`: second index request returns ready/reuse with unchanged FAISS and metadata files.
7. `ACCEPTED`: slot and corpus matrix constraints pass.

## Modern transcript-panel parser contract

The page MAIN world performs the same-origin `get_panel` request and returns bounded JSON to the extension service worker. The worker parses through the standalone, unit-tested `modern_panel_parser.js` module.

The parser uses `timelineItemViewModel.timestamp` as each item's start timestamp, cross-checks its seek command when present, skips explicit chapter-only and timestamp-only elements, and rejects unknown structures, out-of-order times, continuations, empty text and coverage below 95%. It enforces the existing segment/character caps and emits no transcript text in diagnostics.

When panel-owned language/kind evidence is absent, the exact player timed-text witness remains mandatory. Panel text must pass the unchanged 99.5% ordered five-token-shingle check and first/last timestamp checks. The witness is removed before staging.

## Frozen constraints

This architecture does not change the 30-case corpus, language/type/timeline/domain/channel/style matrix, minimum two examples per route per language, 95% panel coverage, 99.5% witness coverage, namespace `phase14-1-unseen-video-corpus-20261216`, embedding model `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, chunking, retrieval, generation, index fingerprints or repeat-index reuse gates.

A green test suite validates deterministic parser behavior, not live YouTube compatibility. The panel route is proven only when a new case reaches index-ready with `transcript_acquisition_method = youtube_transcript_panel`.
