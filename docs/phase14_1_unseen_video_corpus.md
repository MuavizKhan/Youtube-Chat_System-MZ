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

Require at least two examples of each route per language. The automated intake
driver now explicitly requests whichever route is still below its per-language
minimum and fails closed if that route is unavailable for a candidate. This
prevents route coverage from depending only on whether timed-text happens to
fail. The extension persists the observed route as
`transcript_acquisition_method`; legacy indexes and older extension clients
remain compatible.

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

From the repository root in PowerShell. The initial local template commit may be one commit ahead of the remote branch, so rebase it rather than using `--ff-only`:

```powershell
git status --short
git fetch origin
git switch phase/14-1-unseen-video-corpus-20261216
git rebase --autostash origin/phase/14-1-unseen-video-corpus-20261216
git rev-parse HEAD
git status --short
```

Do not reset or discard the local candidate manifest commit. If the rebase reports a conflict in `evaluation_data/phase14_1_unseen_video_corpus.json`, stop and preserve the file; do not resolve it by accepting the blank template.

### 2. Validate code and tests

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_browser_transcript_ingestion.py tests/test_indexing_metadata.py tests/test_extension_caption_ingestion.py tests/test_phase14_1_unseen_video_corpus.py tests/test_phase14_1_automated_intake.py -q
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m compileall -q Backend tests scripts
git diff --check
```

The GitHub Actions workflow validates the Chrome extension JavaScript syntax. A local `node --check` is optional; Node.js is not required for the Python browser driver.

Do not start candidate intake with failing tests or a dirty tree.

### 3. Install the optional browser automation dependency

The regular application dependencies are unchanged. Install the separate pinned Playwright dependency and its bundled Chromium browser:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-phase14-automation.txt
.\.venv\Scripts\python.exe -m playwright install chromium
```

The automation uses a dedicated persistent Playwright Chromium profile with this checkout's unpacked extension. It does not take over the user's normal Chrome profile. Playwright requires a persistent Chromium context for extension loading; see the [official extension guide](https://playwright.dev/python/docs/chrome-extensions).
Before discovery, the runner verifies the loaded `background.js` service worker's immutable build ID and extension manifest version against the current checkout. If the persistent profile is still running an older worker, intake stops before any candidate is processed and reports the expected and loaded build identities. Capture diagnostics also record the responding background build ID.
The extension's MAIN-world timed-text interceptor is installed at `document_start` and is also injected during service-worker lifecycle recovery for already-open YouTube tabs. The runner's worker identity check verifies the exact background build; the manifest entry and extension tests verify the document-start interceptor configuration.

### 4. Start the isolated backend

Set the namespace and frozen embedding model **before** starting the backend:

```powershell
$env:RAG_INDEX_NAMESPACE = "phase14-1-unseen-video-corpus-20261216"
$env:HF_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
.\.venv\Scripts\python.exe -m uvicorn Backend.app:app --reload --host 127.0.0.1 --port 8000
```

Leave this terminal running. The automation will launch a separate Chromium window and load the repository extension.

### 5. Run automated candidate discovery, capture and indexing

In a second PowerShell terminal, from the repository root:

```powershell
$env:RAG_INDEX_NAMESPACE = "phase14-1-unseen-video-corpus-20261216"
$env:HF_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
.\.venv\Scripts\python.exe scripts/phase14_1_automated_intake.py
```

This is the bulk workflow; do **not** copy the blank template over the generated manifest and do not open videos manually. The script searches YouTube for each language/domain/timeline slot using localized short-, medium- or long-form query hints, opens candidate videos in its dedicated browser session, reads the actual player metadata and caption tracks, requests the exact language plus generated/manual variant through the extension, waits for the staged browser transcript and ready index to share the same fingerprint, and incrementally writes accepted slots to `evaluation_data/phase14_1_unseen_video_corpus.json`. Search hints only improve candidate discovery; the indexed caption timestamps remain authoritative for timeline classification.

For publisher-uploaded/manual slots, YouTube's Subtitles/CC filter is only a discovery hint. It can return videos whose requested-language track is auto-generated, or videos that expose captions only in another language. The active player inventory must still expose the requested language with a publisher-uploaded track (`kind` absent/empty); the filter result or a CC badge alone is not acceptance evidence.

The automation excludes all frozen benchmark/smoke IDs and both Phase 14.0 overview videos. It rejects live/invalid videos, missing caption tracks, wrong language/type, mismatched caption timelines, mismatched content-domain clues and channels that exceed the limit. It does not fall back to the backend transcript API for an exact-track bulk request. It retains candidate rejection reasons in a timestamped intake report. It stores no transcript text in the manifest or report.

For a targeted slot probe, repeat `--case-id` to select the slot and use `--exclude-video-id` for known rejected candidates. For U14-03, the previous panel probe established that `E4KANa7aIHI` exposed no visible transcript action, so skip it on the next run:

```powershell
.\.venv\Scripts\python.exe scripts/phase14_1_automated_intake.py `
    --case-id U14-03 `
    --exclude-video-id E4KANa7aIHI `
    --max-capture-attempts-per-slot 5
```

The exclusion flag may be repeated. The runner also remembers the r11 non-retryable `NO_TRANSCRIPT_CONTROL` result in prior intake reports and skips those video IDs for the same acquisition route, language and generated/manual variant across later slots. Transient timeouts, a clicked control that did not open a panel, and incomplete panel loads remain retryable. A limit of `1` is for a single-candidate diagnostic only; omit the limit for bulk intake or choose a higher limit when candidate rotation is intended.

The browser window may show YouTube search results and candidate videos while the script works. Keep it open until the script exits. Public videos are the target; if YouTube requires a consent or sign-in action, complete that browser prompt once and let the run continue. A run can stop with fewer than 30 accepted cases if YouTube blocks discovery/capture or the required mix of both browser acquisition routes is unavailable. It preserves completed slots; rerun the same command to resume.

The domain is inferred from multilingual player title/description clues. Speaking style is a metadata heuristic with a domain fallback, not an audio adjudication; accent/variety remains `not_assessed`. Review those fields before final acceptance.

### 6. Commit the generated manifest and intake report

After the automation reports `ready_for_acceptance`, commit both the generated 30-case manifest and its timestamped intake report so the subsequent clean-tree acceptance runner can start:

```powershell
git status --short
git add evaluation_data/phase14_1_unseen_video_corpus.json evaluation_reports/phase14_1_automated_intake_*.json
git commit -m "data: register Phase 14.1 automated corpus intake"
git status --short
```

Do not commit a partial manifest as ready. If the script reports `automated_intake_in_progress`, review its report and rerun the intake after the recorded blockers are addressed.

### 7. Run corpus acceptance

With the backend still running and the committed ready manifest in the same checkout:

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


### Transcript-panel route follow-up (2026-12-20; r11 supersedes r10)

The r10 fallback that accepted a sole expanded engagement panel was unsafe: YouTube can expand unrelated ads, comments, chapters or structured-description panels independently of the transcript. The r11 detector now accepts an expanded panel only when it contains transcript rows or explicit transcript-specific identity; it never infers identity from the number of expanded panels. The Show transcript action is searched only inside a visible transcript-description section, with ancestor-aware visibility checks, and generic Transcript tabs or Close transcript controls are not click targets.

The standalone DOM probe for `E4KANa7aIHI` found both transcript panels hidden, no visible Show transcript control and zero modern/legacy transcript rows after expanding the description. The extension now reports this state as `NO_TRANSCRIPT_CONTROL`, separately from a clicked control that does not open a panel (`TRANSCRIPT_PANEL_NOT_OPENED`) and an identified panel that renders no rows (`TRANSCRIPT_PANEL_INCOMPLETE`). The 95% timeline coverage gate and exact-track validation remain unchanged. Extension version 1.5.3; background build `phase14-1-transcript-panel-strict-discovery-20261220-r11`; timed-text interceptor remains r8.

The intake driver supports explicit `--exclude-video-id` flags and remembers non-retryable UI failures in timestamped reports. Automatic exclusions are scoped to the video, acquisition route, language and generated/manual variant, so transient failures and other capture routes remain eligible.


### Transcript-panel staging timeout alignment (2026-12-19)

The automated intake now scales the staging wait to the extension's duration-based transcript-panel scroll budget (up to four minutes) plus a 30-second margin. Player timed-text captures retain the configured timeout. The runner also stops waiting as soon as the content script reports an explicit extension-side preparation failure, preserving the returned error code/message in the attempt log rather than spending the full timeout on candidates with no transcript panel.


### Early exact-track request handoff (2026-12-21; extension 1.5.4 / r12)

A live manual retry exposed a request-handoff gap: after the YouTube page
finished loading, the address bar no longer contained the internal
`ytai_capture_language`, `ytai_capture_generated` and
`ytai_capture_method` query values. The `document_idle` content script
therefore recorded `requested_capture: null`. Because the video's index was
already ready, the service worker correctly returned the existing index
without executing the requested transcript-panel acquisition. The visible
`Ready` UI state was accurate for index availability, but it did not prove
that the requested acquisition route had run.

The exact mechanism that removed the parameters (HTTP redirect versus
client-side URL normalization) was not established from the post-load address
bar alone. Extension version 1.5.4 adds an isolated-world
`capture_request_bootstrap.js` content script at `document_start`. It
snapshots the initial video ID and the three allowlisted request preferences
before page scripts execute, then publishes a small DOM data attribute for
the later `document_idle` UI script. The UI script consumes and removes that
payload only when its video ID matches the active video. Current-URL
parameters remain preferred for later YouTube SPA navigations.

The payload contains no complete URL, cookies, transcript text or
authentication material. The existing service-worker preference validator,
exact-track checks, fail-closed behavior and ready-index semantics are
unchanged. The capture diagnostic adds `capture_request_source` so a future
operator can distinguish an early snapshot from parameters that remained in
the URL or were already absent at document start.

**Required verification before treating this blocker as resolved:** reload
the unpacked 1.5.4 extension, retry one exact Arabic publisher-uploaded panel
request, confirm the diagnostic contains the exact requested preferences and
`capture_request_source = "document_start_bootstrap"`, then verify a new
`POST /index/browser-transcript`, panel-route values in both staged and
indexed metadata, and fingerprint equality. A `Ready` label or an existing
`youtube_player_timedtext` index is not sufficient. If the diagnostic reports
`document_start_no_capture_parameters`, the parameters were absent before
the extension's earliest injection point and the request transport must be
investigated further.

This handoff patch does not relax the 30-video corpus, per-language route
quotas, transcript completeness, exact-track or indexing acceptance gates.


### Same-video retry retention

The document-start payload is consumed and its DOM attribute removed once.
The exact preferences then remain in the isolated content script's memory
for that same video, so a failed transcript-panel attempt can be retried
without relying on the normalized address bar. They are cleared when the
active video ID changes. Retry diagnostics use
`document_start_bootstrap_reused` or `current_url_reused`; a retry must
still pass the normal background validation and live transcript/index
acceptance checks.

### Exact transcript-panel language confirmation (2026-12-21; extension 1.5.5 / r13)

A live attempt for an Arabic publisher-uploaded track showed English transcript
rows in YouTube's rendered panel even though the extension had selected the
requested Arabic player track. Review found that the panel capture accepted
the player's selected track when the panel's own language indicator did not
match. This could mislabel stale English rows as Arabic.

The r13 correction requires the rendered transcript panel's own language
indicator to match the requested caption language and generated/manual
variant before reading any transcript rows. The extension waits up to five
seconds for the panel label to catch up with the player selection, then fails closed with
`TRANSCRIPT_PANEL_TRACK_MISMATCH` if the label is absent or does not match.
The failure diagnostic reports the panel label and non-text track identity
only. Extension version `1.5.5`; background build
`phase14-1-transcript-panel-language-confirmation-20261221-r13`; timed-text interceptor remains r8.

The earlier `accepted / queued` response is not proof that the captured rows
were Arabic. Re-check the staged transcript and index metadata after reloading
the updated extension. Do not count an English transcript as an Arabic corpus
candidate or modify the frozen corpus gates.


### Native transcript launcher click-target correction (2026-12-23; extension 1.5.9 / r17)

The 2026-12-23 intake report showed a useful distinction between candidate
filtering and panel acquisition. The isolated U14-23 attempt did not reach
browser capture: its only candidate was rejected because the player metadata
classified it as `interviews_podcasts`, not the slot's required
`news_explainers` domain. That run therefore says nothing about panel
activation.

The broader 30-slot run processed every slot but accepted only 6/30. Each
language had two accepted `youtube_player_timedtext` cases and zero
`youtube_transcript_panel` cases. One Arabic publisher-uploaded candidate
(`p-OXIH5JG68`) passed the player/domain filters and exposed three visible
nested representations of the Show transcript control
(`ytd-button-renderer`, `yt-button-shape`, and an inner `button`). The
capture code previously selected the first DOM match, which could be the
outer custom-element wrapper, then called `.click()` on that wrapper. The
diagnostic still showed an expanded `PAmodern_transcript_view` panel but
zero timestamped rows.

The r17 correction prefers native actionable controls
(`button`, `[role=button]`, `tp-yt-paper-button`, or `a`) over custom
wrappers and records `show_transcript_click_target_tag` in the panel
diagnostic. Extension version is `1.5.9`; background build is
`phase14-1-transcript-panel-native-button-click-20261223-r17`; the
timed-text interceptor remains r8.

**Live verification is still pending.** After CI passes, reload extension
1.5.9 and repeat a targeted panel-route attempt. A passing result requires
actual timestamped rows, exact panel language and generated/manual identity,
the requested `youtube_transcript_panel` acquisition method, staged/index
fingerprint equality, and at least 95% timeline coverage. An expanded panel
with zero rows remains a failure. No corpus threshold or candidate-domain
gate was changed.


### State-driven transcript-panel activation (2026-12-23; extension 1.5.10 / r18)

The two browser DOM probes corrected the r17 diagnosis. The first probe was
on a 26-second Shorts page: it exposed no transcript section, and its attempted
description-expander locator timed out. The corpus intake already excludes
Shorts for the transcript-panel route; this probe must not be treated as a
valid long-form panel candidate.

The second probe opened the same video through the standard `/watch?v=` route.
It showed a visible `more` control inside the primary
`ytd-watch-metadata ytd-text-inline-expander#description-inline-expander`,
while the transcript section was still hidden beneath
`ytd-structured-description-content-renderer#structured-description`.
A second transcript-section copy was inside a hidden engagement panel.
The r17 implementation used a broad `#expand` lookup and did not record
whether the intended description expander had actually been activated.
Worse, when it could not find a visible transcript launcher, it manually set
the engagement panel's `visibility` attribute to EXPANDED. That changed a DOM
attribute without invoking YouTube's own panel activation/data-loading flow,
which could create a false expanded-panel signal with zero rows.

The r18 correction:
- Finds the description expander only inside the primary watch-metadata
  description and filters out hidden controls and engagement-panel duplicates.
- Clicks that expander first, then waits for the transcript section to become
  visible before searching for the Show transcript launcher.
- Clicks the native launcher and waits for YouTube to expose a genuinely
  visible, expanded transcript panel.
- Removes the direct `visibility` attribute mutation entirely. A panel is not
  considered open merely because its DOM attribute says EXPANDED; the panel
  itself and at least one transcript row must be visible.
- Adds diagnostics for description-expander candidates, whether an expander
  was clicked, structured-description hidden/visible state, hidden ancestors
  of transcript sections, launcher click attempts, and panel visibility.

The exact-language and generated/manual panel confirmation, staged/index
fingerprint equality, route provenance and 95% timeline coverage requirements
are unchanged. Extension version is 1.5.10; background build is
`phase14-1-transcript-panel-state-driven-activation-20261223-r18`.
The live browser re-test is still required before accepting any panel-route
candidate or rerunning the 30-slot intake.

### r19 live finding and r20 diagnostic-first follow-up (2026-12-23)

The r19 U14-30 attempt used extension 1.5.11 / background build
`phase14-1-transcript-panel-description-expander-polling-20261223-r19`.
The report
`evaluation_reports/phase14_1_automated_intake_20261223-161644-381843-206223d8.json`
records 6 accepted cases out of 30, six unique channels, and no transcript-panel
acceptances. Each language still had two `youtube_player_timedtext` examples
and zero `youtube_transcript_panel` examples.

Two Arabic publisher-uploaded candidates, `p-OXIH5JG68` and `--2KvPiR3Q4`,
reached `TRANSCRIPT_PANEL_TRACK_MISMATCH`. Both diagnostics showed
`panel_language = null`, `panel_track_label_match = false`, and null player
selected language/kind. The candidate had advanced past the earlier missing
transcript-control failure; this is now the track-evidence stage, not a
description-expander timeout. The report did not include the active panel
target ID or language-control inventory, so it does not by itself establish
which panel implementation was active at the moment of rejection.

The exact-track gate is retained for the reason recorded in the r13 history:
the player once selected Arabic while the rendered transcript rows remained
English. The current code allows both modern and legacy panel targets, but its
language reader checks only the legacy footer label and a transcript-language
ARIA label. Thus the code has an evidence-contract mismatch: discovery supports
two panel implementations while verification has only the legacy-shaped
language evidence. The missing live DOM evidence is whether the modern panel
has another stable, panel-owned signal. Do not remove the r13 gate or count
either candidate as accepted.

Extension 1.5.12 / background build
`phase14-1-transcript-panel-track-diagnostics-20261223-r20` adds the active
panel identity, panel language/menu-control inventory, row counts, existing
panel-discovery snapshot, and bounded player track-selection/track-list
diagnostics to the mismatch response. It preserves the legacy reader,
all original failure conditions, and every acceptance threshold. The
diagnostic does not record transcript row text.

**Next action after current-head CI passes:** reload the 1.5.12 unpacked
extension and run one exact Arabic publisher-uploaded panel probe. Do not
repeat the r19 candidates unchanged before inspecting r20. Use the diagnostics
to decide whether a modern panel-owned identity signal exists. A selector or
metadata parser may be added only when it can prove both language and
generated/manual kind for the displayed rows. If no trustworthy panel-owned
signal exists, the modern panel remains ineligible for exact-track intake.

### Exact manual/generated verification audit (2026-12-23; source review during r20)

The panel verifier also needs to be audited for independent track-variant evidence.
For exact requests, `eligibleTracks` is already filtered by the requested language
and generated/manual flag; `orderedTracks` is built from that filtered list.
The current `findPanelTrack()` searches `orderedTracks`, then the
`panelConfirmsRequestedTrack()` check reads the `kind` from that same selected
object. A generic panel label such as a language name alone may therefore map
back to the requested variant without proving that the visible panel itself
selected it.

r20 exposes both `player_available_track_candidates` (the complete bounded
player track list) and `player_eligible_requested_track_candidates` (the
request-filtered subset). Review those against the panel's own label/control
evidence. If two variants cannot be distinguished by a panel-owned value,
the route must remain unverified. A future change must not infer the panel
variant from the request filter or player CC selection; it must identify the
rendered panel's selected track independently or fail closed.

### r21 independent exact-variant resolution (2026-12-24)

The r20 code audit identified a circular verification path: exact-request
`eligibleTracks` were filtered by requested language and generated/manual
kind, `orderedTracks` was built from that subset, and the panel label matcher
searched `orderedTracks`. A generic panel label could therefore be mapped
back to the already-requested variant.

Extension 1.5.13 / background build
`phase14-1-transcript-panel-independent-variant-match-20261224-r21`
changes the panel label resolver to search the full player `captionTracks`
inventory. The label must match exactly one exposed track. The matched track's
language and generated/manual kind are then checked against the exact request.
No match or multiple matches fails closed. The mismatch response records the
match count, ambiguity flag and bounded matching track identities.

This preserves the r13 stale-English protection and removes the request-filter
circularity without changing corpus quotas or timeline/fingerprint gates.
It does not solve a modern transcript panel that exposes no trustworthy
panel-owned language label; that remains a separately documented live-DOM
investigation. Do not start bulk intake until the modern panel is proven or
remains safely excluded and the live route quota can be met.

After current-head CI passes, run one targeted exact-track panel probe and
verify the unique panel-track match plus staged/index language, track type,
route and fingerprint before resuming intake.

### r22 modern panel endpoint and exact vssId verification (2026-12-24)

r20 showed that the current modern transcript UI may expose no language
selector; r21 also removed the circular mapping from request-filtered tracks.
The next fix is to use the modern transcript panel's own data endpoint.

Independent reverse-engineering research documents
`POST /youtubei/v1/get_panel` with panel ID `PAmodern_transcript_view`.
The observed protobuf `params` include video ID, mode and an optional exact
caption `vssId` in field 6. The response continuation identifies the selected
video and track, while transcript items reference a separate timing entity by
global index. This is an undocumented YouTube protocol, not an official API;
the independent research warns that an invalid track ID may still return
HTTP 200 with the default transcript. The implementation therefore treats the
response's selected video and track IDs as mandatory proof and rejects a
missing or mismatched echo.

Extension 1.5.14 / background build
`phase14-1-modern-panel-get-panel-exact-vssid-20261224-r22` implements this
modern-panel path with dynamic WEB client configuration, exact `vssId`,
response selection verification, timing-index validation and the unchanged
95% / segment / character limits. It uses no pinned WEB client version and
does not send browser cookies. The strict r21 legacy DOM fallback remains
available when the modern endpoint cannot be used; a server-confirmed video
or track mismatch stops rather than falling back.

The route remains recorded as `youtube_transcript_panel`, now sourced from
YouTube's modern transcript-panel endpoint rather than relying on the modern
DOM's absent language dropdown. This changes no embedding, retrieval,
generation or index reuse behavior.

**Live verification remains mandatory:** run one exact Arabic publisher-uploaded
case and one generated-track case with the modern panel route. For each, confirm
the diagnostic's selected video/track IDs, the requested `vssId`, the staged
and indexed language/auto-generated values, route metadata, fingerprint equality,
and at least 95% timeline coverage. Do not begin bulk 30-slot intake until both
track types pass live probes and the route quota can be satisfied.



### r23 modern-panel selection fallback correction (2026-12-24; extension 1.5.15)

The first r22 live generated-Arabic panel probe reached YouTube's modern `get_panel` request on four candidates, but the returned continuation omitted selected-track field 6 (`selected_track_vss_id = null`) while the requested player track was `a.ar`. r22 treated a missing field as a confirmed mismatch and stopped before reaching the existing DOM fallback. U14-30 did not test the publisher-uploaded route because no candidate passed the earlier caption, domain and timeline filters. The report remained at 6/30 accepted; all languages still had zero transcript-panel cases. See the timestamped report `evaluation_reports/phase14_1_automated_intake_20261224-050256-445894-1007f948.json`.

r23 makes the decision evidence-sensitive without weakening admission:

- Require the continuation request type `CONTINUATION_REQUEST_TYPE_GET_PANEL`.
- Missing server video or track identity makes the modern API attempt unavailable and records a bounded diagnostic; it falls through to the existing strict DOM verifier. No modern API segments are accepted without both exact server echoes.
- An explicitly different server video or track remains a terminal rejection.
- The DOM fallback still requires panel-owned evidence for the exact requested language and generated/manual variant before reading rows. Player CC state alone cannot pass.

Extension version `1.5.15`; background build `phase14-1-modern-panel-selection-fallback-20261224-r23`; timed-text interceptor remains r8. Regression coverage distinguishes missing identity, explicit mismatch, continuation-route validation, and the strict DOM fallback path.

**Next live gate:** test one generated Arabic candidate and one publisher-uploaded Arabic candidate that actually pass the slot's player, domain and timeline filters. Each accepted capture must prove the exact requested track by modern server echoes or the independently checked DOM panel, then pass the unchanged >=95% timeline, route provenance, staged/index fingerprint, language/type and indexing checks. Do not count the earlier U14-30 attempt as evidence for publisher-uploaded panel capture. Keep PR #200 draft/open and do not resume bulk intake until both track types have live verification.



### r24 Arabic candidate discovery and modern-panel track evidence (2026-12-24)

The 09:41 UTC U14-30 attempt remained at 6/30 and never reached
`browser_stage`. The rejection log showed three separate discovery causes:
the generic Arabic culture/history/arts long query still favored lessons and
lectures, player duration rejected candidates under the existing 1,800-second
long-slot boundary, and the domain classifier reported only its first matched
domain without retaining the title/description evidence. These failures are
candidate discovery/classification findings, not transcript-panel capture
results.

The r24 intake changes:
- Adds an Arabic news medium query for 10–30 minute news analysis and reports,
  instead of appending the unrelated Arabic lesson hint used by U14-29.
- Adds an Arabic culture/history/arts long-form query centered on historical
  documentaries, civilizations, culture/arts and an explicit over-30-minute
  phrase. The existing YouTube over-20-minute discovery filter remains a
  ranking hint only; active player runtime and indexed caption timestamps
  remain authoritative.
- Classifies a unique title match before considering description-only evidence.
  Multiple title-domain matches remain ambiguous and fail closed; description
  evidence is used only if the title has no domain match and the description
  supports exactly one domain.
- Recognizes Arabic news-analysis wording such as `إخباري` and
  `إخبارية` in player metadata.
- Records candidate title, channel, expected/observed domain, classification
  reason and bounded matching clues for domain rejections.
- Tightens English culture/history/arts keyword boundaries to avoid substring
  matches such as `art` inside unrelated words.

The r24 modern-panel audit found that the previous implementation injected a
caption `vssId` into protobuf field 6 of the `get_panel` params and then
required that field to echo back as a selected-track ID. That field is not
part of the observed native UI request. The native request carries the video
and panel-mode parameters; selected language and generated/manual kind must
be established separately from selected-track metadata in the response.
See the current [YouTube.js ShowEngagementPanelEndpoint request builder](https://github.com/LuanRT/YouTube.js/blob/main/src/parser/classes/endpoints/ShowEngagementPanelEndpoint.ts)
and the independent [modern-panel response parser](https://lmstudio.ai/debjoy/browse/files/src/services/youtube/modernPanel.ts).

Extension 1.5.16 / background build
`phase14-1-modern-panel-response-track-evidence-20261224-r24` now:
- Uses the observed native `get_panel` video/panel-mode params rather than
  appending an unverified `vssId` field.
- Selects the requested player caption track before calling `get_panel` and
  polls the player state for up to three seconds. Player selection remains
  diagnostic only; it is not accepted as transcript-panel proof.
- Reads selected language and track-kind metadata from the modern panel
  response, including explicitly selected language chips/fields, and resolves
  that evidence against the complete player caption-track inventory.
- Requires exactly one resolved player track matching the requested language,
  generated/manual variant and `vssId`. Missing or ambiguous metadata falls
  through only to the existing strict DOM verifier; explicitly different
  selection remains a terminal rejection.
- Retains video identity checks, transcript row/timing validation, the 95%
  timeline gate, segment/character limits, route provenance, staged/index
  fingerprint equality and all corpus matrix requirements.

The r24 candidate-discovery and track-evidence code still requires focused
local tests, GitHub Actions, and live U14-29/U14-30 probes. A modern API
response or player selection alone is not sufficient acceptance. Do not
resume full intake until generated Arabic and publisher-uploaded Arabic panel
captures both pass all existing live gates.


### r25 Arabic discovery and modern-panel exact-track witness (2026-12-24)

The r24 U14-29 run remained at 6/30. Most discovered candidates were clips
below 600 seconds and were correctly rejected for the medium slot. The few
candidates reaching `browser_stage` exposed a modern transcript panel with
hundreds of rows, but the panel response did not echo selected-track identity;
the player track getter also omitted `vssId`. U14-30 did not reach
`browser_stage`, so it supplied no publisher-uploaded panel-capture evidence.

r25 makes three coordinated discovery/capture corrections while retaining
fail-closed admission:

**Timeline-aware candidate search**

- YouTube's current search duration buckets are used as discovery hints:
  3–20 minutes (`sp=EgIYAw%253D%253D`) and over 20 minutes
  (`sp=EgIYAg%253D%253D`). The search tokens are undocumented/unstable and are
  not acceptance criteria.
- A medium slot searches both buckets and merges/deduplicates candidates. This
  covers the required 10–30-minute window across the two native buckets. The
  player-duration prefilter still rejects durations at or below 600 seconds
  and durations at or above 1,800 seconds for a medium slot.
- A long slot searches the over-20-minute bucket, then the player-duration
  gate still requires at least 1,800 seconds. A short slot remains unfiltered
  and subject to the existing at-most-600-second gate.
- The indexed caption timestamps, not search-result duration metadata or the
  search filter, determine final timeline classification and coverage.

**Arabic domain classification**

- Arabic business clues now use lexical boundaries so `مال` (money) does not
  match inside `شمال` (north), which had incorrectly made a North Africa
  history title ambiguous between business and culture.
- Culture/history clues recognize Arabic definite-article forms and terms
  such as `وثائقي` (documentary); news clues recognize Hindi nukta variants
  `ख़बर`/`ख़बर` and the Arabic news-program phrase `الأسبوع وما بعد`.
- Unique title evidence remains preferred over incidental description terms;
  ambiguous evidence still fails closed. No candidate is accepted from search
  metadata alone.

**Modern transcript-panel track verification**

- The observed native `get_panel` request continues to use video/panel-mode
  parameters; r25 does not reintroduce the unverified protobuf `vssId` field.
- For a panel-route request, the extension first requires a unique exact
  requested player track and captures its timed-text content as a temporary
  witness. It then obtains the actual indexed transcript from the modern
  `get_panel` response or strict panel DOM path.
- The panel transcript must match the normalized text of the exact player
  track, with terminal timestamps within 15 seconds. A missing, ambiguous or
  conflicting witness fails closed. The witness is removed before
  staging/upload and never changes the acquisition method: accepted panel
  results remain `youtube_transcript_panel`.
- When modern response language/kind metadata is present, it must still resolve
  uniquely against the full player track inventory. A present conflicting
  video or track identity remains terminal. Player CC state alone is not
  proof; the r13 safeguard against stale English rows remains.
- The existing 95% timeline, exact language/variant, route provenance,
  transcript bounds, staged/index fingerprint, frozen embedding/chunking,
  idempotent reuse/hash, and corpus quota gates are unchanged.

Extension version `1.5.17`; background build
`phase14-1-panel-track-witness-and-duration-search-20261224-r25`; timed-text
interceptor remains r8. Focused/full local validation and both current-head
GitHub Actions runs are pending at the time of this note. No manifest case
was accepted or rewritten by the r25 code changes. The accepted corpus remains
6/30, with zero transcript-panel cases in each language.

**Next live gate:** after current-head CI and local tests pass, run separate
U14-29 (Arabic auto-generated, medium, news/explainers) and U14-30 (Arabic
publisher-uploaded, long, culture/history/arts) probes. U14-30's prior excluded
video IDs remain excluded. The probe must expose the r25 content-witness
validation diagnostic and still pass the original player, caption, timeline,
route, channel, staging/index and fingerprint checks. Do not resume bulk intake
or mark PR #200 ready until both Arabic route/variant probes and the complete
30/30 independent acceptance pass are verified.

### Verified repository state and remaining live gates (2026-12-24; head `23d1b4747bd8e10bb001f3b421608b3d863f1258`)

This section supersedes earlier statements in the r25 entry that described current-head GitHub Actions validation as pending. It does **not** supersede the requirement for live browser verification.

**What the latest commit changed**

- Commit `23d1b4747bd8e10bb001f3b421608b3d863f1258` (`test: cover Arabic morning news and newspaper headline titles`) changes only `tests/test_phase14_1_automated_intake.py`, adding two Arabic title fixtures: `صباح العربية | حلقة الاثنين كاملة` and `قراءة في أبرز عناوين الصحف الصادرة اليوم`.
- Its parent is `5c4263622559bfb2dc9ddc324e8cd258091dd8e0`, which contains the production-side Arabic news-title recognition change. The reported `23D1B47` commit is a regression-test addition, not the production fix itself.
- GitHub Actions push run [51602860768](https://github.com/MuavizKhan/Youtube-Chat_System-MZ/actions/runs/51602860768) and pull-request run [51602864423](https://github.com/MuavizKhan/Youtube-Chat_System-MZ/actions/runs/51602864423) both completed successfully on this exact SHA. Dependency consistency, Python compilation, extension JavaScript syntax validation, and automated tests all passed in both jobs.
- At the time of verification, the separate Render and Cursor check suites were still queued. The combined commit status therefore appeared as `pending`; it was not a failed Backend CI run. Re-check those external suites before treating every repository status as complete.

**The actual Phase 14.1 state**

- The checked-in manifest remains `automated_intake_in_progress` with **6 accepted of 30 target cases**. The accepted case IDs are U14-01, U14-02, U14-11, U14-13, U14-21 and U14-27. The other 24 slots remain unfinished.
- The current recorded live history still lacks verified Arabic transcript-panel captures for both generated and publisher-uploaded tracks.
- Green Backend CI validates deterministic code and regression tests. It does not run a real YouTube browser session, prove modern transcript-panel track identity, or establish 30/30 indexed videos.

**Root-cause history retained for r25**

1. **Medium/long candidate discovery:** YouTube's native duration buckets do not match the corpus boundaries. Medium means a caption timeline greater than 600 seconds and less than 1,800 seconds, so a single 3–20-minute search bucket cannot find all valid medium candidates. r25 merges deduplicated 3–20-minute and over-20-minute results for medium slots, uses the over-20-minute bucket for long slots, and keeps player runtime as a coarse prefilter only. Indexed caption timestamps remain the admission authority.
2. **Arabic domain inference:** substring matching could interpret `مال` (money) inside `شمال` (north) as a business clue, creating false ambiguity for North Africa/history titles. Arabic lexical boundaries and specific Arabic news/culture title patterns are now covered by source tests. Ambiguous title/description evidence still fails closed.
3. **Modern transcript-panel track identity:** modern panel responses and the player getter can omit selected-track identity even when transcript rows render. r25 uses a transient timed-text response from the uniquely identified requested player track as a content witness. The panel transcript must match its normalized token stream and terminal caption time; missing/ambiguous witnesses or conflicting video/track/content are rejected. The witness is removed before staging and does not change the persisted route: an accepted panel capture must still record `youtube_transcript_panel`.

No acceptance threshold, manifest case, frozen embedding model, chunking configuration, namespace, route quota, 95% timeline-coverage gate, staged/index fingerprint equality, repeat-index reuse/hash check, or retrieval/generation code is relaxed by r25.

**Required execution order**

1. Sync this branch and run the focused extension/intake tests plus the full local test suite. Confirm extension preflight reports version `1.5.17` and background build `phase14-1-panel-track-witness-and-duration-search-20261224-r25`. The timed-text interceptor remains the separately versioned r8 build.
2. Run a single-slot live probe for U14-29 (Arabic, auto-generated, medium, news/explainers). It must prove the exact requested `ar` generated track and the required transcript-panel route.
3. Run a separate single-slot live probe for U14-30 (Arabic, publisher-uploaded, long, culture/history/arts). It must reach browser capture and prove the exact requested `ar` manual track and transcript-panel route. A candidate rejected before browser capture does not count as a route/variant probe.
4. For each probe, inspect the complete attempt log and verify active player track, panel/content witness diagnostic, panel acquisition provenance, staged/index fingerprint equality, caption timeline, >=95% panel coverage, route balance, and channel constraints. Keep every report; do not overwrite or discard failures.
5. Only after both probes pass should the complete intake resume for all remaining slots. Then run the independent `scripts/phase14_1_unseen_video_corpus.py` acceptance runner on the same clean commit/configuration. Require all 30 cases and every matrix/route quota to pass, including staged/index provenance and repeat-index `ready/reuse` with byte-identical persisted files.

Keep PR #200 draft/open until the independent 30/30 acceptance report exists. Do not describe Phase 14.1 as complete before that report passes.

### r26 live-probe remediation: Arabic evidence ranking and panel diagnostics (2026-12-24; extension 1.5.18)

The first r25 U14-29 and U14-30 live probes both remained at 6/30. Their reports exposed two independent issues.

**U14-29 — Arabic news domain evidence**

The candidate descriptions contained generic channel/program vocabulary across multiple domains. Examples included الأخبار, Breaking, and news alongside generic وثائقي, مقابلة, or علوم terms. Treating every description match with equal weight caused ambiguous_description_matches even where the video title or a specific current-affairs clue was sufficient.

r26 updates the Arabic news vocabulary for general current-affairs titles, including coups, detention, executions, protests, conflict and political escape events. It also introduces a narrowly scoped set of high-specificity current-affairs description markers. A single strong news marker such as عاجل can resolve generic cross-domain boilerplate; generic news, breaking, documentary, interview, and science terms alone still cannot break a tie. Multiple strong-domain matches and ambiguous titles still fail closed. The expected slot is never passed into the classifier and cannot determine the classification.

Regression tests reproduce the reported candidate-title shapes and the mixed-description case. This is a general lexical/evidence-priority correction, not a video-ID exception.

**U14-30 — dropped modern-panel diagnostics**

The r25 panel collector built a bounded panelDiscoveryDiagnostic() object containing known-panel inventory, visible transcript controls, description expanders and the modern get_panel result. The captureTranscriptFromPanel() wrapper then returned only its error code and message, dropping browser_diagnostic. The outer fetchBrowserTranscriptFromTab() error and exact-track response path therefore had no structured panel evidence to persist. This is why the supplied U14-30 report showed preparation.browser_diagnostic = null; it did not prove that the lower-level inventory was empty.

r26 preserves the diagnostic through the panel-result wrapper, the capture Error, the background failure envelope and the exact-track prepare_index response. The existing content script and intake report reader can now persist it. Diagnostics contain bounded UI/control and protocol metadata only; transcript bodies, full timed-text URLs and PO-token values are not added.

This is an observability correction, not yet a transcript-panel activation fix. No unsupported selector or guessed YouTube control has been introduced. The next U14-30 run must inspect modern_panel_api, panel_inventory, transcript_controls, transcript_sections, description expander evidence and the known target IDs before another capture implementation is chosen.

**Frozen rules**

No language/track, timeline (including the >=95% panel coverage), route, domain-count, channel, transcript-size, staged/index fingerprint, namespace, embedding/chunking, FAISS reuse/hash or independent acceptance requirement is relaxed. The six previously accepted cases remain unchanged. The failed r25 reports should be retained; the changed extension build identity means those old-build non-retryable exclusions will not suppress r26 probes.

**r26 identity:** extension 1.5.18; background build phase14-1-panel-failure-diagnostics-20261224-r26. The MAIN-world timed-text interceptor remains its independent r8 build.

**Next live order:** after focused/full local tests and both current-head CI runs pass, rerun U14-29 and U14-30 individually. For U14-30, inspect the newly restored diagnostic before changing panel activation. Only after both Arabic panel route/variant probes pass may bulk intake resume.


### r27 exact-track modern-panel correction (2026-12-24)

The r26 live probes exposed that the modern `get_panel` request omitted the
optional exact caption `vssId` (protobuf field 6), even though the response
continuation parser already decoded that field. This let YouTube return its
default transcript: U14-29 requested generated Arabic `a.ar`, while one
continuation identified manual Arabic `.ar`. The mismatch was valid evidence
that the request was not selecting the requested variant.

r27 now sends the exact player-provided `vssId` and requires the continuation
to echo the same ID. An absent echo still requires the previous independent
player timed-text content witness; a conflicting ID still fails closed.
When the modern response uniquely proves the exact requested track, the
redundant full-text comparison against the separate timed-text witness is
skipped. This addresses the U14-30 post-capture mismatch path without changing
the persisted acquisition route or acceptance requirements.

The witness fallback now reports bounded validation flags and counts when it
fails, rather than returning `browser_diagnostic = null`. No caption text is
logged. Extension version is 1.5.19 and background build is
`phase14-1-exact-vssid-panel-request-20261224-r27`.

This is a code-level correction, not a live acceptance claim. The manifest is
still 6/30 until the targeted U14-29 and U14-30 probes produce exact panel
route/track evidence and pass the existing 95% coverage, duration, staged/index
fingerprint and indexing checks. Keep bulk intake paused until then.


### r28 panel/witness alignment and Arabic medium-search refinement (2026-12-25)

The r27 live probes remained at 6/30. Both failures passed the reported video,
language, generated/manual variant and witness-track checks, with terminal
timestamp differences below 15 seconds. Their panel and timed-text sources
had different cue counts (369/434 and 933/943), while exact flattened-text
equality failed. r28 now measures ordered five-token-shingle LCS coverage
instead of requiring identical strings. It requires >=99.5% coverage from
both sources, preserves word order and repeated phrases, imposes a bounded
2,000,000 candidate-match-pair budget, and retains first/last timestamp
tolerances. It does not convert a failed comparison into a pass by segment
count or timeline alone.

The strict DOM fallback also now persists the modern API attempt and the
panel's own language/track evidence in the diagnostic, so future failures
distinguish API selection evidence, DOM label evidence and player-witness-only
selection. No transcript body is written to reports.

For U14-29, prior candidates reached 596 seconds (short) and 2,992/4,990
seconds (long), confirming candidate discovery has not yet populated a valid
medium slot. The Arabic medium query hint now targets 15–25 minutes to favor
candidates inside the fixed 10–30 minute band. Caption timestamps remain the
admission authority.

Extension 1.5.20 / background build
`phase14-1-ordered-panel-witness-alignment-20261225-r28`. Keep the bulk
intake paused until the two targeted Arabic panel probes pass and the
independent corpus runner confirms all requirements.

### r31 modern-panel text extraction and redacted parser diagnostics (2026-12-25; extension 1.5.23)

The r30 live intake captured modern `get_panel` responses and passed them to the
worker parser, but repeated panel attempts ended with
`TRANSCRIPT_PANEL_INCOMPLETE` and no usable timestamped text. The earlier
empty-transcript branch emitted no parser diagnostics, and the worker replaced
the parser's message with a generic error, so the intake report could not
distinguish an empty transcript section from an unrecognized text container.

r31 makes the parser try `simpleText`, `content`, and `text` independently,
including nested rendered-text and `runs` containers. A blank `simpleText`
no longer masks a populated sibling representation. Extraction remains limited
to the transcript-segment model; the parser does not scrape arbitrary response
text. If no timestamped text is found, the diagnostic now records only section,
row, timeline-item and fragment counts plus bounded object-key/value-shape
samples. Caption values are never copied into diagnostics. The service worker
also preserves the parser error code and static message with that diagnostic.

No video/track identity, panel provenance, exact player-witness match,
99.5% ordered five-gram witness, 95% timeline coverage, transcript-size,
language/track, route, domain, channel, style, namespace, model, chunking,
index fingerprint, reuse/hash or 30-case corpus rule is changed. The existing
panel response still must independently prove its exact track or pass the
transient player-witness comparison before any transcript is staged.

Extension version: `1.5.23`; background build:
`phase14-1-modern-panel-text-extraction-and-diagnostics-20261225-r31`.
The timed-text interceptor remains its separately versioned r8 build.

**Live verification is still required.** Reload the extension and rerun the
single-slot panel probes before resuming bulk intake. A code/test pass is not
evidence of a successful live YouTube capture or a completed 30/30 corpus.


### r32 modern-panel timestamp-marker discrimination (2026-12-25; extension 1.5.24)

The r31 full intake report exposed a deterministic parser defect: actual
`transcriptSegmentViewModel` objects had non-empty `simpleText` fields, but
also carried `style = TIMELINE_VIEW_STYLE_MODERN_INLINE_TIMESTAMPS` and a
`timestamp` equal to the enclosing item's timestamp. r31 treated that metadata
combination alone as proof that the complete fragment was timestamp-only and
discarded the transcript. The report showed 147 such `TRANSCRIPT_PANEL_INCOMPLETE`
failures in the full intake; each example had non-empty `simpleText`, zero
recognized fragments and a timestamp-only counter exactly twice the row count
(the second increment came from counting the empty row as another timestamp).

r32 skips a timestamp-only fragment only when transcript text is absent, the
timestamp/style pair matches, an accessibility hint is present, and every
object key belongs to the timestamp-marker metadata allowlist. A populated
`simpleText` is always retained as transcript content. Empty transcript rows
are counted separately from skipped timestamp fragments. Tests now use the
same style/timestamp/accessibility/text field combination observed in the live
reports, plus a separate timestamp-marker fixture.

The exact video/track identity checks, exact player-witness comparison,
99.5% ordered five-gram coverage, first/last timestamp tolerances, 95%
panel-timeline coverage, transcript limits, route provenance, corpus matrix,
namespace, embedding model, chunking, index fingerprints, idempotent reuse,
and retrieval/generation freeze remain unchanged.

Extension version: `1.5.24`; background build:
`phase14-1-modern-panel-timestamp-marker-guard-20261225-r32`.
The timed-text interceptor remains independently versioned at r8.

**Live verification is required before bulk intake resumes.** The targeted
Arabic generated/manual panel probes must now show non-zero recognized
transcript fragments, valid timeline coverage and successful witness or
independent track proof. Keep PR #200 draft until 30/30 acceptance passes.


### r33 Arabic domain-evidence precision for the generic word "لقاء" (2026-12-25)

The r31 live U14-29 intake showed a false title-domain classification:
the title "أميركا وإسرائيل بعد لقاء مارالاغو..." was classified as
`interviews_podcasts` solely because the word `لقاء` occurred in the phrase
"after the Mar-a-Lago meeting". Its player description had strong
current-affairs/news markers, but a generic title match took precedence.

r33 removes bare `لقاء` as sufficient interview/podcast evidence. It still
recognizes more explicit constructions such as `لقاء حصري مع` and
`لقاء خاص مع`, while the existing `مقابلة`, `حوار`, and `بودكاست` clues
remain. Regression tests cover both the reported political-meeting title and
a specific exclusive interview title. Ambiguous or unsupported classifications
still fail closed; the requested slot does not affect the classifier.

This is a metadata-classification precision fix only. It does not relax the
domain matrix, candidate/video validation, language/track requirements,
timeline bands, channel limits, route quotas, transcript proof, indexing,
embedding/chunking, or final acceptance gates.

### Arabic long-video discovery and exact track selection (2026-12-26; extension 1.5.25 / r33)

The 2026-12-25 U14-30 intake report exposed three separate issues: Arabic
long-history search returned many 20–30 minute candidates, two historical
Arabic titles did not receive a culture/history title match, and caption-track
rejections did not distinguish absent language, wrong variant, ambiguous
tracks, or missing exact track identity.

The r33 intake follow-up adds Arabic full-length documentary phrases covering
the Hijaz, historic kingdoms, al-Andalus, complete documentary episodes, and
45-minute/hour-long formats. Search filters and phrases remain discovery
hints only. The player-duration prefilter remains an impossibility bound,
and actual timeline classification still uses caption timestamps.

The Arabic culture title lexicon now includes narrow terms found in U14-30
false negatives: al-Andalus, kingdoms, Sheba, Kinda, al-Hira, the Hijaz, and
selected possessive forms of civilization. Unique title evidence continues
to outrank incidental channel-description text; ambiguous matches still fail closed.

Exact track selection now distinguishes generated `kind: asr` from manual
tracks whose kind is absent/empty. Unknown non-empty kinds are not treated
as manual. It prefers an exact language-code match, requires a non-empty VSS
ID, and rejects multiple remaining candidates rather than taking the first.
The timed-text URL is required when the player timed-text route is explicitly
requested; a modern panel route can still prove the exact VSS ID from its own
response without a timed-text URL.

Caption-filter diagnostics now include bounded track inventory facts
(language, kind, VSS ID, label, and URL presence only). They never include
baseUrl values, proof-of-origin tokens, or transcript text.

Finally, the iOS client version is now resolved for every exact-language
capture, even when the acquisition route is unpinned after its language has
met both route quotas. This removes a route-state dependency from the
existing exact-track IOS fallback.

For the Arabic culture/history long slot specifically, the expanded query plan
uses round-robin candidate collection: every phrase is tried before the
candidate pool is capped, and results are interleaved across phrases. This
prevents a generic first query from filling the limit before the more specific
30-minute/45-minute/hour-long history phrases are searched. Other slot query
ordering retains the prior discovery behaviour.

The 99.5% ordered five-gram witness, timestamp tolerances, 95% panel
timeline coverage, exact identity checks, route quotas, corpus matrix,
channel/style/domain limits, namespace, embedding model, chunking and
index reuse/hash gates are unchanged. U14-29's approximately 12% witness
alignment failure remains a hard rejection.

Live verification is required on extension 1.5.25. The code/test changes
do not themselves prove Arabic manual captions are available or complete
the corpus. Keep PR #200 draft until 30/30 intake and independent acceptance pass.



### Intake discovery and inspection efficiency update (2026-12-26)

The latest 24/30 intake reports showed that non-education searches inherited
lesson/tutorial wording from the shared timeline hints. This biased business,
interview, and other non-education discovery toward educational results.

The intake query builder now keeps the existing education-specific hints for
education/tutorial slots, while using neutral duration wording for all other
domains. It adds focused query variants for the six remaining slot profiles:
English short/long workplace-business, Hindi short/long interview, Hindi
medium culture/history, and Arabic medium business/workplace. The Arabic base
business query now emphasizes employment and workplace topics rather than
generic interview/discussion wording. Search wording remains a discovery aid
only; player metadata, exact caption-track checks, and observed caption
timestamps remain authoritative.

The reports also showed the same Arabic player-inspection timeouts repeated
when two business/workplace medium slots reused the same candidate pool.
Successful player metadata was already cached, but failed inspections were not.
The runner now keeps a run-scoped in-memory negative cache for failed player
inspections. A repeated candidate in another slot is skipped and the skip is
recorded in the report. The cache is not persisted or reused by another
process, so transient failures remain eligible on the next intake run. This
avoids repeating the same long Playwright timeout without creating permanent
candidate exclusions.

The domain classifier now distinguishes business/workplace subject evidence
from generic delivery-format wording. A narrowly scoped set of workplace,
employment, management, and Arabic business-topic phrases can resolve a
business subject title that also contains generic podcast/conversation terms.
It cannot override competing explicit news, science/technology, or
culture/history title evidence. Ambiguous cases without specific supporting
title evidence continue to fail closed.

These changes affect candidate discovery, same-run inspection efficiency,
and metadata classification only. The 30-slot language/domain/track/timeline
matrix, acquisition route quotas, exact manual/generated distinction, 95%
timeline-coverage gate, 99.5% ordered five-gram witness threshold, namespace,
embedding model, chunking, fingerprint and index-reuse checks, and frozen
retrieval/generation behavior are unchanged. Live intake and independent
30/30 acceptance are still required to complete Phase 14.1.



### Business-title classifier false-positive correction (2026-12-26)

The first CI run for the discovery/inspection improvement caught one regression:
"Podcast interview with founder" was classified as business/workplace solely
because the title mentioned a founder. A guest's occupation or role alone is
not evidence of the video's subject domain.

The specific business-title override is now limited to explicit workplace,
employment, management-topic, business-communication, and business-strategy
phrases. Standalone founder, CEO, and manager role labels no longer trigger it.
Arabic role evidence is similarly narrowed to explicit financial-manager
phrases rather than generic manager nouns.

Regression tests cover podcast interviews with a founder, CEO, or manager
remaining in the interview domain, alongside a founder discussing explicit
business leadership/sales topics remaining in the business domain. The
ordinary domain classifier continues to fail closed on unresolved competing
evidence.

This correction changes only metadata-domain evidence ranking. It does not
change query construction, caption verification, track variant, timeline,
route, channel, style, index, or corpus acceptance requirements.


### Manual-track recovery and Arabic business-title correction (2026-12-26)

The 27/30 intake run left three manual-caption slots: Hindi short interview
(U14-14) and Arabic medium business/workplace (U14-22 and U14-28). The report
showed that many candidates exposed only generated `asr` tracks, while the
manual-track requirement remained exact. Candidate search now adds a small,
language/domain/timeline-specific set of caption/subtitle discovery phrases
only for manual-track slots. These terms are ranking hints; the runner still
requires the exact requested-language track with `kind` absent or empty.
Generated tracks are never accepted as manual.

Manual-slot search uses round-robin collection across the query variants, so
one broad query cannot consume the candidate limit before targeted phrases
are tried. Candidate-pool cache identity includes the expected track variant,
preventing generated-track searches from reusing a manual-track candidate pool
or vice versa. The report records the variant used for each discovery pool.
Failed player inspections remain run-scoped and retryable in a later process.

Arabic title evidence is more phrase-aware for sales and administrative
business content. It recognizes `فن البيع`, `المبيعات`, sales roles and
management, and `العلوم الإدارية` as specific business-topic evidence.
The culture lexicon no longer reads `فن البيع` or English `Art of Selling`
as an arts topic; the science lexicon excludes administrative-science phrases
while preserving ordinary science titles. Arabic education clues require
whole lexical tokens, preventing the verb `تدرس` inside a business title
from matching the standalone lesson clue `درس`.

The Hindi short-interview query plan now includes more focused Hindi
short-interview and guest-conversation phrases, alongside manual-caption
discovery terms. Genuine competing title evidence continues to fail closed.
Role labels and generic channel-description boilerplate are not promoted to
domain evidence.

These changes affect only candidate discovery and metadata-domain
classification. The 30-case language/domain/track/timeline matrix, manual vs
generated track checks, route quotas, transcript-panel coverage, ordered
five-token witness threshold, channel and style requirements, embedding
configuration, namespace, chunking, indexing safeguards, and frozen
retrieval/generation behavior remain unchanged. Live intake and independent
30/30 acceptance are still required; PR #200 must remain draft until both
pass.


### Arabic token punctuation and AI evidence follow-up (2026-12-26)

The first full CI run surfaced three narrowly scoped issues in the new Arabic
classifier tests. Arabic token boundaries now distinguish Arabic letters from
Arabic-block punctuation, so an Arabic question mark after a sales phrase
does not invalidate the phrase boundary. The science lexicon also recognizes
the definite-article form `الذكاء الاصطناعي` in addition to `ذكاء اصطناعي`.
Tests now correctly treat an absent education clue as absent evidence rather
than expecting a synthetic matched-clue record.

These changes preserve fail-closed behavior when a title contains both a
specific sales subject and an explicit science/technology subject. They do not
change caption, route, duration, timeline, channel, track, indexing, or
acceptance requirements.


### Subtitles/CC-prefiltered manual-track discovery (2026-12-26)

The subsequent 27/30 intake report produced 108 Hindi and 150 Arabic unique
candidates, but all 71 inspected language-present caption inventories exposed
only generated `asr` tracks; the other four inspected candidates exposed no
requested-language track. Textual query variants alone were therefore not
filtering the candidate pool toward manually captioned videos.

Manual-track searches now apply YouTube's native Subtitles/CC feature filter.
For medium slots, the search combines that feature filter with each native
duration bucket; short slots use Subtitles/CC alone. This is strictly a
discovery prefilter: the player must still expose the requested language with
`kind` absent/empty, and the caption timestamps must still satisfy the exact
slot timeline. A CC search result is never accepted without player-side proof.

Generated-track searches do not use the Subtitles/CC filter and retain their
existing duration discovery behavior. Each candidate-discovery report entry
and each query attempt now records whether the CC filter was applied. No corpus
quotas, track identity checks, route coverage, timeline thresholds, transcript
witness thresholds, or indexing/retrieval/generation safeguards have changed.
