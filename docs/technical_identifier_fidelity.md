# Technical identifier spelling fidelity

## Problem observed

On video \`YcAYmIFtA0o\`, the active browser transcript was Hindi auto-generated captions. The speaker repeatedly said the product name "Ollama" in English, but the caption track represented it phonetically in Devanagari (for example, \`ओलामा\`). The indexed transcript did not contain the YouTube chapter heading \`Exploring the Ollama Model Library\` or another dependable Latin-script spelling.

The overview generator produced \`olama pull\` and \`olama rm\`. The semantic evidence assessment could accept the meaning while overlooking the one-letter spelling defect.

This is a general multilingual technical-identifier fidelity issue. It must not be fixed with a video-specific or ungrounded replacement dictionary.

## Root cause

The browser caption ingestion contract originally carried only the video ID, caption language, generated-caption flag, and timestamped snippets. It did not carry the video title, description, or chapter names. The FAISS index therefore persisted transcript content without the canonical metadata that can disambiguate phonetic names.

Semantic claim verification checks whether the meaning of an answer is supported by transcript passages. It does not independently establish the exact orthography of product names, CLI commands, model identifiers, package names, or APIs.

## Design

### A. Capture canonical metadata

The extension captures the YouTube player title and description and extracts chapter markers from the player response. Timestamped chapter entries in the description provide a fallback when structured chapter markers are unavailable.

### B. Keep metadata separate from transcript evidence

The browser payload validates metadata independently from caption snippets. Metadata is persisted in the index's \`metadata.json\` file and included in the browser-acquisition fingerprint. It is not appended to transcript \`page_content\`, inserted as a caption segment, or cited as transcript evidence.

Older extension clients, server-side transcript API fallback, and existing indexes remain valid when metadata is absent.

### C. Provide spelling-only context

The ordinary chat prompt and each video-overview generation stage receive a compact, clearly labelled metadata block. The prompt explicitly treats it as untrusted metadata and permits it only to preserve the canonical spelling of an entity that the transcript refers to phonetically or in another script.

Metadata cannot prove that a demonstration, event, operation, or factual claim occurred. Transcript passages remain the sole evidence source for those claims.

### D. Verify technical identifier spelling conservatively

The final answer receives a deterministic metadata-backed spelling check. The checker:
- considers candidates from the video title and distinctive technical forms in chapter/description metadata;
- accepts ordinary title-case chapter terms only when corroborated by the title or repeated chapter metadata;
- preserves unique one-edit identifier corrections but rejects simple singular/plural pairs so ordinary grammatical forms are not rewritten (for example, `actors` must not become `actor`); permits a two-edit correction only with strong title/chapter corroboration, a unique candidate, and technical context in the same sentence or clause;
- preserves the generated token's case style, so a lowercase CLI command remains lowercase;
- makes no correction without canonical metadata, for short tokens, for exact candidate spellings, or when multiple canonical candidates are plausible.

The spelling check runs after transcript claim verification. The original one-edit rule remains unchanged. A two-edit match is allowed only when the canonical spelling is corroborated by title/chapter metadata, appears as a unique candidate, and the misspelled token occurs in a technical context (for example, CLI, library, package, API, model, or command) in the same sentence or clause. This covers compressed speech-to-text variants and common character transpositions without applying unrestricted fuzzy matching to ordinary prose. The check does not change the underlying evidence, timestamps, or whether a claim was supported. Ambiguous or weakly corroborated spellings are not guessed.

### E. Separate spoken-command normalization from transcript spelling

A speaker can state an operation correctly while stumbling over, abbreviating, or incompletely pronouncing a CLI subcommand. That is not the same problem as an ASR spelling error. The transcript must remain a faithful record of what was spoken; the product may additionally show a documented canonical command only when the operation is independently clear.

The initial verified case is the Hindi auto-caption passage in which the speaker refers to the command as “Ollama R” while explicitly describing removing a model. The official [Ollama CLI reference](https://github.com/ollama/ollama/blob/main/docs/cli.mdx) documents `ollama rm` for removing a model and `ollama pull` for downloading one.

The normalization layer therefore requires all of the following:
- the video title/chapter metadata identifies the canonical tool name;
- one retrieved transcript passage contains the spoken tool/subcommand form and the corresponding operation (for this removal case, the transcript must contain both the Ollama phonetic form and the model-removal meaning);
- the generated answer independently describes the same operation; and
- a vendor-maintained CLI reference supplies the canonical command.

When all gates pass, the answer replaces the ambiguous spoken-form line with the documented command and explicitly says that the speaker said “R” and that the canonical spelling is a normalization, not a verbatim quote. The transcript text, transcript fingerprint, source chunk IDs, and timestamps are not modified. The normalization is recorded separately in generation diagnostics with its operation and reference URL.

This must never become a global `R -> rm` substitution. An isolated “R”, a missing/ambiguous action, an unrelated tool, absent metadata, or missing retrieved transcript evidence must leave the answer unchanged. Additional tools and languages require their own authoritative command references, spoken-form patterns, and positive/negative tests before being added to the catalogue.

## Compatibility and constraints

- The browser metadata object is optional and size-bounded.
- Browser transcript fingerprints include metadata when present and retain the prior fingerprint representation when metadata is absent.
- The index metadata field is additive; legacy vector stores without it remain valid.
- The index-status API reports whether canonical metadata is present. The extension re-captures browser context for a ready legacy index that lacks metadata, uploads the metadata-bearing transcript revision, and rebuilds that index once. Once metadata is persisted, subsequent visits reuse the ready index without repeating caption acquisition.
- Metadata is public page context, but remains untrusted input. Its content is not treated as instructions.
- No provider request is added for the spelling check.

## Regression and acceptance

The automated tests cover schema validation, chronological chapters, browser staging and fingerprinting, index-metadata persistence, separation from transcript text, canonical candidate extraction, one-edit correction, plural-form preservation, context-gated two-edit correction, transposition correction, case preservation, metadata-strength requirements, technical-context requirements, false-positive avoidance, ambiguity handling, absence-of-metadata behavior, and final-answer integration.

Live acceptance should first rebuild \`YcAYmIFtA0o\` using the updated Chrome extension, then confirm that the generated answer uses \`ollama pull\` and \`ollama rm\` while evidence timestamps continue to come exclusively from the caption transcript. A second independent video with a different language and technical vocabulary is required before merge.

## Pull request relationship

This change is tracked separately from Phase 13 whole-video answer quality in PR #184. PR #184 is stacked on PR #183 because it builds on the current Phase 13 answer-generation and evidence-verification branch. After PR #183 is merged, PR #184 can be retargeted to \`main\`.
