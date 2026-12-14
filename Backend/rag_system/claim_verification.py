"""Generic, fail-closed assessment of generated claims against transcript passages."""
from __future__ import annotations

import logging
import math
import re
import unicodedata
from typing import Any, Sequence

from .evidence_assessment import AssessmentRunStatus, EvidencePassage, assess_evidence_support
from .evidence_contracts import (
    EvidenceAspect,
    EvidenceAssessment,
    EvidenceReference,
    EvidenceSupportStatus,
    QuestionAnalysis,
    QuestionIntent,
)
from .overview_summarization import (
    MAX_OVERVIEW_VERIFICATION_CLAIMS,
    OVERVIEW_SAMPLING_DISCLOSURE,
)

MAX_CLAIMS = 8
MAX_TOTAL_CLAIMS = 14
MAX_STRUCTURED_OVERVIEW_CLAIMS = MAX_OVERVIEW_VERIFICATION_CLAIMS
MAX_PASSAGES = 12
MAX_PASSAGE_CHARS = 640
MAX_INPUT_CHARS = 12_000
logger = logging.getLogger(__name__)


class MultilingualEvidenceSelectionError(RuntimeError):
    """Raised when a cross-language claim cannot be mapped to visible source text."""


_STOP = set(
    "a an and are as at be been but by can did do does for from had has have "
    "he her his how i if in into is it its may might not of on or our she so "
    "than that the their them then there these they this those to was we were "
    "what when where which while who why will with would you your".split()
)


def _meta(document: Any) -> dict:
    value = getattr(document, "metadata", {})
    return value if isinstance(value, dict) else {}


def _terms(text: str) -> set[str]:
    return {
        item.casefold()
        for item in re.findall(r"[^\W_]+", text, flags=re.UNICODE)
        if len(item) > 1 and item.casefold() not in _STOP
    }


def _answer_disclosures(answer: str) -> list[str]:
    """Return system-generated notices that must not be judged as transcript claims."""
    if not isinstance(answer, str):
        return []
    expected = OVERVIEW_SAMPLING_DISCLOSURE.casefold()
    return list(dict.fromkeys(
        " ".join(line.split())
        for line in answer.splitlines()
        if " ".join(line.split()).casefold() == expected
    ))


def _without_answer_disclosures(answer: str) -> str:
    expected = OVERVIEW_SAMPLING_DISCLOSURE.casefold()
    return "\n".join(
        line for line in answer.splitlines()
        if " ".join(line.split()).casefold() != expected
    ).strip()


def _append_answer_disclosures(answer: str, disclosures: Sequence[str]) -> str:
    if not disclosures:
        return answer
    return answer.rstrip() + "\n\n" + "\n".join(disclosures)


def split_answer_claims(
    answer: str,
    *,
    max_claims: int | None = MAX_CLAIMS,
) -> list[str]:
    """Split paragraph and bullet answers into a bounded sequence of claims."""
    if not isinstance(answer, str) or not answer.strip():
        return []
    text = _without_answer_disclosures(answer)
    text = re.sub(r"(?im)^\s*Relevant timestamps?\s*:.*$", "", text).strip()
    claims = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        line = re.sub(r"^(?:[-*•]\s+|\d{1,2}[.)]\s+)", "", line).strip()
        if not line or (line.endswith(":") and len(line) < 120):
            continue
        claims.extend(
            part.strip()
            for part in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\"'])", line)
            if len(part.strip()) >= 8
        )
    unique = list(dict.fromkeys(claims))
    if max_claims is None:
        return unique
    if isinstance(max_claims, bool) or not isinstance(max_claims, int) or max_claims < 0:
        raise ValueError("max_claims must be a non-negative integer or None.")
    return unique[:max_claims]


def should_verify_answer(answer: str, question: str) -> bool:
    """Audit compound or fact-sensitive output without adding calls to trivial replies."""
    if not isinstance(answer, str) or not answer.strip():
        return False
    if len(split_answer_claims(answer)) >= 2 or len(answer) >= 240:
        return True
    if re.search(
        r"(?:₹|\$|€|£|\b(?:INR|USD|EUR|GBP)\b|\b\d[\d,.]*\s*(?:%|percent|million|billion|"
        r"thousand|crore|lakh|years?|months?|weeks?|days?|hours?|minutes?)\b|\b(?:19|20)\d{2}\b)",
        answer,
        re.IGNORECASE,
    ):
        return True
    if re.search(r"\b[A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,}){1,3}\b", answer):
        return True
    return bool(re.search(
        r"\b(?:study|studies|source|sources|research|authentic|genuine|statistics?|"
        r"evidence|released|release date|who is|which person|which company)\b",
        question,
        re.IGNORECASE,
    ))


def _excerpt(
    text: str,
    terms: set[str],
    *,
    max_chars: int = MAX_PASSAGE_CHARS,
) -> str:
    """Choose a bounded, claim-relevant excerpt from text already shown to generation."""
    content = " ".join(text.split())
    if len(content) <= max_chars:
        return content
    step = max(40, max_chars // 3)
    windows = [
        content[start : start + max_chars]
        for start in range(0, max(1, len(content) - max_chars + 1), step)
    ]
    if not windows:
        return content[:max_chars]
    return max(windows, key=lambda value: len(terms & _terms(value)))


def _candidate_text_windows(text: str, max_chars: int) -> list[str]:
    """Split visible transcript text into bounded, sentence-aware source windows."""
    content = " ".join(text.split())
    if not content:
        return []
    if len(content) <= max_chars:
        return [content]
    sentences = re.split(r"(?<=[.!?؟।؛])\s+", content)
    windows = []
    current = ""

    def flush() -> None:
        nonlocal current
        if current:
            windows.append(current)
            current = ""

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        if len(sentence) > max_chars:
            flush()
            overlap = min(max_chars // 4, 96)
            step = max(1, max_chars - overlap)
            for start in range(0, len(sentence), step):
                window = sentence[start:start + max_chars]
                if window:
                    windows.append(window)
                if start + max_chars >= len(sentence):
                    break
            continue
        candidate = f"{current} {sentence}".strip() if current else sentence
        if current and len(candidate) > max_chars:
            flush()
            current = sentence
        else:
            current = candidate
    flush()
    return list(dict.fromkeys(windows))


def _claim_query_units(claims: Sequence[str]) -> list[str]:
    """Split long compound claims into bounded semantic retrieval queries.

    This changes only which prompt-visible transcript excerpts are selected;
    the evidence assessor still judges the original, complete claim and keeps
    the existing strict support threshold.
    """
    query_units = []
    for claim in claims:
        normalized = " ".join(str(claim).split())
        if not normalized:
            continue
        if len(normalized) <= 180:
            query_units.append(normalized)
            continue

        clauses = []
        start = 0
        parenthesis_depth = 0
        for index, character in enumerate(normalized):
            if character == "(":
                parenthesis_depth += 1
            elif character == ")":
                parenthesis_depth = max(0, parenthesis_depth - 1)
            elif character in ",;" and parenthesis_depth == 0:
                clause = normalized[start:index].strip(" ,;")
                if len(clause) >= 24 and len(_terms(clause)) >= 3:
                    clauses.append(clause)
                start = index + 1

        final_clause = normalized[start:].strip(" ,;")
        if len(final_clause) >= 24 and len(_terms(final_clause)) >= 3:
            clauses.append(final_clause)

        if len(clauses) >= 2:
            query_units.extend(clauses[:4])
        else:
            query_units.append(normalized)

    return list(dict.fromkeys(query_units))


def _semantic_similarity_matrix(
    claims: Sequence[str],
    windows: Sequence[str],
) -> list[list[float]] | None:
    """Score claim/window pairs with the same multilingual embedder used by FAISS."""
    if not claims or not windows:
        return None
    try:
        from .retrieval import create_embedding_model

        vectors = create_embedding_model().embed_documents([
            *[str(claim) for claim in claims],
            *[str(window) for window in windows],
        ])
        if len(vectors) != len(claims) + len(windows):
            return None
        normalized = []
        for vector in vectors:
            values = [float(value) for value in vector]
            norm = math.sqrt(sum(value * value for value in values))
            if not values or not math.isfinite(norm) or norm <= 0:
                return None
            normalized.append([value / norm for value in values])
        dimensions = len(normalized[0])
        if any(len(vector) != dimensions for vector in normalized):
            return None
        claim_vectors = normalized[:len(claims)]
        window_vectors = normalized[len(claims):]
        return [
            [
                sum(left * right for left, right in zip(query, window))
                for window in window_vectors
            ]
            for query in claim_vectors
        ]
    except Exception as error:
        logger.warning(
            "Multilingual evidence-window ranking unavailable; using lexical fallback (%s).",
            type(error).__name__,
        )
        return None


def _expand_window_with_context(
    source: str,
    window: str,
    max_chars: int,
) -> str:
    """Expand a relevant exact source window without exceeding its passage budget."""
    position = source.find(window)
    if position < 0 or len(window) >= max_chars:
        return window[:max_chars]

    desired_start = max(
        0,
        position - (max_chars - len(window)) // 2,
    )
    start = source.rfind(" ", 0, desired_start + 1)
    start = 0 if start < 0 else start + 1
    end = min(len(source), start + max_chars)
    if end < len(source):
        boundary = source.rfind(" ", start, end)
        if boundary > start:
            end = boundary
    return source[start:end]


def _select_relevant_excerpt(
    text: str,
    claims: Sequence[str],
    terms: set[str],
    *,
    max_chars: int = MAX_PASSAGE_CHARS,
    prefer_semantic: bool = False,
    required_phrase_groups: Sequence[Sequence[str]] = (),
) -> str:
    """Select relevant excerpts while preserving exact registered source phrases."""
    content = " ".join(text.split())
    if len(content) <= max_chars:
        return content
    registered_excerpt = _select_registered_phrase_excerpt(
        (content,),
        required_phrase_groups,
        max_chars=max_chars,
    )
    if registered_excerpt is not None:
        return registered_excerpt
    query_values = _claim_query_units(claims)
    per_claim_budget = max(1, max_chars // max(1, len(query_values)))
    windows = _candidate_text_windows(content, per_claim_budget)
    if not prefer_semantic:
        lexical_windows = _candidate_text_windows(content, max_chars)
        return max(
            lexical_windows,
            key=lambda value: (
                len(terms & _terms(value)),
                -lexical_windows.index(value),
            ),
        )[:max_chars]

    # If claim and caption scripts already share enough informative terms,
    # retain the deterministic lexical path and avoid unnecessary embedding work.
    lexical_selected = []
    lexical_complete = bool(query_values)
    for claim in query_values:
        claim_terms = _terms(claim)
        if not claim_terms:
            lexical_complete = False
            break
        scores = [len(claim_terms & _terms(window)) for window in windows]
        best_index = max(
            range(len(scores)),
            key=lambda index: (scores[index], -index),
        )
        required_overlap = (
            1 if len(claim_terms) <= 2
            else max(2, math.ceil(len(claim_terms) * 0.25))
        )
        if scores[best_index] < required_overlap:
            lexical_complete = False
            break
        if best_index not in lexical_selected:
            lexical_selected.append(best_index)
    if lexical_complete:
        lexical_excerpt = " … ".join(
            windows[index] for index in sorted(lexical_selected)
        )
        if len(lexical_excerpt) <= max_chars:
            return lexical_excerpt

    similarities = _semantic_similarity_matrix(query_values, windows)
    if similarities:
        selected_indices = []
        for scores in similarities:
            if scores:
                best_index = max(
                    range(len(scores)),
                    key=lambda index: (scores[index], -index),
                )
                if best_index not in selected_indices:
                    selected_indices.append(best_index)
        selected_indices.sort()
        per_window_budget = max(
            1,
            (max_chars - 3 * max(0, len(selected_indices) - 1))
            // max(1, len(selected_indices)),
        )
        excerpts = [
            _expand_window_with_context(
                content,
                windows[index],
                per_window_budget,
            )
            for index in selected_indices
        ]
        return " … ".join(excerpts)
    raise MultilingualEvidenceSelectionError(
        "Multilingual evidence-window selection was unavailable; refusing to "
        "substitute a lexical excerpt for a cross-language claim."
    )


def _has_non_latin_letters(value: str) -> bool:
    """Detect script differences without assuming a particular transcript language."""
    return any(
        character.isalpha()
        and "LATIN" not in unicodedata.name(character, "")
        for character in value
    )


def _visible_excerpt(
    text: str,
    prompt_context: str,
    terms: set[str],
    claims: Sequence[str] | None = None,
    *,
    prefer_semantic: bool = False,
    required_phrase_groups: Sequence[Sequence[str]] = (),
) -> str | None:
    """Return relevant text only when each selected source fragment was prompt-visible."""
    source = " ".join(text.split())
    visible = " ".join(prompt_context.split())
    if not source or not visible:
        return None
    if source in visible:
        return _select_relevant_excerpt(
            source,
            claims or (),
            terms,
            max_chars=MAX_PASSAGE_CHARS,
            prefer_semantic=(
                prefer_semantic
                or _has_non_latin_letters(source)
                or _has_non_latin_letters(" ".join(claims or ()))
            ),
            required_phrase_groups=required_phrase_groups,
        )

    # A source that was only partially shown must not be expanded during audit.
    # Collect every exact source window reproduced in the prompt so aliases in
    # separate visible windows are not lost by choosing only the best lexical one.
    visible_windows = []
    for length in (MAX_PASSAGE_CHARS, 400, 320, 240, 160, 100, 64):
        if len(source) < length:
            continue
        step = max(24, length // 4)
        windows = [
            source[start:start + length]
            for start in range(0, max(1, len(source) - length + 1), step)
        ]
        visible_windows.extend(
            window for window in windows
            if window in visible and window not in visible_windows
        )

    if not visible_windows:
        return None

    registered_excerpt = _select_registered_phrase_excerpt(
        visible_windows,
        required_phrase_groups,
        max_chars=MAX_PASSAGE_CHARS,
    )
    if registered_excerpt is not None:
        return registered_excerpt

    return max(
        visible_windows,
        key=lambda value: len(terms & _terms(value)),
    )


def _format_caption_timestamp(seconds: float) -> str:
    total_seconds = max(0, int(float(seconds)))
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    remaining_seconds = total_seconds % 60
    if hours > 0:
        return (
            f"{hours:02d}:"
            f"{minutes:02d}:"
            f"{remaining_seconds:02d}"
        )
    return f"{minutes:02d}:{remaining_seconds:02d}"


def _visible_caption_segment_rows(
    document: Any,
    prompt_visible_context: str,
) -> str | None:
    """Return only exact timestamped caption rows reproduced in the prompt.

    Some indexes retain a reconstructed transcript_segments representation
    whose caption text differs from the flattened page_content chunk. The
    generation formatter may render those caption rows instead of page_content.
    This fallback maps a chunk to metadata caption rows only when the complete
    timestamp-and-text row is present in the actual prompt context.
    """
    metadata = _meta(document)
    segments = metadata.get("transcript_segments")
    if not isinstance(segments, list) or not segments:
        return None

    visible_context = " ".join(prompt_visible_context.split())
    visible_rows = []
    seen_rows = set()

    for segment in segments:
        if not isinstance(segment, dict):
            continue
        start = segment.get("start")
        end = segment.get("end")
        text = segment.get("text")
        if (
            isinstance(start, bool)
            or not isinstance(start, (int, float))
            or not math.isfinite(float(start))
            or float(start) < 0
            or isinstance(end, bool)
            or not isinstance(end, (int, float))
            or not math.isfinite(float(end))
            or float(end) < float(start)
            or not isinstance(text, str)
            or not text.strip()
        ):
            continue

        row = (
            f"- [{_format_caption_timestamp(start)}–"
            f"{_format_caption_timestamp(end)}] {text}"
        )
        normalized_row = " ".join(row.split())
        if normalized_row in visible_context and normalized_row not in seen_rows:
            seen_rows.add(normalized_row)
            visible_rows.append(row)

    if not visible_rows:
        return None
    return "\n".join(visible_rows)


def _visible_caption_segment_text(
    document: Any,
    prompt_visible_context: str,
) -> str | None:
    """Join only caption text from timestamped rows that were visible to generation."""
    rows = _visible_caption_segment_rows(document, prompt_visible_context)
    if not rows:
        return None
    visible_text = re.sub(r"(?m)^- \[[^\]]+\] ", "", rows)
    return visible_text if visible_text.strip() else None


def _registered_source_phrase_groups(
    registered_source_interpretations: Sequence[dict] | None,
) -> tuple[tuple[str, ...], ...]:
    """Return the source alternatives for each trusted, video-scoped mapping."""
    if not isinstance(registered_source_interpretations, (list, tuple)):
        return ()
    groups = []
    for mapping in registered_source_interpretations:
        if not isinstance(mapping, dict):
            continue
        source_phrases = mapping.get("source_phrases")
        if not isinstance(source_phrases, (list, tuple)):
            continue
        normalized = tuple(dict.fromkeys(
            " ".join(unicodedata.normalize("NFKC", phrase).split())
            for phrase in source_phrases
            if isinstance(phrase, str)
            and phrase.strip()
            and len(" ".join(unicodedata.normalize("NFKC", phrase).split())) <= 240
        ))
        if normalized:
            groups.append(normalized)
    return tuple(groups)


def _registered_source_alias_phrases(
    registered_source_interpretations: Sequence[dict] | None,
) -> list[str]:
    """Return bounded source phrases from trusted, video-scoped registry mappings."""
    return list(dict.fromkeys(
        phrase
        for group in _registered_source_phrase_groups(registered_source_interpretations)
        for phrase in group
    ))


def _registered_phrase_matches(
    sources: Sequence[str],
    phrase_groups: Sequence[Sequence[str]],
) -> list[tuple[str, int, int]]:
    """Find one exact visible source alias for each mapping group."""
    matches = []
    for alternatives in phrase_groups:
        found = False
        for source in sources:
            content = " ".join(source.split())
            if not content:
                continue
            for phrase in alternatives:
                normalized_phrase = " ".join(str(phrase).split())
                if not normalized_phrase:
                    continue
                pattern = re.compile(
                    r"(?<!\w)"
                    + r"\s+".join(re.escape(part) for part in normalized_phrase.split())
                    + r"(?!\w)",
                    re.IGNORECASE,
                )
                match = pattern.search(content)
                if match is not None:
                    matches.append((content, match.start(), match.end()))
                    found = True
                    break
            if found:
                break
    return matches


def _select_registered_phrase_excerpt(
    sources: Sequence[str],
    phrase_groups: Sequence[Sequence[str]],
    *,
    max_chars: int,
) -> str | None:
    """Keep exact source aliases visible in the prompt when compacting passages."""
    matches = _registered_phrase_matches(sources, phrase_groups)
    unique_matches = []
    seen = set()
    for source, start, end in matches:
        key = (source, start, end)
        if key not in seen:
            seen.add(key)
            unique_matches.append(key)
    if not unique_matches:
        return None

    minimum_length = sum(end - start for _source, start, end in unique_matches)
    minimum_length += 3 * max(0, len(unique_matches) - 1)
    if minimum_length > max_chars:
        return None

    for padding in (96, 64, 32, 16, 0):
        excerpts = []
        for source, start, end in unique_matches:
            excerpt_start = max(0, start - padding)
            excerpt_end = min(len(source), end + padding)
            if excerpt_start > 0:
                boundary = source.rfind(" ", 0, excerpt_start)
                excerpt_start = boundary + 1 if boundary >= 0 else 0
            if excerpt_end < len(source):
                boundary = source.find(" ", excerpt_end)
                if boundary >= 0:
                    excerpt_end = boundary
            excerpts.append(source[excerpt_start:excerpt_end])
        excerpt = " … ".join(value for value in excerpts if value)
        if len(excerpt) <= max_chars:
            return excerpt
    return None


def _matched_registered_source_interpretations(
    visible_text: str,
    registered_source_interpretations: Sequence[dict] | None,
) -> tuple[tuple[str, str], ...]:
    """Return exact registered source aliases visible in this individual passage."""
    normalized_visible = " ".join(
        unicodedata.normalize("NFKC", visible_text or "").split()
    ).casefold()
    if not normalized_visible:
        return ()

    matches = []
    seen = set()
    for mapping in registered_source_interpretations or ():
        if not isinstance(mapping, dict):
            continue
        source_phrases = mapping.get("source_phrases")
        canonical_claim = mapping.get("canonical_claim")
        if (
            not isinstance(source_phrases, (list, tuple))
            or not isinstance(canonical_claim, str)
            or not canonical_claim.strip()
        ):
            continue
        normalized_claim = " ".join(canonical_claim.split())
        if len(normalized_claim) > 240:
            continue

        matched_phrase = None
        for phrase in source_phrases:
            if not isinstance(phrase, str):
                continue
            normalized_phrase = " ".join(
                unicodedata.normalize("NFKC", phrase).split()
            ).casefold()
            if not normalized_phrase or len(normalized_phrase) > 240:
                continue
            pattern = re.compile(
                r"(?<!\w)" + re.escape(normalized_phrase) + r"(?!\w)"
            )
            if pattern.search(normalized_visible):
                matched_phrase = " ".join(phrase.split())
                break
        if matched_phrase is None:
            continue

        key = (matched_phrase, normalized_claim)
        if key in seen:
            continue
        seen.add(key)
        matches.append(key)
        if len(matches) >= 8:
            break
    return tuple(matches)


def _registered_interpretations_for_visible_passage(
    visible_text: str,
    registered_source_interpretations: Sequence[dict] | None,
) -> tuple[str, ...]:
    """Attach only curated mappings whose exact source phrase is visible in this passage."""
    return tuple(
        (
            f"The exact transcript phrase {matched_phrase!r} in this passage "
            f"is a curated, video-scoped caption alias for {canonical_claim!r}. "
            "This mapping applies only to that stated relationship."
        )
        for matched_phrase, canonical_claim in _matched_registered_source_interpretations(
            visible_text,
            registered_source_interpretations,
        )
    )


def _normalize_registered_answer_phrase(value: str) -> str:
    """Normalize wording for exact registered-answer alias matching."""
    if not isinstance(value, str):
        return ""
    normalized = unicodedata.normalize("NFKC", value)
    normalized = re.sub(r"[^\w]+", " ", normalized, flags=re.UNICODE)
    return " ".join(normalized.casefold().split())


def _registered_interpretation_support_references(
    claim: str,
    passages: Sequence[EvidencePassage],
    registered_source_interpretations: Sequence[dict] | None,
    video_id: str,
) -> tuple[EvidenceReference, ...]:
    """Return same-passage references for an exact, video-scoped registered claim alias.

    This is deliberately stricter than retrieval ranking: the complete normalized
    answer claim must equal an approved answer phrase, and its exact registered
    source phrase must appear in the same passage that carries the interpretation.
    """
    normalized_claim = _normalize_registered_answer_phrase(claim)
    if not normalized_claim:
        return ()

    references = []
    seen_references = set()
    for mapping in registered_source_interpretations or ():
        if not isinstance(mapping, dict):
            continue
        canonical_claim = mapping.get("canonical_claim")
        answer_phrases = mapping.get("answer_phrases")
        if not isinstance(answer_phrases, (list, tuple)):
            answer_phrases = (canonical_claim,)
        approved_answers = {
            _normalize_registered_answer_phrase(phrase)
            for phrase in answer_phrases
            if isinstance(phrase, str)
        }
        if normalized_claim not in approved_answers:
            continue

        for passage in passages:
            if passage.video_id != video_id:
                continue
            matched = _matched_registered_source_interpretations(
                passage.text,
                (mapping,),
            )
            for matched_phrase, matched_claim in matched:
                expected_note = (
                    f"The exact transcript phrase {matched_phrase!r} in this passage "
                    f"is a curated, video-scoped caption alias for {matched_claim!r}. "
                    "This mapping applies only to that stated relationship."
                )
                if expected_note not in passage.registered_interpretations:
                    continue
                for reference in passage.references:
                    if reference.video_id != video_id:
                        continue
                    identity = (reference.video_id, reference.chunk_id)
                    if identity in seen_references:
                        continue
                    seen_references.add(identity)
                    references.append(reference)

    return tuple(references)


def _registered_claim_mapping_score(
    claim: str,
    canonical_claim: str,
) -> int:
    """Match a curated canonical relationship to a generated answer claim."""
    claim_terms = _terms(claim)
    canonical_terms = _terms(canonical_claim)
    if not claim_terms or not canonical_terms or len(canonical_terms) < 3:
        return 0
    if canonical_terms.issubset(claim_terms):
        return 100 + len(canonical_terms)

    overlap = len(claim_terms & canonical_terms)
    required_overlap = max(2, math.ceil(len(canonical_terms) * 0.8))
    claim_coverage = overlap / len(claim_terms)
    if overlap >= required_overlap and claim_coverage >= 0.35:
        return 50 + overlap
    return 0

def _select_documents(
    results: Sequence[Any],
    included_ids: Sequence[Any] | None,
    claims: Sequence[str],
    prompt_visible_context: str | None,
    claim_evidence_ids: Sequence[Sequence[Any]] | None = None,
    registered_source_interpretations: Sequence[dict] | None = None,
) -> list[tuple[Any, str]]:
    """Select prompt-visible sources while preserving point-to-source links."""
    if not isinstance(included_ids, (list, tuple, set)):
        return []
    allowed = {str(value) for value in included_ids if value is not None}
    if not allowed or not isinstance(prompt_visible_context, str) or not prompt_visible_context.strip():
        return []
    registered_source_phrase_groups = _registered_source_phrase_groups(
        registered_source_interpretations
    )
    registered_source_phrases = _registered_source_alias_phrases(
        registered_source_interpretations
    )
    selection_claims = list(dict.fromkeys([*claims, *registered_source_phrases]))
    all_claim_terms = _terms(" ".join(selection_claims))

    claim_ids: list[list[str]] = []
    for index in range(len(claims)):
        values = (
            claim_evidence_ids[index]
            if isinstance(claim_evidence_ids, (list, tuple))
            and index < len(claim_evidence_ids)
            and isinstance(claim_evidence_ids[index], (list, tuple, set))
            else ()
        )
        claim_ids.append(list(dict.fromkeys(
            str(value) for value in values if value is not None
        )))

    claim_indexes_by_chunk: dict[str, list[int]] = {}
    for claim_index, chunk_ids in enumerate(claim_ids):
        for chunk_id in chunk_ids:
            claim_indexes_by_chunk.setdefault(chunk_id, []).append(claim_index)

    candidates, seen = [], set()
    for rank, pair in enumerate(results):
        if not isinstance(pair, (tuple, list)) or not pair:
            continue
        document = pair[0]
        meta = _meta(document)
        chunk_id = meta.get("chunk_id")
        text = getattr(document, "page_content", None)
        if chunk_id is None or not isinstance(text, str) or not text.strip():
            continue
        chunk_key = str(chunk_id)
        if chunk_key not in allowed:
            continue
        key = (str(meta.get("video_id", "")), chunk_key)
        if key in seen:
            continue
        seen.add(key)

        direct_claim_indexes = claim_indexes_by_chunk.get(chunk_key, [])
        direct_claims = [
            claims[index]
            for index in direct_claim_indexes
            if 0 <= index < len(claims)
        ]
        excerpt_claims = list(dict.fromkeys([
            *(direct_claims or claims),
            *registered_source_phrases,
        ]))
        excerpt_terms = _terms(" ".join(excerpt_claims)) or all_claim_terms
        transcript_language = str(
            meta.get("language_code") or meta.get("language") or ""
        ).strip().casefold()
        non_english_transcript = bool(
            transcript_language
            and transcript_language.split("-", 1)[0] not in {"en", "eng", "english"}
        )
        visible_text = _visible_excerpt(
            text,
            prompt_visible_context,
            excerpt_terms or all_claim_terms,
            claims=excerpt_claims,
            prefer_semantic=non_english_transcript,
            required_phrase_groups=registered_source_phrase_groups,
        )
        visible_caption_text = _visible_caption_segment_text(
            document,
            prompt_visible_context,
        )
        if visible_caption_text:
            visible_sources = [
                value for value in (visible_text, visible_caption_text)
                if isinstance(value, str) and value.strip()
            ]
            registered_excerpt = _select_registered_phrase_excerpt(
                visible_sources,
                registered_source_phrase_groups,
                max_chars=MAX_PASSAGE_CHARS,
            )
            if registered_excerpt is not None:
                visible_text = registered_excerpt
            elif not visible_text:
                visible_text = _select_relevant_excerpt(
                    visible_caption_text,
                    excerpt_claims,
                    excerpt_terms or all_claim_terms,
                    max_chars=MAX_PASSAGE_CHARS,
                    prefer_semantic=(
                        non_english_transcript
                        or _has_non_latin_letters(visible_caption_text)
                        or _has_non_latin_letters(" ".join(direct_claims or claims))
                    ),
                    required_phrase_groups=registered_source_phrase_groups,
                )
        if not visible_text:
            continue
        content_terms = _terms(visible_text)
        scores = [
            len(_terms(claim) & content_terms)
            for claim in claims
        ]
        visible_mappings = _matched_registered_source_interpretations(
            visible_text,
            registered_source_interpretations,
        )
        registered_claim_scores = [
            max(
                (
                    _registered_claim_mapping_score(claim, canonical_claim)
                    for _source_phrase, canonical_claim in visible_mappings
                ),
                default=0,
            )
            for claim in claims
        ]
        candidates.append({
            "document": document,
            "visible_text": visible_text,
            "rank": rank,
            "scores": scores,
            "registered_claim_scores": registered_claim_scores,
        })

    candidate_by_id = {
        str(_meta(item["document"]).get("chunk_id")): item
        for item in candidates
    }

    if claim_evidence_ids is not None and claim_ids:
        direct_matches = [
            [
                chunk_id
                for chunk_id in chunk_ids
                if chunk_id in candidate_by_id
            ]
            for chunk_ids in claim_ids
        ]
        if all(direct_matches):
            selected, selected_ids = [], set()

            def add_direct_candidate(chunk_id: str) -> None:
                if chunk_id in selected_ids:
                    return
                candidate = candidate_by_id[chunk_id]
                selected.append((candidate["document"], candidate["visible_text"]))
                selected_ids.add(chunk_id)

            # Preserve at least one exact passage per point. Extra citations are
            # included round-robin within the fixed passage ceiling.
            for matches in direct_matches:
                add_direct_candidate(matches[0])
                if len(selected) >= MAX_PASSAGES:
                    return selected

            max_direct_ids = max((len(values) for values in direct_matches), default=0)
            for source_offset in range(1, max_direct_ids):
                for matches in direct_matches:
                    if source_offset < len(matches):
                        add_direct_candidate(matches[source_offset])
                        if len(selected) >= MAX_PASSAGES:
                            return selected
            return selected

    if len(candidates) <= MAX_PASSAGES:
        return [(item["document"], item["visible_text"]) for item in candidates]

    selected, selected_ids = [], set()

    def add_candidate(chunk_id: str) -> bool:
        candidate = candidate_by_id.get(chunk_id)
        if candidate is None or chunk_id in selected_ids:
            return False
        selected.append((candidate["document"], candidate["visible_text"]))
        selected_ids.add(chunk_id)
        return True

    # Reserve at least one directly cited, prompt-visible source per claim.
    for chunk_ids in claim_ids:
        for chunk_id in chunk_ids:
            if add_candidate(chunk_id):
                break
        if len(selected) >= MAX_PASSAGES:
            return selected

    # Then include further cited sources fairly across claims.
    max_direct_ids = max((len(values) for values in claim_ids), default=0)
    for source_offset in range(1, max_direct_ids):
        for chunk_ids in claim_ids:
            if source_offset < len(chunk_ids):
                add_candidate(chunk_ids[source_offset])
                if len(selected) >= MAX_PASSAGES:
                    return selected

    # Reserve exact, prompt-visible registered evidence mappings before
    # filling the remaining passage budget with lexical matches. Without this
    # step a phrase such as "I acquired Eden" can lose to unrelated passages
    # because its canonical answer wording ("Mallya acquired Air Deccan") has
    # little literal overlap with the transcript.
    for claim_index in range(len(claims)):
        ranked_registered = sorted(
            candidates,
            key=lambda item: (
                item["registered_claim_scores"][claim_index],
                item["scores"][claim_index],
                -item["rank"],
            ),
            reverse=True,
        )
        for item in ranked_registered:
            if item["registered_claim_scores"][claim_index] <= 0:
                break
            chunk_id = str(_meta(item["document"]).get("chunk_id"))
            add_candidate(chunk_id)
            break
        if len(selected) >= MAX_PASSAGES:
            return selected

    # Claims without a usable direct source receive the best lexical fallback.
    for claim_index in range(len(claims)):
        selected_supports_claim = any(
            _terms(claims[claim_index]) & _terms(
                getattr(document, "page_content", "")
            )
            for document, _visible_text in selected
        )
        if selected_supports_claim:
            continue
        ranked = sorted(
            candidates,
            key=lambda item: (
                item["scores"][claim_index],
                max(item["scores"], default=0),
                -item["rank"],
            ),
            reverse=True,
        )
        for item in ranked:
            chunk_id = str(_meta(item["document"]).get("chunk_id"))
            if item["scores"][claim_index] > 0 and chunk_id not in selected_ids:
                add_candidate(chunk_id)
                break
        if len(selected) >= MAX_PASSAGES:
            return selected

    for item in sorted(
        candidates,
        key=lambda value: (max(value["scores"], default=0), -value["rank"]),
        reverse=True,
    ):
        chunk_id = str(_meta(item["document"]).get("chunk_id"))
        add_candidate(chunk_id)
        if len(selected) >= MAX_PASSAGES:
            break
    return selected


def verify_answer_claims(
    *,
    answer: str,
    question: str,
    video_id: str,
    retrieved_results: Sequence[Any],
    included_chunk_ids: Sequence[Any] | None,
    prompt_visible_context: str | None,
    client: Any,
    fallback_answer: str,
    structured_claims: Sequence[dict] | None = None,
    registered_source_interpretations: Sequence[dict] | None = None,
) -> dict:
    """Verify claims against exact prompt-visible sources.

    Overview points can carry their own source chunk IDs. Structured overview
    audits support up to twenty-one claims; ordinary answers retain the existing
    fourteen-claim ceiling. Assessments are processed in batches of at most eight
    aspects per provider request.
    """
    disclosures = _answer_disclosures(answer)
    claim_evidence_ids: list[list[str]] | None = None

    if isinstance(structured_claims, (list, tuple)):
        normalized_claims = []
        normalized_evidence_ids = []
        normalized_is_backup = []
        for item in structured_claims:
            if not isinstance(item, dict):
                continue
            text = item.get("text")
            evidence_ids = item.get("evidence_chunk_ids", [])
            if not isinstance(text, str) or not text.strip():
                continue
            if not isinstance(evidence_ids, (list, tuple, set)):
                evidence_ids = []
            normalized_claims.append(" ".join(text.split()))
            normalized_evidence_ids.append(list(dict.fromkeys(
                str(value) for value in evidence_ids if value is not None
            )))
            normalized_is_backup.append(item.get("is_backup") is True)
        all_claims = normalized_claims
        claim_evidence_ids = normalized_evidence_ids
        structured_mode = True
    else:
        all_claims = split_answer_claims(answer, max_claims=None)
        claim_evidence_ids = None
        normalized_is_backup = []
        structured_mode = False

    claim_limit = (
        MAX_STRUCTURED_OVERVIEW_CLAIMS
        if structured_mode
        else MAX_TOTAL_CLAIMS
    )
    claims = all_claims[:claim_limit]
    if claim_evidence_ids is not None:
        claim_evidence_ids = claim_evidence_ids[:claim_limit]
    normalized_is_backup = normalized_is_backup[:claim_limit]
    truncated_claim_count = max(0, len(all_claims) - len(claims))
    candidate_claim_manifest = (
        [
            {
                "claim_index": index,
                "text": claim[:600],
                "evidence_chunk_ids": (
                    claim_evidence_ids[index - 1]
                    if claim_evidence_ids is not None
                    else []
                ),
                "is_backup": (
                    normalized_is_backup[index - 1]
                    if index - 1 < len(normalized_is_backup)
                    else False
                ),
            }
            for index, claim in enumerate(claims, start=1)
        ]
        if structured_mode
        else []
    )

    if (
        (not structured_mode and not should_verify_answer(answer, question))
        or (
            isinstance(fallback_answer, str)
            and isinstance(answer, str)
            and answer.strip() == fallback_answer.strip()
        )
    ):
        return {
            "answer": answer,
            "performed": False,
            "status": "not_required",
            "claim_count": len(claims),
            "truncated_claim_count": truncated_claim_count,
            "supported_claim_count": 0,
            "partial_claim_count": 0,
            "removed_claim_count": 0,
            "supported_chunk_ids": [],
            "error_code": None,
        }

    registered_source_phrase_groups = _registered_source_phrase_groups(
        registered_source_interpretations
    )
    all_claim_evidence: list[dict] = []
    all_supported_chunk_ids: list[str] = []
    batch_diagnostics = []

    for batch_start in range(0, len(claims), MAX_CLAIMS):
        batch_claims = claims[batch_start:batch_start + MAX_CLAIMS]
        batch_evidence_ids = (
            claim_evidence_ids[batch_start:batch_start + MAX_CLAIMS]
            if claim_evidence_ids is not None
            else None
        )
        try:
            documents = _select_documents(
                retrieved_results,
                included_chunk_ids,
                batch_claims,
                prompt_visible_context,
                claim_evidence_ids=batch_evidence_ids,
                registered_source_interpretations=registered_source_interpretations,
            )
        except MultilingualEvidenceSelectionError:
            logger.exception(
                "Cross-language claim assessment stopped because multilingual "
                "evidence-window selection was unavailable."
            )
            return {
                "answer": answer,
                "performed": True,
                "status": AssessmentRunStatus.PROVIDER_ERROR.value,
                "claim_count": len(claims),
                "truncated_claim_count": truncated_claim_count,
                "supported_claim_count": 0,
                "partial_claim_count": 0,
                "removed_claim_count": 0,
                "supported_chunk_ids": [],
                "assessment_selected_chunk_ids": [],
                "candidate_claim_manifest": candidate_claim_manifest,
                "error_code": "multilingual_evidence_selection_unavailable",
            }
        if not batch_claims or not documents:
            return {
                "answer": _append_answer_disclosures(fallback_answer, disclosures),
                "performed": True,
                "status": "no_prompt_visible_evidence",
                "claim_count": len(claims),
                "truncated_claim_count": truncated_claim_count,
                "supported_claim_count": 0,
                "partial_claim_count": 0,
                "removed_claim_count": len(claims),
                "supported_chunk_ids": [],
                "assessment_selected_chunk_ids": [],
                "error_code": "no_prompt_visible_evidence",
            }

        terms = _terms(question + " " + " ".join(batch_claims))
        registered_source_phrases = _registered_source_alias_phrases(
            registered_source_interpretations
        )
        excerpt_limits = tuple(dict.fromkeys((
            MAX_PASSAGE_CHARS,
            560,
            480,
            400,
            320,
            240,
            192,
            160,
            128,
            96,
            64,
        )))
        result = None
        selected_excerpt_limit = MAX_PASSAGE_CHARS
        compaction_attempts = 0
        selected_documents_for_batch = []
        for excerpt_limit in excerpt_limits:
            selected_excerpt_limit = excerpt_limit
            compaction_attempts += 1
            passages = []
            selected_documents_for_batch = []
            for index, (document, visible_text) in enumerate(documents, start=1):
                meta = _meta(document)
                chunk_id = str(meta.get("chunk_id"))
                direct_indexes = [
                    claim_index
                    for claim_index, ids in enumerate(batch_evidence_ids or [])
                    if chunk_id in ids
                ]
                direct_passage_claims = [
                    batch_claims[claim_index]
                    for claim_index in direct_indexes
                    if 0 <= claim_index < len(batch_claims)
                ]
                passage_claims = list(dict.fromkeys([
                    *(direct_passage_claims or batch_claims),
                    *registered_source_phrases,
                ]))
                passage_terms = _terms(" ".join(passage_claims)) or terms
                passage_text = _select_relevant_excerpt(
                    visible_text,
                    passage_claims,
                    passage_terms,
                    max_chars=excerpt_limit,
                    prefer_semantic=(
                        bool(str(meta.get("language_code") or meta.get("language") or "").strip())
                        and str(
                            meta.get("language_code") or meta.get("language") or ""
                        ).strip().casefold().split("-", 1)[0]
                        not in {"en", "eng", "english"}
                    )
                    or _has_non_latin_letters(visible_text)
                    or _has_non_latin_letters(" ".join(passage_claims or batch_claims)),
                    required_phrase_groups=registered_source_phrase_groups,
                )
                try:
                    start, end = float(meta.get("start")), float(meta.get("end"))
                    if (
                        not math.isfinite(start)
                        or not math.isfinite(end)
                        or start < 0
                        or end <= start
                    ):
                        start = end = None
                except (TypeError, ValueError, OverflowError):
                    start = end = None
                transcript_language = (
                    meta.get("language_code") or meta.get("language")
                )
                passages.append(EvidencePassage(
                    passage_id=f"A{index:02d}",
                    text=passage_text,
                    references=(EvidenceReference(
                        video_id=video_id,
                        chunk_id=chunk_id,
                        start_seconds=start,
                        end_seconds=end,
                    ),),
                    transcript_language=(
                        transcript_language
                        if isinstance(transcript_language, str)
                        and transcript_language.strip()
                        else None
                    ),
                    registered_interpretations=(
                        _registered_interpretations_for_visible_passage(
                            passage_text,
                            registered_source_interpretations,
                        )
                    ),
                ))
                selected_documents_for_batch.append(document)

            aspects = tuple(
                EvidenceAspect(
                    aspect_id=f"claim_{index:02d}",
                    description=claim[:900],
                    required=True,
                )
                for index, claim in enumerate(batch_claims, start=1)
            )
            analysis = QuestionAnalysis(
                intent=QuestionIntent.DIRECT_FACT,
                language="en",
                aspects=aspects,
                video_id=video_id,
                subject=question[:240],
                analysis_source="generated_answer_claim_audit",
            )

            try:
                result = assess_evidence_support(
                    analysis,
                    passages,
                    client,
                    max_input_chars=MAX_INPUT_CHARS,
                    max_passages=MAX_PASSAGES,
                    max_aspects=MAX_CLAIMS,
                    compact_prompt=True,
                )
            except Exception:
                logger.exception("Unexpected answer claim assessment failure.")
                return {
                    "answer": answer,
                    "performed": True,
                    "status": AssessmentRunStatus.PROVIDER_ERROR.value,
                    "claim_count": len(claims),
                    "truncated_claim_count": truncated_claim_count,
                    "supported_claim_count": 0,
                    "partial_claim_count": 0,
                    "removed_claim_count": 0,
                    "supported_chunk_ids": [],
                    "assessment_batch_count": len(batch_diagnostics) + 1,
                    "assessment_compaction_attempts": compaction_attempts,
                    "assessment_passage_excerpt_limit": excerpt_limit,
                    "error_code": "unexpected_assessment_error",
                }

            diagnostic = result.diagnostics
            if not (
                diagnostic.status is AssessmentRunStatus.BUDGET_EXCEEDED
                and diagnostic.error_code == "assessment_input_character_budget_exceeded"
            ):
                break

        diagnostic = result.diagnostics
        if diagnostic.status is not AssessmentRunStatus.COMPLETED:
            return {
                "answer": answer,
                "performed": True,
                "status": diagnostic.status.value,
                "claim_count": len(claims),
                "truncated_claim_count": truncated_claim_count,
                "supported_claim_count": 0,
                "partial_claim_count": 0,
                "removed_claim_count": 0,
                "supported_chunk_ids": [],
                "error_code": diagnostic.error_code,
                "retry_after_seconds": getattr(diagnostic, "retry_after_seconds", None),
                "assessment_batch_count": len(batch_diagnostics) + 1,
                "assessment_request_count": (
                    sum(item["request_count"] for item in batch_diagnostics)
                    + (getattr(diagnostic, "request_count", 0) or 0)
                ),
                "assessment_elapsed_ms": (
                    sum(item["elapsed_ms"] for item in batch_diagnostics)
                    + (getattr(diagnostic, "elapsed_ms", 0.0) or 0.0)
                ),
                "assessment_input_chars": getattr(diagnostic, "input_chars", 0),
                "assessment_input_chars_total": (
                    sum(item["input_chars"] for item in batch_diagnostics)
                    + (getattr(diagnostic, "input_chars", 0) or 0)
                ),
                "assessment_input_limit_chars": getattr(
                    diagnostic,
                    "input_limit_chars",
                    MAX_INPUT_CHARS,
                ),
                "assessment_passage_count": getattr(
                    diagnostic,
                    "passage_count",
                    len(documents),
                ),
                "assessment_aspect_count": getattr(
                    diagnostic,
                    "aspect_count",
                    len(batch_claims),
                ),
                "assessment_input_tokens": (
                    sum(item["input_tokens"] for item in batch_diagnostics)
                    + (getattr(diagnostic, "input_tokens", 0) or 0)
                ),
                "assessment_output_tokens": (
                    sum(item["output_tokens"] for item in batch_diagnostics)
                    + (getattr(diagnostic, "output_tokens", 0) or 0)
                ),
                "assessment_output_chars": (
                    sum(item["output_chars"] for item in batch_diagnostics)
                    + (getattr(diagnostic, "output_chars", 0) or 0)
                ),
                "assessment_compaction_attempts": (
                    sum(item["compaction_attempts"] for item in batch_diagnostics)
                    + compaction_attempts
                ),
                "assessment_passage_excerpt_limit": selected_excerpt_limit,
                "assessment_finish_reason": getattr(diagnostic, "finish_reason", None),
                "assessment_validation_error_code": getattr(
                    diagnostic,
                    "validation_error_code",
                    None,
                ),
                "assessment_validation_retry_count": (
                    sum(item.get("validation_retry_count", 0) for item in batch_diagnostics)
                    + getattr(diagnostic, "validation_retry_count", 0)
                ),
                "assessment_selected_chunk_ids": list(dict.fromkeys(
                    [
                        chunk_id
                        for item in batch_diagnostics
                        for chunk_id in item["selected_chunk_ids"]
                    ]
                    + [
                        str(_meta(document).get("chunk_id"))
                        for document, _visible_text in documents
                    ]
                )),
            }

        batch_diagnostics.append({
            "input_chars": getattr(diagnostic, "input_chars", 0),
            "passage_count": getattr(diagnostic, "passage_count", len(documents)),
            "aspect_count": getattr(diagnostic, "aspect_count", len(batch_claims)),
            "request_count": getattr(diagnostic, "request_count", 0),
            "elapsed_ms": getattr(diagnostic, "elapsed_ms", 0.0),
            "input_tokens": getattr(diagnostic, "input_tokens", 0) or 0,
            "output_tokens": getattr(diagnostic, "output_tokens", 0) or 0,
            "output_chars": getattr(diagnostic, "output_chars", 0) or 0,
            "finish_reason": getattr(diagnostic, "finish_reason", None),
            "validation_error_code": getattr(
                diagnostic,
                "validation_error_code",
                None,
            ),
            "validation_retry_count": getattr(diagnostic, "validation_retry_count", 0),
            "compaction_attempts": compaction_attempts,
            "excerpt_limit": selected_excerpt_limit,
            "selected_chunk_ids": [
                str(_meta(document).get("chunk_id"))
                for document in selected_documents_for_batch
            ],
            "registered_interpretation_selected_chunk_ids": [
                str(_meta(document).get("chunk_id"))
                for document, passage in zip(selected_documents_for_batch, passages)
                if passage.registered_interpretations
            ],
            "passage_char_counts": [len(passage.text) for passage in passages],
            "transcript_languages": list(dict.fromkeys(
                passage.transcript_language
                for passage in passages
                if passage.transcript_language
            )),
            "excerpt_strategy": "multilingual_semantic_with_lexical_fast_path",
        })

        by_id = {item.aspect_id: item for item in result.assessments}
        notes_by_id = {
            note.aspect_id: note
            for note in getattr(result, "notes", ())
            if isinstance(getattr(note, "aspect_id", None), str)
        }
        for local_index, _claim in enumerate(batch_claims, start=1):
            global_index = batch_start + local_index
            item = by_id.get(f"claim_{local_index:02d}")
            if item is None:
                all_claim_evidence.append({
                    "claim_index": global_index,
                    "status": "unknown",
                    "supporting_chunk_ids": [],
                    "support_score": 0.0,
                    "assessment_summary": None,
                })
                continue
            registered_references = _registered_interpretation_support_references(
                _claim,
                passages,
                registered_source_interpretations,
                video_id,
            )
            registered_interpretation_applied = False
            if (
                registered_references
                and item.status in {
                    EvidenceSupportStatus.MISSING,
                    EvidenceSupportStatus.UNKNOWN,
                    EvidenceSupportStatus.PARTIAL,
                }
            ):
                # Exact, reviewed registry evidence is an application-level
                # support contract. It may resolve an assessor omission, but it
                # must never override a contradiction or provider failure.
                item = EvidenceAssessment(
                    aspect_id=item.aspect_id,
                    status=EvidenceSupportStatus.SUPPORTED,
                    support_score=1.0,
                    supporting_evidence=registered_references,
                    method="registered_interpretation_exact_match",
                )
                registered_interpretation_applied = True

            references = (
                item.supporting_evidence
                if item.status in {
                    EvidenceSupportStatus.SUPPORTED,
                    EvidenceSupportStatus.PARTIAL,
                }
                else ()
            )
            claim_chunk_ids = list(dict.fromkeys(
                str(reference.chunk_id)
                for reference in references
                if reference.video_id == video_id
            ))
            registered_chunk_ids = (
                list(dict.fromkeys(
                    str(reference.chunk_id)
                    for reference in registered_references
                    if reference.video_id == video_id
                ))
                if registered_interpretation_applied
                else []
            )
            note = notes_by_id.get(f"claim_{local_index:02d}")
            support_score = getattr(item, "support_score", None)
            assessment_summary = (
                "Supported by an exact registered interpretation in the same "
                f"prompt-visible passage(s): {', '.join(registered_chunk_ids)}."
                if registered_interpretation_applied
                else getattr(note, "summary", None)
            )
            all_claim_evidence.append({
                "claim_index": global_index,
                "status": item.status.value,
                "supporting_chunk_ids": claim_chunk_ids,
                "support_score": (
                    round(float(support_score), 4)
                    if isinstance(support_score, (int, float))
                    and not isinstance(support_score, bool)
                    else None
                ),
                "assessment_summary": assessment_summary,
                "registered_interpretation_applied": registered_interpretation_applied,
                "registered_interpretation_chunk_ids": registered_chunk_ids,
                "verification_method": (
                    item.method
                    if registered_interpretation_applied
                    else "independent_assessor"
                ),
            })
            all_supported_chunk_ids.extend(claim_chunk_ids)

    all_supported_chunk_ids = list(dict.fromkeys(all_supported_chunk_ids))
    evidence_by_index = {
        item["claim_index"]: item for item in all_claim_evidence
    }
    kept = []
    supported = partial = removed = conflicted = 0
    for index, claim in enumerate(claims, start=1):
        evidence = evidence_by_index.get(index, {})
        status = evidence.get("status", "unknown")
        if status == "supported":
            kept.append(claim)
            supported += 1
        elif status == "partial":
            kept.append("The transcript only partially supports this detail: " + claim)
            partial += 1
        else:
            removed += 1
            if status in {"conflicted", "contradicted"}:
                conflicted += 1

    if not kept:
        verified = fallback_answer
    else:
        verified = "\n".join(
            f"{index}. {claim}" for index, claim in enumerate(kept, start=1)
        )
        if removed:
            verified += (
                "\n\nI left out details that the available transcript did not "
                "clearly establish."
            )
        if conflicted:
            verified += (
                "\nThe transcript contains conflicting information about at "
                "least one omitted point."
            )
    if truncated_claim_count:
        verified += (
            "\n\nAdditional details were omitted because the answer exceeded "
            f"the {claim_limit}-claim verification limit."
        )
    verified = _append_answer_disclosures(verified, disclosures)

    return {
        "answer": verified,
        "performed": True,
        "status": "completed",
        "claim_count": len(claims),
        "truncated_claim_count": truncated_claim_count,
        "supported_claim_count": supported,
        "partial_claim_count": partial,
        "removed_claim_count": removed,
        "supported_chunk_ids": all_supported_chunk_ids,
        "claim_evidence": all_claim_evidence,
        "registered_interpretation_applied_claim_count": sum(
            item.get("registered_interpretation_applied") is True
            for item in all_claim_evidence
        ),
        "error_code": None,
        "assessment_batch_count": len(batch_diagnostics),
        "assessment_request_count": sum(item["request_count"] for item in batch_diagnostics),
        "assessment_elapsed_ms": sum(item["elapsed_ms"] for item in batch_diagnostics),
        "assessment_input_chars": max(
            (item["input_chars"] for item in batch_diagnostics),
            default=0,
        ),
        "assessment_input_chars_total": sum(
            item["input_chars"] for item in batch_diagnostics
        ),
        "assessment_input_limit_chars": MAX_INPUT_CHARS,
        "assessment_passage_count": max(
            (item["passage_count"] for item in batch_diagnostics),
            default=0,
        ),
        "assessment_passage_total_count": sum(
            item["passage_count"] for item in batch_diagnostics
        ),
        "assessment_aspect_count": max(
            (item["aspect_count"] for item in batch_diagnostics),
            default=0,
        ),
        "assessment_assessed_claim_count": len(claims),
        "assessment_max_aspects_per_request": max(
            (item["aspect_count"] for item in batch_diagnostics),
            default=0,
        ),
        "assessment_input_tokens": sum(item["input_tokens"] for item in batch_diagnostics),
        "assessment_output_tokens": sum(item["output_tokens"] for item in batch_diagnostics),
        "assessment_output_chars": sum(item["output_chars"] for item in batch_diagnostics),
        "assessment_finish_reason": (
            batch_diagnostics[-1]["finish_reason"] if batch_diagnostics else None
        ),
        "assessment_validation_error_code": next(
            (
                item["validation_error_code"]
                for item in batch_diagnostics
                if item["validation_error_code"]
            ),
            None,
        ),
        "assessment_validation_retry_count": sum(
            item.get("validation_retry_count", 0) for item in batch_diagnostics
        ),
        "assessment_compaction_attempts": sum(
            item["compaction_attempts"] for item in batch_diagnostics
        ),
        "assessment_passage_excerpt_limit": min(
            (item["excerpt_limit"] for item in batch_diagnostics),
            default=MAX_PASSAGE_CHARS,
        ),
        "assessment_selected_chunk_ids": list(dict.fromkeys(
            chunk_id
            for item in batch_diagnostics
            for chunk_id in item["selected_chunk_ids"]
        )),
        "assessment_registered_interpretation_chunk_ids": list(dict.fromkeys(
            chunk_id
            for item in batch_diagnostics
            for chunk_id in item["registered_interpretation_selected_chunk_ids"]
        )),
        "assessment_batches": batch_diagnostics,
        "candidate_claim_manifest": candidate_claim_manifest,
    }

