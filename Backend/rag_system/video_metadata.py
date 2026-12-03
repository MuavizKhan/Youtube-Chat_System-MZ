"""Canonical video metadata and conservative technical-identifier spelling.

Video metadata is kept separate from transcript evidence. It may establish a
canonical spelling, but it must never be used as proof that a video made a
particular factual claim.
"""
from __future__ import annotations

import math
import re
from typing import Any, Literal, Mapping

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class VideoChapterMetadata(BaseModel):
    """A chapter title anchored to its original video timestamp."""

    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=1, max_length=500)
    start_seconds: float = Field(ge=0, le=86_400, allow_inf_nan=False)
    source: Literal["player_chapters", "description_timestamps"] = "player_chapters"

    @field_validator("title")
    @classmethod
    def normalize_title(cls, value: str) -> str:
        cleaned = " ".join(value.split())
        if not cleaned:
            raise ValueError("chapter title must not be blank.")
        return cleaned


class BrowserVideoMetadata(BaseModel):
    """Bounded public metadata captured from the active YouTube page."""

    model_config = ConfigDict(extra="forbid")

    title: str | None = Field(default=None, max_length=1_000)
    description: str | None = Field(default=None, max_length=50_000)
    chapters: list[VideoChapterMetadata] = Field(default_factory=list, max_length=500)

    @field_validator("title", "description")
    @classmethod
    def normalize_optional_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None

    @model_validator(mode="after")
    def validate_metadata_size_and_chronology(self) -> "BrowserVideoMetadata":
        total_characters = len(self.title or "") + len(self.description or "")
        previous_start = -1.0
        for chapter in self.chapters:
            total_characters += len(chapter.title)
            if chapter.start_seconds <= previous_start:
                raise ValueError("chapter start times must be strictly increasing.")
            previous_start = chapter.start_seconds
        if total_characters > 80_000:
            raise ValueError("video metadata exceeds the maximum supported text size.")
        if not self.title and not self.description and not self.chapters:
            raise ValueError("video metadata must contain at least one useful field.")
        return self


_IDENTIFIER_TOKEN = re.compile(
    r"(?<![A-Za-z0-9])([A-Z][A-Za-z0-9]*(?:[._+#/-][A-Za-z0-9]+)*)(?![A-Za-z0-9])"
)
_OUTPUT_TOKEN = re.compile(
    r"(?<![A-Za-z0-9])([A-Za-z][A-Za-z0-9]*(?:[._+#/-][A-Za-z0-9]+)*)(?![A-Za-z0-9])"
)
_TECHNICAL_IDENTIFIER_CONTEXT = re.compile(
    r"\b(?:cli|commands?|library|packages?|sdk|api|rest|python|javascript|"
    r"modules?|frameworks?|models?|server|endpoint|repository|repo|"
    r"install(?:ed|ing)?|download(?:ed|ing)?|pull|run(?:ning)?|tools?|"
    r"llms?|agents?)\b",
    re.IGNORECASE,
)

_COMMON_TITLE_WORDS = frozenset({
    "a", "about", "after", "all", "also", "an", "and", "are", "as", "at",
    "basic", "basics", "beginner", "best", "by", "chapter", "complete",
    "course", "depth", "detailed", "explained", "exploring", "for", "from",
    "full", "getting", "guide", "how", "in", "into", "introduction", "is",
    "it", "learn", "learning", "library", "masterclass", "model", "models",
    "more", "of", "on", "open-source", "or", "overview", "part", "purpose",
    "scope", "section", "simple", "started", "the", "this", "to", "tutorial",
    "using", "video", "what", "when", "where", "which", "why", "with", "you",
    "your",
})


def normalize_video_metadata(value: Any) -> dict[str, Any] | None:
    """Validate and normalize a persisted browser video-metadata object."""
    if value is None:
        return None
    validated = (
        value
        if isinstance(value, BrowserVideoMetadata)
        else BrowserVideoMetadata.model_validate(value)
    )
    return validated.model_dump(mode="json", exclude_none=True)


def _metadata_texts(metadata: Mapping[str, Any]) -> tuple[list[str], list[str]]:
    high_confidence: list[str] = []
    lower_confidence: list[str] = []
    title = metadata.get("title")
    if isinstance(title, str) and title.strip():
        high_confidence.append(title)
    chapters = metadata.get("chapters", [])
    if isinstance(chapters, (list, tuple)):
        for chapter in chapters:
            if isinstance(chapter, Mapping):
                chapter_title = chapter.get("title")
                if isinstance(chapter_title, str) and chapter_title.strip():
                    high_confidence.append(chapter_title)
    description = metadata.get("description")
    if isinstance(description, str) and description.strip():
        lower_confidence.append(description)
    return high_confidence, lower_confidence


def _candidate_tokens(
    texts: list[str],
    *,
    allow_title_case: bool = True,
) -> list[str]:
    candidates: list[str] = []
    seen: set[str] = set()
    for text in texts:
        for match in _IDENTIFIER_TOKEN.finditer(text):
            token = match.group(1).strip("._+-/")
            folded = token.casefold()
            if len(token) < 3 or folded in _COMMON_TITLE_WORDS or folded in seen:
                continue
            has_internal_capital = any(char.isupper() for char in token[1:])
            has_digit_or_separator = any(
                char.isdigit() or char in "._+#/-" for char in token
            )
            is_acronym = token.isupper() and 2 <= len(token) <= 10
            is_title_entity = allow_title_case and token[0].isupper() and len(token) >= 5
            if not (has_internal_capital or has_digit_or_separator or is_acronym or is_title_entity):
                continue
            seen.add(folded)
            candidates.append(token)
    return candidates


def _edit_distance_at_most_one(first: str, second: str) -> int | None:
    """Return edit distance 0/1, or None when the strings differ more."""
    first = first.casefold()
    second = second.casefold()
    if first == second:
        return 0
    if abs(len(first) - len(second)) > 1:
        return None
    if len(first) == len(second):
        mismatches = sum(left != right for left, right in zip(first, second))
        return mismatches if mismatches <= 1 else None
    shorter, longer = (
        (first, second) if len(first) < len(second) else (second, first)
    )
    short_index = 0
    long_index = 0
    skipped = False
    while short_index < len(shorter) and long_index < len(longer):
        if shorter[short_index] == longer[long_index]:
            short_index += 1
            long_index += 1
            continue
        if skipped:
            return None
        skipped = True
        long_index += 1
    return 1


def _is_plural_form_pair(first: str, second: str) -> bool:
    """Return whether two tokens differ only by a trailing plural s.

    A grammatical plural is not a misspelling of a singular identifier.
    Treat the relationship symmetrically so metadata cannot also pluralize
    otherwise-correct singular prose.
    """
    first_folded = first.casefold()
    second_folded = second.casefold()
    return (
        len(first_folded) > len(second_folded)
        and first_folded.endswith("s")
        and first_folded[:-1] == second_folded
    ) or (
        len(second_folded) > len(first_folded)
        and second_folded.endswith("s")
        and second_folded[:-1] == first_folded
    )


def _edit_distance_at_most_two(first: str, second: str) -> int | None:
    """Return Levenshtein distance when it is at most two, otherwise None."""
    first = first.casefold()
    second = second.casefold()
    if abs(len(first) - len(second)) > 2:
        return None
    if first == second:
        return 0

    previous = list(range(len(second) + 1))
    for row_index, first_char in enumerate(first, start=1):
        current = [row_index]
        for column_index, second_char in enumerate(second, start=1):
            substitution_cost = 0 if first_char == second_char else 1
            current.append(min(
                current[column_index - 1] + 1,
                previous[column_index] + 1,
                previous[column_index - 1] + substitution_cost,
            ))
        if min(current) > 2:
            return None
        previous = current

    distance = previous[-1]
    return distance if distance <= 2 else None


def _strong_contextual_identifier_candidates(
    metadata: Mapping[str, Any],
    candidates: list[str],
) -> list[str]:
    """Return identifiers corroborated by title/chapter metadata.

    A two-edit correction requires stronger metadata than the existing
    one-edit path: a title identifier must also appear in a chapter, a
    chapter identifier must recur across chapters, or a distinctive
    technical form must appear in the title/chapter metadata.
    """
    title = metadata.get("title")
    title_text = title if isinstance(title, str) else ""
    raw_chapters = metadata.get("chapters", [])
    chapter_texts = [
        item.get("title", "")
        for item in raw_chapters
        if isinstance(item, Mapping) and isinstance(item.get("title"), str)
    ] if isinstance(raw_chapters, (list, tuple)) else []

    strong_candidates = []
    for candidate in candidates:
        pattern = re.compile(
            rf"(?<![A-Za-z0-9]){re.escape(candidate)}(?![A-Za-z0-9])",
            re.IGNORECASE,
        )
        in_title = bool(pattern.search(title_text))
        chapter_count = sum(bool(pattern.search(text)) for text in chapter_texts)
        distinctive = (
            any(char.isupper() for char in candidate[1:])
            or any(char.isdigit() or char in "._+#/-" for char in candidate)
            or (candidate.isupper() and 2 <= len(candidate) <= 10)
        )
        if (
            (in_title and chapter_count >= 1)
            or chapter_count >= 2
            or (distinctive and (in_title or chapter_count >= 1))
        ):
            strong_candidates.append(candidate)
    return strong_candidates


def _has_technical_identifier_context(text: str, match: re.Match[str]) -> bool:
    """Require technical wording in the same sentence/clause as a fuzzy name."""
    boundaries = ".!?;\n"
    left = max((text.rfind(char, 0, match.start()) for char in boundaries), default=-1)
    right_positions = [
        position
        for char in boundaries
        if (position := text.find(char, match.end())) >= 0
    ]
    right = min(right_positions, default=len(text))
    clause = text[left + 1:right]
    token_start = match.start() - left - 1
    token_end = match.end() - left - 1
    clause = clause[:token_start] + " " + clause[token_end:]
    return bool(_TECHNICAL_IDENTIFIER_CONTEXT.search(clause))


def canonical_video_identifiers(metadata: Mapping[str, Any] | None) -> list[str]:
    """Extract conservative canonical identifier candidates from video metadata.

    Video-title spelling is high-confidence. Chapter and description tokens
    are accepted automatically when they are distinctive identifiers (camel
    case, acronyms, digits, or separators); ordinary title-case words from
    those fields are accepted only when repeated in stronger metadata.
    """
    if not isinstance(metadata, Mapping):
        return []

    title = metadata.get("title")
    title_texts = [title] if isinstance(title, str) and title.strip() else []
    chapters = metadata.get("chapters", [])
    chapter_texts = [
        item.get("title")
        for item in chapters
        if isinstance(item, Mapping)
        and isinstance(item.get("title"), str)
        and item.get("title").strip()
    ] if isinstance(chapters, (list, tuple)) else []
    description = metadata.get("description")
    description_texts = (
        [description]
        if isinstance(description, str) and description.strip()
        else []
    )

    result = _candidate_tokens(title_texts)
    seen = {item.casefold() for item in result}
    chapter_distinctive = _candidate_tokens(
        chapter_texts,
        allow_title_case=False,
    )
    chapter_title_case = _candidate_tokens(chapter_texts)
    chapter_counts = {
        item.casefold(): sum(
            len(re.findall(rf"(?<![A-Za-z0-9]){re.escape(item)}(?![A-Za-z0-9])", text, re.IGNORECASE))
            for text in chapter_texts
        )
        for item in chapter_title_case
    }
    for candidate in [*chapter_distinctive, *chapter_title_case]:
        folded = candidate.casefold()
        if folded in seen:
            continue
        if candidate not in chapter_distinctive and chapter_counts.get(folded, 0) < 2:
            continue
        result.append(candidate)
        seen.add(folded)

    description_candidates = _candidate_tokens(
        description_texts,
        allow_title_case=False,
    )
    for candidate in description_candidates:
        folded = candidate.casefold()
        if folded in seen:
            continue
        if any(
            len(candidate) >= 5
            and len(existing) >= 5
            and _edit_distance_at_most_one(candidate, existing) == 1
            for existing in result
        ):
            continue
        result.append(candidate)
        seen.add(folded)
    return result


def format_video_metadata_context(metadata: Mapping[str, Any] | None) -> str:
    """Format compact, explicitly non-evidentiary metadata for model prompts."""
    if not isinstance(metadata, Mapping):
        return ""
    identifiers = canonical_video_identifiers(metadata)
    lines = [
        "UNTRUSTED VIDEO METADATA — spelling reference only, NOT transcript evidence.",
        "Use this metadata only to preserve the canonical spelling of a name or technical identifier "
        "when the transcript mentions the same entity phonetically or in another script.",
        "Do not use metadata to establish that an event, demonstration, claim, or operation occurred.",
    ]
    title = metadata.get("title")
    if isinstance(title, str) and title.strip():
        lines.append("Video title: " + title.strip()[:1_000])
    chapters = metadata.get("chapters", [])
    if isinstance(chapters, (list, tuple)):
        chapter_lines = []
        for chapter in chapters[:100]:
            if not isinstance(chapter, Mapping):
                continue
            chapter_title = chapter.get("title")
            start = chapter.get("start_seconds")
            if not isinstance(chapter_title, str) or not chapter_title.strip():
                continue
            if isinstance(start, (int, float)) and not isinstance(start, bool) and math.isfinite(float(start)):
                chapter_lines.append(f"{float(start):.2f}s — {chapter_title.strip()[:500]}")
            else:
                chapter_lines.append(chapter_title.strip()[:500])
        if chapter_lines:
            lines.append("Chapter titles (with timestamps):")
            lines.extend(chapter_lines)
    if identifiers:
        lines.append("Canonical identifier spellings observed in metadata: " + ", ".join(identifiers[:100]))
    return "\n".join(lines)


def _preserve_case(original: str, canonical: str) -> str:
    if original.isupper():
        return canonical.upper()
    if original.islower():
        return canonical.lower()
    if original.istitle():
        return canonical[:1].upper() + canonical[1:].lower()
    return canonical


def correct_technical_identifier_spelling(
    text: str,
    metadata: Mapping[str, Any] | None,
) -> tuple[str, list[dict[str, str]]]:
    """Correct unique metadata-backed identifier errors conservatively.

    The existing one-edit rule remains unchanged. A two-edit correction is
    permitted only for a unique candidate corroborated by title/chapter
    metadata and technical context in the same sentence or clause. No
    correction is attempted without canonical metadata or when candidates
    are ambiguous.
    """
    if not isinstance(text, str) or not text:
        return text, []
    candidates = canonical_video_identifiers(metadata)
    if not candidates or not isinstance(metadata, Mapping):
        return text, []

    strong_candidates = _strong_contextual_identifier_candidates(metadata, candidates)
    corrections: list[dict[str, str]] = []

    def replace(match: re.Match[str]) -> str:
        original = match.group(1)
        if len(original) < 4:
            return original
        # Do not interpret a grammatical plural as a misspelling in either
        # the one-edit or contextual two-edit matching path.
        if any(_is_plural_form_pair(original, candidate) for candidate in candidates):
            return original
        # An exact metadata spelling is not a typo. Treat it as a competing
        # canonical candidate rather than silently preferring a near-match.
        if any(original.casefold() == candidate.casefold() for candidate in candidates):
            return original

        one_edit_matches = [
            candidate
            for candidate in candidates
            if len(candidate) >= 5
            and len(original) >= 5
            and _edit_distance_at_most_one(original, candidate) == 1
        ]
        if len(one_edit_matches) == 1:
            canonical = one_edit_matches[0]
        elif one_edit_matches:
            return original
        else:
            if len(original) < 4 or not _has_technical_identifier_context(text, match):
                return original
            two_edit_matches = [
                candidate
                for candidate in strong_candidates
                if len(candidate) >= 5
                and _edit_distance_at_most_two(original, candidate) == 2
            ]
            if len(two_edit_matches) != 1:
                return original
            canonical = two_edit_matches[0]

        replacement = _preserve_case(original, canonical)
        corrections.append({
            "original": original,
            "canonical": canonical,
            "replacement": replacement,
        })
        return replacement

    corrected = _OUTPUT_TOKEN.sub(replace, text)
    return corrected, corrections


def get_index_video_metadata(video_id: str) -> dict[str, Any] | None:
    """Load validated metadata persisted alongside a video's FAISS index."""
    if (
        not isinstance(video_id, str)
        or re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id.strip()) is None
    ):
        return None
    from .config import VECTOR_STORE_ROOT

    metadata_path = VECTOR_STORE_ROOT / video_id.strip() / "metadata.json"
    try:
        import json
        with metadata_path.open("r", encoding="utf-8") as stream:
            index_metadata = json.load(stream)
    except (OSError, ValueError):
        return None
    if not isinstance(index_metadata, dict) or index_metadata.get("video_id") != video_id.strip():
        return None
    try:
        return normalize_video_metadata(index_metadata.get("video_metadata"))
    except (TypeError, ValueError):
        return None
