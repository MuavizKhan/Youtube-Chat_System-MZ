"""
indexing.py

Offline indexing pipeline for YouTube videos.

Pipeline:

YouTube URL / Video ID
        ↓
Transcript
        ↓
LangChain Documents
        ↓
Timestamp-aware chunks
        ↓
Hugging Face embeddings
        ↓
FAISS vector store
        ↓
Local persistence
"""

import errno
import hashlib
import json
import math
import re
import shutil
import threading
import time
import uuid
from typing import Optional

from youtube_transcript_api._errors import IpBlocked, RequestBlocked
from youtube_transcript_api import (
    InvalidVideoId,
    NoTranscriptFound,
    TranscriptsDisabled,
    VideoUnavailable,
    YouTubeTranscriptApi,
)

from enum import Enum

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .browser_transcripts import load_browser_transcript
from .video_metadata import normalize_video_metadata

from .config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    EMBEDDING_MODEL,
    PREFERRED_LANGUAGES,
    VECTOR_STORE_ROOT,
)

from .retrieval import (
    create_embedding_model,
    load_vector_store,
)


class TranscriptAcquisitionError(RuntimeError):
    """A known transcript-access failure with a safe public explanation."""

    def __init__(self, code: str, public_message: str) -> None:
        self.code = code
        self.public_message = public_message
        super().__init__(public_message)


def _fingerprint_transcript(transcript) -> str:
    """Hash transcript identity and ordered caption content deterministically."""
    digest = hashlib.sha256()
    identity = {
        "video_id": str(getattr(transcript, "video_id", "")),
        "language": str(getattr(transcript, "language", "")),
        "language_code": str(getattr(transcript, "language_code", "")),
        "is_generated": bool(getattr(transcript, "is_generated", False)),
    }
    digest.update(
        json.dumps(identity, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )
    digest.update(b"\n")
    for snippet in transcript.snippets:
        segment = {
            "text": str(snippet.text),
            "start": float(snippet.start),
            "duration": float(snippet.duration),
        }
        digest.update(
            json.dumps(segment, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        )
        digest.update(b"\n")
    return digest.hexdigest()


# ============================================================
# 1. GET YOUTUBE TRANSCRIPT
# ============================================================

def normalize_transcript_languages(
    languages: Optional[list[str]] = None,
) -> list[str]:
    """Normalize an ordered list of supported transcript language codes."""
    if languages is None:
        return list(PREFERRED_LANGUAGES)

    if isinstance(languages, str) or not isinstance(languages, (list, tuple)):
        raise ValueError(
            "Transcript languages must be a non-empty list of language codes."
        )

    if not languages:
        raise ValueError(
            "At least one transcript language code must be supplied."
        )

    supported = {
        code.strip().casefold()
        for code in PREFERRED_LANGUAGES
        if isinstance(code, str) and code.strip()
    }
    normalized = []

    for language in languages:
        if not isinstance(language, str) or not language.strip():
            raise ValueError(
                "Transcript language codes must be non-empty strings."
            )

        code = language.strip().casefold()
        if code not in supported:
            raise ValueError(
                f"Unsupported transcript language code: {language!r}. "
                f"Supported codes: {', '.join(PREFERRED_LANGUAGES)}."
            )

        if code not in normalized:
            normalized.append(code)

    return normalized


def get_transcript(
    video_id: str,
    languages: Optional[list[str]] = None,
):
    """
    Fetch a YouTube transcript.

    Parameters
    ----------
    video_id:
        YouTube video ID only.

    languages:
        Preferred transcript languages in priority order.
    """

    if not video_id or not video_id.strip():

        raise ValueError(
            "video_id cannot be empty."
        )


    video_id = video_id.strip()


    languages = normalize_transcript_languages(languages)

    # Prefer the caption track captured by the active YouTube browser tab.
    # This avoids depending on the backend's public IP for YouTube timed-text.
    browser_transcript = load_browser_transcript(video_id)
    if browser_transcript is not None:
        return browser_transcript

    api = YouTubeTranscriptApi()


    try:

        return api.fetch(
            video_id,
            languages=languages,
        )


    except (IpBlocked, RequestBlocked) as error:
        raise TranscriptAcquisitionError(
            "YOUTUBE_IP_BLOCKED",
            "YouTube blocked transcript requests from the backend IP. Keep the video open in YouTube and reload the extension so it can capture the player caption track in your browser.",
        ) from error

    except TranscriptsDisabled as error:
        raise TranscriptAcquisitionError(
            "TRANSCRIPTS_DISABLED",
            "Captions are disabled for this video. Try a video with captions enabled.",
        ) from error

    except NoTranscriptFound as error:
        requested_languages = ", ".join(languages)
        raise TranscriptAcquisitionError(
            "NO_SUPPORTED_TRANSCRIPT",
            "No captions were found in the requested language(s): "
            f"{requested_languages}. Choose a video with captions in one of those languages.",
        ) from error

    except VideoUnavailable as error:
        raise TranscriptAcquisitionError(
            "VIDEO_UNAVAILABLE",
            "YouTube reports that this video is unavailable or inaccessible to the transcript service.",
        ) from error

    except InvalidVideoId as error:
        raise TranscriptAcquisitionError(
            "INVALID_VIDEO_ID",
            "The transcript service rejected this video reference. Check that it is a valid YouTube video.",
        ) from error


# ============================================================
# 2. TRANSCRIPT → LANGCHAIN DOCUMENTS
# ============================================================

def transcript_to_documents(
    transcript,
) -> list[Document]:
    """
    Convert each transcript snippet into a LangChain
    Document while preserving timestamp metadata.
    """

    documents = []
    transcript_source = getattr(transcript, "source", "youtube_transcript_api")
    transcript_fingerprint = (
        getattr(transcript, "fingerprint", None)
        or _fingerprint_transcript(transcript)
    )
    transcript_acquisition_method = getattr(transcript, "acquisition_method", None)

    for segment_id, snippet in enumerate(transcript.snippets):

        text = snippet.text.strip()


        if not text:
            continue


        document = Document(

            page_content=text,

            metadata={

                "video_id":
                    transcript.video_id,

                "start":
                    float(
                        snippet.start
                    ),

                "duration":
                    float(
                        snippet.duration
                    ),

                "language":
                    transcript.language,

                "language_code":
                    transcript.language_code,

                "is_generated":
                    transcript.is_generated,

                "source":
                    getattr(transcript, "source", "youtube_transcript"),

                "transcript_source":
                    transcript_source,

                "transcript_fingerprint":
                    transcript_fingerprint,

                "transcript_acquisition_method":
                    transcript_acquisition_method,

                "segment_id":
                    segment_id,

                "video_metadata": (
                    getattr(transcript, "video_metadata", None)
                    if not documents
                    else None
                ),

            },
        )


        documents.append(
            document
        )


    if not documents:

        raise ValueError(
            "Transcript was returned, but no usable "
            "transcript snippets were found."
        )


    return documents


# ============================================================
# 3. BUILD TRANSCRIPT TIMELINE
# ============================================================

def build_transcript_timeline(
    documents: list[Document],
):
    """
    Combine snippets into one continuous transcript and
    record character ranges for timestamp mapping.
    """

    if not documents:

        raise ValueError(
            "No documents supplied."
        )


    pieces = []

    snippet_spans = []

    current_position = 0


    for document in documents:

        text = document.page_content.strip()


        if not text:
            continue


        if pieces:

            pieces.append(" ")

            current_position += 1


        char_start = current_position


        pieces.append(
            text
        )


        current_position += len(
            text
        )


        char_end = current_position


        snippet_start = float(
            document.metadata["start"]
        )


        snippet_duration = float(
            document.metadata["duration"]
        )


        snippet_end = (
            snippet_start
            + snippet_duration
        )


        snippet_spans.append(
            {
                "char_start": char_start,
                "char_end": char_end,
                "segment_id": document.metadata.get("segment_id", len(snippet_spans)),
                "text": text,
                "start": snippet_start,
                "end": snippet_end,
            }
        )


    full_text = "".join(
        pieces
    )


    if not full_text:

        raise ValueError(
            "The transcript produced an empty text body."
        )


    return (
        full_text,
        snippet_spans,
    )


# ============================================================
# 4. MAP CHUNK RANGE TO TIMESTAMPS
# ============================================================

def get_timestamp_for_range(
    char_start: int,
    char_end: int,
    snippet_spans: list[dict],
):
    """
    Find transcript snippets overlapping a chunk range.

    Start = earliest overlapping snippet.
    End   = latest overlapping snippet.
    """

    overlapping_spans = []


    for span in snippet_spans:

        if (

            span["char_end"] > char_start

            and

            span["char_start"] < char_end

        ):

            overlapping_spans.append(
                span
            )


    if not overlapping_spans:

        nearest_span = min(

            snippet_spans,

            key=lambda span:
                abs(
                    span["char_start"]
                    - char_start
                ),
        )


        return (
            nearest_span["start"],
            nearest_span["end"],
        )


    start_time = min(
        span["start"]
        for span in overlapping_spans
    )


    end_time = max(
        span["end"]
        for span in overlapping_spans
    )


    return (
        start_time,
        end_time,
    )


# ============================================================
# 5. LOCATE CHUNK POSITIONS
# ============================================================

def locate_chunk_positions(
    full_text: str,
    chunks: list[str],
):
    """
    Locate each generated chunk in the original transcript.

    Returns:
        list[(start_character, end_character)]
    """

    positions = []

    previous_start = 0
    previous_chunk_length = 0


    for index, chunk in enumerate(
        chunks
    ):

        chunk_text = chunk.strip()


        if not chunk_text:

            positions.append(
                (
                    previous_start,
                    previous_start,
                )
            )

            continue


        if index == 0:

            search_start = 0

        else:

            estimated_start = (

                previous_start
                + previous_chunk_length
                - CHUNK_OVERLAP

            )


            search_start = max(

                previous_start,

                estimated_start - 100,
            )


        found_position = full_text.find(

            chunk_text,

            search_start,
        )


        if found_position == -1:

            found_position = full_text.find(

                chunk_text,

                previous_start,
            )


        if found_position == -1:

            raise RuntimeError(
                f"Could not locate chunk {index} "
                "inside the original transcript."
            )


        chunk_start = found_position

        chunk_end = (
            chunk_start
            + len(chunk_text)
        )


        positions.append(
            (
                chunk_start,
                chunk_end,
            )
        )


        previous_start = chunk_start

        previous_chunk_length = len(
            chunk_text
        )


    return positions


# ============================================================
# 6. CREATE TIMESTAMP-AWARE CHUNKS
# ============================================================

def split_into_timestamped_chunks(
    documents: list[Document],
) -> list[Document]:
    """
    Split the transcript into chunks while preserving
    approximate video timestamps.
    """

    full_text, snippet_spans = (
        build_transcript_timeline(
            documents
        )
    )


    splitter = (
        RecursiveCharacterTextSplitter(

            chunk_size=CHUNK_SIZE,

            chunk_overlap=CHUNK_OVERLAP,

            separators=[
                "\n\n",
                "\n",
                ". ",
                "? ",
                "! ",
                ", ",
                " ",
                "",
            ],

            length_function=len,

            is_separator_regex=False,
        )
    )


    raw_chunks = splitter.split_text(
        full_text
    )


    if not raw_chunks:

        raise ValueError(
            "Text splitter produced no chunks."
        )


    chunk_positions = (
        locate_chunk_positions(
            full_text,
            raw_chunks,
        )
    )


    first_document = documents[0]

    chunk_documents = []


    for index, (
        chunk_text,
        (char_start, char_end),
    ) in enumerate(

        zip(
            raw_chunks,
            chunk_positions,
        )
    ):

        start_time, end_time = (
            get_timestamp_for_range(

                char_start,
                char_end,
                snippet_spans,
            )
        )


        transcript_segments = [
            {
                "segment_id": span["segment_id"],
                "start": span["start"],
                "end": span["end"],
                "text": span["text"],
            }
            for span in snippet_spans
            if (
                span["char_end"] > char_start
                and span["char_start"] < char_end
            )
        ]

        metadata = {

            "video_id":
                first_document.metadata[
                    "video_id"
                ],

            "language":
                first_document.metadata[
                    "language"
                ],

            "language_code":
                first_document.metadata[
                    "language_code"
                ],

            "is_generated":
                first_document.metadata[
                    "is_generated"
                ],

            "start":
                float(start_time),

            "end":
                float(end_time),

            "duration":
                max(
                    0.0,
                    float(end_time)
                    - float(start_time),
                ),

            "chunk_id":
                index,

            "chunk_length":
                len(chunk_text),

            "transcript_segments":
                transcript_segments,

            "source":
                first_document.metadata.get("source", "youtube_transcript"),

            "transcript_source":
                first_document.metadata.get("transcript_source", "youtube_transcript_api"),

            "transcript_fingerprint":
                first_document.metadata.get("transcript_fingerprint"),

            "transcript_acquisition_method":
                first_document.metadata.get("transcript_acquisition_method"),

            "video_metadata":
                first_document.metadata.get("video_metadata"),
        }


        chunk_documents.append(

            Document(

                page_content=chunk_text,

                metadata=metadata,
            )
        )


    return chunk_documents


# ============================================================
# 7. CREATE FAISS VECTOR STORE
# ============================================================

def create_vector_store(
    chunks: list[Document],
):
    """
    Embed chunks and create the FAISS index.
    """

    if not chunks:

        raise ValueError(
            "Cannot create FAISS vector store because "
            "no chunks were produced."
        )


    embeddings = (
        create_embedding_model()
    )


    return FAISS.from_documents(

        chunks,

        embeddings,
    )


class IndexAction(str, Enum):
    CREATE = "create"
    REUSE = "reuse"
    REBUILD = "rebuild"


# ============================================================
# 8. BUILD INDEX METADATA
# ============================================================

class IndexState(str, Enum):
    """
    Lifecycle state of a persisted video vector store.
    """

    MISSING = "missing"
    VALID = "valid"
    INVALID = "invalid"
    STALE = "stale"

INDEX_METADATA_VERSION = 1
TRANSCRIPT_SEGMENT_SCHEMA_VERSION = 1


def get_index_action(state: IndexState) -> IndexAction:
    """
    Determine the lifecycle action for an index state.

    This function only decides what should happen.
    It does not create, reuse, delete, or rebuild an index.
    """

    if state is IndexState.MISSING:
        return IndexAction.CREATE

    if state is IndexState.VALID:
        return IndexAction.REUSE

    if state in (IndexState.INVALID, IndexState.STALE):
        return IndexAction.REBUILD

    raise ValueError(f"Unsupported index state: {state}")


def build_index_metadata(
    chunks: list[Document],
    requested_languages: Optional[list[str]] = None,
) -> dict:
    """
    Build metadata describing the configuration and source
    information used to create a FAISS index.

    Metadata is derived from the actual indexed chunks so that
    persisted index information cannot silently disagree with
    the index contents.
    """

    if not chunks:
        raise ValueError(
            "Cannot build index metadata because no chunks were produced."
        )

    first_chunk = chunks[0]
    metadata = first_chunk.metadata

    required_metadata = {
        "video_id",
        "language",
        "language_code",
        "is_generated",
    }

    missing_metadata = required_metadata - metadata.keys()

    if missing_metadata:
        missing = ", ".join(sorted(missing_metadata))

        raise ValueError(
            "Cannot build index metadata because required chunk "
            f"metadata is missing: {missing}"
        )

    video_ids = {
        chunk.metadata.get("video_id")
        for chunk in chunks
    }

    if len(video_ids) != 1:
        raise ValueError(
            "Cannot build index metadata because chunks contain "
            "multiple video IDs."
        )

    for chunk in chunks:
        segments = chunk.metadata.get("transcript_segments")
        if not isinstance(segments, list) or not segments:
            raise ValueError(
                "Cannot build index metadata because a chunk is missing "
                "transcript segment metadata."
            )

        for segment in segments:
            if not isinstance(segment, dict):
                raise ValueError(
                    "Cannot build index metadata because transcript segment "
                    "records must be objects."
                )
            segment_id = segment.get("segment_id")
            start = segment.get("start")
            end = segment.get("end")
            text = segment.get("text")
            if (
                type(segment_id) is not int
                or segment_id < 0
                or isinstance(start, bool)
                or not isinstance(start, (int, float))
                or not math.isfinite(float(start))
                or isinstance(end, bool)
                or not isinstance(end, (int, float))
                or not math.isfinite(float(end))
                or float(start) < 0
                or float(end) < float(start)
                or not isinstance(text, str)
                or not text.strip()
            ):
                raise ValueError(
                    "Cannot build index metadata because transcript segment "
                    "records must have a non-negative integer ID, valid times, "
                    "and non-empty text."
                )

    # Overlapping text chunks intentionally repeat caption segments. Count and
    # summarize unique caption records so diagnostics describe the source
    # transcript rather than the number of chunk appearances.
    unique_segments: dict[int, dict] = {}
    for chunk in chunks:
        for segment in chunk.metadata["transcript_segments"]:
            segment_id = segment["segment_id"]
            existing = unique_segments.get(segment_id)
            if existing is not None and existing != segment:
                raise ValueError(
                    "Cannot build index metadata because duplicate transcript "
                    "segment IDs contain conflicting records."
                )
            unique_segments[segment_id] = segment

    ordered_segments = [
        unique_segments[key]
        for key in sorted(unique_segments)
    ]
    timeline_start = min(float(segment["start"]) for segment in ordered_segments)
    timeline_end = max(float(segment["end"]) for segment in ordered_segments)
    transcript_character_count = sum(
        len(segment["text"])
        for segment in ordered_segments
    )

    metadata_result = {
        "metadata_version": INDEX_METADATA_VERSION,
        "transcript_segment_schema_version": TRANSCRIPT_SEGMENT_SCHEMA_VERSION,
        "video_id": metadata["video_id"],
        "embedding_model": EMBEDDING_MODEL,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "chunk_count": len(chunks),
        "transcript_language": metadata["language"],
        "transcript_language_code": metadata["language_code"],
        "transcript_generated": bool(
            metadata["is_generated"]
        ),
        "transcript_segment_count": len(ordered_segments),
        "transcript_character_count": transcript_character_count,
        "transcript_timeline_start_seconds": timeline_start,
        "transcript_timeline_end_seconds": timeline_end,
        "transcript_timeline_span_seconds": max(0.0, timeline_end - timeline_start),
        "requested_languages": normalize_transcript_languages(
            requested_languages
        ),
    }

    video_metadata = normalize_video_metadata(metadata.get("video_metadata"))
    if video_metadata is not None:
        metadata_result["video_metadata"] = video_metadata

    transcript_sources = {
        chunk.metadata.get("transcript_source")
        for chunk in chunks
    }
    transcript_fingerprints = {
        chunk.metadata.get("transcript_fingerprint")
        for chunk in chunks
    }
    has_provenance = any(
        value is not None
        for value in transcript_sources | transcript_fingerprints
    )
    if has_provenance:
        if (
            len(transcript_sources) != 1
            or len(transcript_fingerprints) != 1
            or None in transcript_sources
            or None in transcript_fingerprints
        ):
            raise ValueError(
                "Cannot build index metadata because transcript provenance "
                "must be consistent across all chunks."
            )
        transcript_source = next(iter(transcript_sources))
        transcript_fingerprint = next(iter(transcript_fingerprints))
        if transcript_source not in {
            "youtube_browser_captions",
            "youtube_transcript_api",
        }:
            raise ValueError("Cannot build index metadata because transcript source is unsupported.")
        if (
            not isinstance(transcript_fingerprint, str)
            or re.fullmatch(r"[0-9a-f]{64}", transcript_fingerprint) is None
        ):
            raise ValueError("Cannot build index metadata because the transcript fingerprint is invalid.")
        metadata_result["transcript_source"] = transcript_source
        metadata_result["transcript_fingerprint"] = transcript_fingerprint

    acquisition_methods = {
        chunk.metadata.get("transcript_acquisition_method")
        for chunk in chunks
    }
    has_acquisition_method = any(
        value is not None for value in acquisition_methods
    )
    if has_acquisition_method:
        if len(acquisition_methods) != 1 or None in acquisition_methods:
            raise ValueError(
                "Cannot build index metadata because transcript acquisition "
                "method must be consistent across all chunks."
            )
        acquisition_method = next(iter(acquisition_methods))
        if (
            acquisition_method not in {
                "youtube_player_timedtext",
                "youtube_transcript_panel",
            }
            or metadata_result.get("transcript_source") != "youtube_browser_captions"
        ):
            raise ValueError(
                "Cannot build index metadata because transcript acquisition "
                "method is unsupported for the recorded transcript source."
            )
        metadata_result["transcript_acquisition_method"] = acquisition_method

    return metadata_result

# private validation helper
def _validate_vector_store_contents(
    video_id: str,
    video_store_path,
) -> tuple[bool, bool]:
    """
    Validate the persisted files and metadata for one video's
    vector store.

    Returns:
        (is_valid, is_stale)

    is_valid:
        True when the persisted structure and metadata are valid.

    is_stale:
        True when the persisted index is valid but was created
        using a different indexing configuration.
    """

    required_files = (
        "index.faiss",
        "index.pkl",
        "metadata.json",
    )

    for filename in required_files:
        file_path = video_store_path / filename

        if not file_path.is_file():
            return False, False

    metadata_path = video_store_path / "metadata.json"

    try:
        with metadata_path.open(
            "r",
            encoding="utf-8",
        ) as metadata_file:
            metadata = json.load(metadata_file)

    except (
        OSError,
        json.JSONDecodeError,
    ):
        return False, False

    if not isinstance(metadata, dict):
        return False, False

    if "video_metadata" in metadata:
        try:
            normalized_video_metadata = normalize_video_metadata(
                metadata["video_metadata"]
            )
        except (TypeError, ValueError):
            return False, False
        if normalized_video_metadata != metadata["video_metadata"]:
            return False, False

    required_metadata = {
        "metadata_version",
        "video_id",
        "embedding_model",
        "chunk_size",
        "chunk_overlap",
        "chunk_count",
        "transcript_language",
        "transcript_language_code",
        "transcript_generated",
    }

    if not required_metadata.issubset(metadata.keys()):
        return False, False

    if type(metadata["metadata_version"]) is not int:
        return False, False

    if type(metadata["chunk_size"]) is not int:
        return False, False

    if type(metadata["chunk_overlap"]) is not int:
        return False, False

    if type(metadata["chunk_count"]) is not int:
        return False, False

    if type(metadata["transcript_generated"]) is not bool:
        return False, False

    if metadata["metadata_version"] != INDEX_METADATA_VERSION:
        return False, False

    # Transcript statistics are additive. Legacy indexes without these fields
    # remain valid; a partially written or malformed statistics block is not.
    transcript_stat_fields = {
        "transcript_segment_count",
        "transcript_character_count",
        "transcript_timeline_start_seconds",
        "transcript_timeline_end_seconds",
        "transcript_timeline_span_seconds",
    }
    present_transcript_stat_fields = transcript_stat_fields & metadata.keys()
    if present_transcript_stat_fields:
        if present_transcript_stat_fields != transcript_stat_fields:
            return False, False
        if (
            type(metadata["transcript_segment_count"]) is not int
            or metadata["transcript_segment_count"] <= 0
            or type(metadata["transcript_character_count"]) is not int
            or metadata["transcript_character_count"] <= 0
        ):
            return False, False
        timeline_values = (
            metadata["transcript_timeline_start_seconds"],
            metadata["transcript_timeline_end_seconds"],
            metadata["transcript_timeline_span_seconds"],
        )
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or float(value) < 0
            for value in timeline_values
        ):
            return False, False
        if (
            metadata["transcript_timeline_end_seconds"]
            < metadata["transcript_timeline_start_seconds"]
            or not math.isclose(
                float(metadata["transcript_timeline_span_seconds"]),
                float(metadata["transcript_timeline_end_seconds"])
                - float(metadata["transcript_timeline_start_seconds"]),
                rel_tol=1e-9,
                abs_tol=1e-6,
            )
        ):
            return False, False

    provenance_fields = {"transcript_source", "transcript_fingerprint"}
    present_provenance_fields = provenance_fields & metadata.keys()
    if present_provenance_fields:
        if present_provenance_fields != provenance_fields:
            return False, False
        if metadata["transcript_source"] not in {
            "youtube_browser_captions",
            "youtube_transcript_api",
        }:
            return False, False
        if (
            not isinstance(metadata["transcript_fingerprint"], str)
            or re.fullmatch(r"[0-9a-f]{64}", metadata["transcript_fingerprint"]) is None
        ):
            return False, False

    acquisition_method = metadata.get("transcript_acquisition_method")
    if acquisition_method is not None and (
        acquisition_method not in {
            "youtube_player_timedtext",
            "youtube_transcript_panel",
        }
        or metadata.get("transcript_source") != "youtube_browser_captions"
    ):
        return False, False

    # Additive field: legacy indexes without this key remain loadable, but
    # explicit language-selection requests will rebuild them because their
    # original preference order is unknown.
    if "requested_languages" in metadata:
        try:
            requested_languages = normalize_transcript_languages(
                metadata["requested_languages"]
            )
        except (TypeError, ValueError):
            return False, False

        if requested_languages != metadata["requested_languages"]:
            return False, False

    if metadata["video_id"] != video_id:
        return False, False

    if metadata["chunk_count"] <= 0:
        return False, False

    if (
        not isinstance(
            metadata["transcript_language"],
            str,
        )
        or not metadata["transcript_language"].strip()
    ):
        return False, False

    if (
        not isinstance(
            metadata["transcript_language_code"],
            str,
        )
        or not metadata["transcript_language_code"].strip()
    ):
        return False, False

    is_stale = (
        metadata["embedding_model"] != EMBEDDING_MODEL
        or metadata["chunk_size"] != CHUNK_SIZE
        or metadata["chunk_overlap"] != CHUNK_OVERLAP
        or metadata.get("transcript_segment_schema_version")
        != TRANSCRIPT_SEGMENT_SCHEMA_VERSION
    )

    return True, is_stale


def get_index_transcript_provenance(
    video_id: str,
) -> dict[str, str] | None:
    """Read the acquisition source and content fingerprint of a persisted index."""
    if not video_id or not video_id.strip():
        return None

    metadata_path = VECTOR_STORE_ROOT / video_id.strip() / "metadata.json"
    try:
        with metadata_path.open("r", encoding="utf-8") as metadata_file:
            metadata = json.load(metadata_file)
    except (OSError, json.JSONDecodeError):
        return None

    if not isinstance(metadata, dict):
        return None

    source = metadata.get("transcript_source")
    fingerprint = metadata.get("transcript_fingerprint")
    if (
        source not in {"youtube_browser_captions", "youtube_transcript_api"}
        or not isinstance(fingerprint, str)
        or re.fullmatch(r"[0-9a-f]{64}", fingerprint) is None
    ):
        return None

    return {"source": source, "fingerprint": fingerprint}


def get_index_language_preferences(
    video_id: str,
) -> list[str] | None:
    """Read the language preference order recorded for a persisted index."""
    if not video_id or not video_id.strip():
        return None

    metadata_path = VECTOR_STORE_ROOT / video_id.strip() / "metadata.json"
    try:
        with metadata_path.open("r", encoding="utf-8") as metadata_file:
            metadata = json.load(metadata_file)
    except (OSError, json.JSONDecodeError):
        return None

    if not isinstance(metadata, dict):
        return None

    requested_languages = metadata.get("requested_languages")
    if not isinstance(requested_languages, list):
        return None

    try:
        normalized = normalize_transcript_languages(requested_languages)
    except (TypeError, ValueError):
        return None

    return normalized if normalized == requested_languages else None


def index_matches_requested_languages(
    video_id: str,
    languages: Optional[list[str]],
) -> bool:
    """Whether an index matches an explicitly requested language priority."""
    if languages is None:
        # Omitted languages mean "reuse any valid indexed transcript".
        return True

    requested = normalize_transcript_languages(languages)
    return get_index_language_preferences(video_id) == requested


# state resolver
def get_index_state(
    video_id: str,
) -> IndexState:
    """
    Determine the lifecycle state of one video's persisted
    vector store.
    """

    if not video_id or not video_id.strip():
        return IndexState.MISSING

    video_store_path = (
        VECTOR_STORE_ROOT
        / video_id
    )

    if not video_store_path.is_dir():
        return IndexState.MISSING

    is_valid, is_stale = (
        _validate_vector_store_contents(
            video_id,
            video_store_path,
        )
    )

    if not is_valid:
        return IndexState.INVALID

    if is_stale:
        return IndexState.STALE

    return IndexState.VALID


# VALIDATE VECTOR STORE
def validate_vector_store(
    video_id: str,
) -> bool:
    """
    Validate the persisted structure and metadata of one video's
    FAISS vector store.

    Configuration drift is considered invalid by this function.
    """

    if not video_id or not video_id.strip():
        return False

    video_store_path = (
        VECTOR_STORE_ROOT
        / video_id
    )

    if not video_store_path.is_dir():
        return False

    is_valid, is_stale = (
        _validate_vector_store_contents(
            video_id,
            video_store_path,
        )
    )

    if not is_valid:
        return False

    if is_stale:
        return False

    return True


# ============================================================
# 9. SAVE VECTOR STORE
# ============================================================

_DIRECTORY_RENAME_MAX_ATTEMPTS = 6
_DIRECTORY_RENAME_INITIAL_DELAY_SECONDS = 0.1
_DIRECTORY_RENAME_MAX_DELAY_SECONDS = 1.6
_RETRYABLE_DIRECTORY_RENAME_WINERRORS = {5, 32, 33}


def _rename_directory_with_retry(source, destination) -> None:
    """Publish or restore a directory despite brief Windows file-system locks.

    Windows sync clients and real-time scanners can briefly deny a directory
    rename after files have just been written. Retry only permission/access
    errors, with a bounded delay. All other errors remain fail-fast.
    """
    for attempt in range(_DIRECTORY_RENAME_MAX_ATTEMPTS):
        try:
            source.rename(destination)
            return
        except PermissionError as error:
            winerror = getattr(error, "winerror", None)
            retryable = (
                winerror in _RETRYABLE_DIRECTORY_RENAME_WINERRORS
                or error.errno in {errno.EACCES, errno.EPERM}
            )
            if not retryable or attempt + 1 >= _DIRECTORY_RENAME_MAX_ATTEMPTS:
                raise

            delay = min(
                _DIRECTORY_RENAME_INITIAL_DELAY_SECONDS * (2 ** attempt),
                _DIRECTORY_RENAME_MAX_DELAY_SECONDS,
            )
            time.sleep(delay)


def save_vector_store(
    vector_store,
    video_id: str,
    chunks: list[Document],
    requested_languages: Optional[list[str]] = None,
):
    """
    Safely persist one FAISS index per YouTube video.

    The index is first written to a staging directory. Only after
    the staged index and metadata pass validation is the staged
    directory published as the final index.

    An existing index is preserved if staging or validation fails.
    """

    if not video_id or not video_id.strip():
        raise ValueError(
            "video_id cannot be empty."
        )

    if not chunks:
        raise ValueError(
            "Cannot save vector store because no chunks were supplied."
        )

    video_id = video_id.strip()

    VECTOR_STORE_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    video_store_path = (
        VECTOR_STORE_ROOT
        / video_id
    )

    staging_path = (
        VECTOR_STORE_ROOT
        / f".{video_id}.staging-{uuid.uuid4().hex}"
    )

    backup_path = (
        VECTOR_STORE_ROOT
        / f".{video_id}.backup-{uuid.uuid4().hex}"
    )

    try:
        # ----------------------------------------------------
        # 1. Build the complete index in isolation
        # ----------------------------------------------------

        staging_path.mkdir(
            parents=True,
            exist_ok=False,
        )

        vector_store.save_local(
            str(staging_path)
        )

        # ----------------------------------------------------
        # 2. Write metadata into the staging directory
        # ----------------------------------------------------

        metadata = build_index_metadata(
            chunks,
            requested_languages=requested_languages,
        )

        metadata_path = (
            staging_path
            / "metadata.json"
        )

        with metadata_path.open(
            "w",
            encoding="utf-8",
        ) as metadata_file:

            json.dump(
                metadata,
                metadata_file,
                indent=2,
                ensure_ascii=False,
            )

            metadata_file.write("\n")

        # ----------------------------------------------------
        # 3. Validate the complete staged index
        # ----------------------------------------------------

        is_valid, is_stale = (
            _validate_vector_store_contents(
                video_id,
                staging_path,
            )
        )

        if not is_valid or is_stale:
            raise RuntimeError(
                "Staged vector store failed validation."
            )

        # ----------------------------------------------------
        # 4. Publish the staged index
        # ----------------------------------------------------

        existing_index = video_store_path.exists()
        backup_created = False

        if existing_index:
            _rename_directory_with_retry(video_store_path, backup_path)
            backup_created = True

        try:
            _rename_directory_with_retry(staging_path, video_store_path)
        except Exception:
            # The new index was not published.
            #
            # Restore the previous index when possible. If restoration
            # fails, deliberately leave the backup in place so the
            # original index is still recoverable.
            if (
                backup_created
                and backup_path.exists()
                and not video_store_path.exists()
            ):
                try:
                    _rename_directory_with_retry(backup_path, video_store_path)
                except OSError as restore_error:
                    raise RuntimeError(
                        "Failed to publish the new vector store and "
                        f"failed to restore the previous index. "
                        f"Original index preserved at: {backup_path}"
                    ) from restore_error

            raise

        # ----------------------------------------------------
        # 5. New index published successfully
        # ----------------------------------------------------

        if backup_created and backup_path.exists():
            # Failure to remove an obsolete backup must not invalidate
            # an already successful publication.
            shutil.rmtree(
                backup_path,
                ignore_errors=True,
            )

        return video_store_path

    except Exception:
        # Remove incomplete staging data.
        if staging_path.exists():
            shutil.rmtree(
                staging_path,
                ignore_errors=True,
            )

        raise

    finally:
        # Defensive cleanup for staging only.
        #
        # IMPORTANT:
        # Never delete backup_path here. If recovery failed, that
        # backup may be the only remaining copy of the previous index.
        if staging_path.exists():
            shutil.rmtree(
                staging_path,
                ignore_errors=True,
            )

# ============================================================
# create the index-building primitive
def create_index(
    video_id: str,
    languages: Optional[list[str]] = None,
):
    """
    Create and persist a FAISS index for one YouTube video.

    This function is responsible only for index creation.
    Lifecycle decisions such as whether an existing index should
    be reused, rebuilt, or treated as stale are handled separately.
    """

    if not video_id or not video_id.strip():
        raise ValueError(
            "video_id cannot be empty."
        )

    video_id = video_id.strip()
    requested_languages = normalize_transcript_languages(languages)

    print(
        "\n" + "=" * 70
    )

    print(
        "YOUTUBE RAG INDEX CREATION"
    )

    print(
        "=" * 70
    )

    print(
        f"\nVideo ID: {video_id}"
    )

    # --------------------------------------------------------
    # 1. Transcript
    # --------------------------------------------------------

    print(
        "\n[1/5] Fetching transcript..."
    )

    transcript = get_transcript(
        video_id,
        languages=requested_languages,
    )

    print(
        f"Language: "
        f"{transcript.language}"
    )

    print(
        f"Language code: "
        f"{transcript.language_code}"
    )

    print(
        f"Generated: "
        f"{transcript.is_generated}"
    )

    print(
        f"Transcript snippets: "
        f"{len(transcript.snippets)}"
    )

    # --------------------------------------------------------
    # 2. Documents
    # --------------------------------------------------------

    print(
        "\n[2/5] Creating LangChain Documents..."
    )

    documents = transcript_to_documents(
        transcript
    )

    print(
        f"Documents created: "
        f"{len(documents)}"
    )

    # --------------------------------------------------------
    # 3. Timestamp-aware chunks
    # --------------------------------------------------------

    print(
        "\n[3/5] Creating timestamp-aware chunks..."
    )

    chunks = split_into_timestamped_chunks(
        documents
    )

    print(
        f"Chunks created: "
        f"{len(chunks)}"
    )

    print(
        f"Chunk size: "
        f"{CHUNK_SIZE}"
    )

    print(
        f"Chunk overlap: "
        f"{CHUNK_OVERLAP}"
    )

    # --------------------------------------------------------
    # 4. Embeddings + FAISS
    # --------------------------------------------------------

    print(
        "\n[4/5] Creating FAISS vector store..."
    )

    vector_store = create_vector_store(
        chunks
    )

    print(
        "FAISS vector store created."
    )

    # --------------------------------------------------------
    # 5. Persistence
    # --------------------------------------------------------

    print(
        "\n[5/5] Saving vector store..."
    )

    saved_path = save_vector_store(
        vector_store,
        video_id,
        chunks,
        requested_languages=requested_languages,
    )

    print(
        f"Saved to:\n{saved_path}"
    )

    print(
        "\n" + "=" * 70
    )

    print(
        "INDEX CREATION COMPLETED"
    )

    print(
        "=" * 70
    )

    return vector_store


def clear_vector_store_cache():
    """
    Clear cached FAISS vector stores after an index changes.
    """
    load_vector_store.cache_clear()


_INDEX_LOCKS: dict[str, threading.Lock] = {}
_INDEX_LOCKS_GUARD = threading.Lock()


def _get_index_lock(video_id: str) -> threading.Lock:
    """
    Return the in-process lifecycle lock for one video ID.

    The guard protects creation of entries in the lock registry.
    """
    with _INDEX_LOCKS_GUARD:
        lock = _INDEX_LOCKS.get(video_id)

        if lock is None:
            lock = threading.Lock()
            _INDEX_LOCKS[video_id] = lock

        return lock


# ============================================================
# INDEX LIFECYCLE ORCHESTRATOR
# ============================================================

def ensure_index(
    video_id: str,
    languages: Optional[list[str]] = None,
):
    """Ensure an index exists and return its vector store."""
    vector_store, _action = ensure_index_with_action(
        video_id,
        languages=languages,
    )
    return vector_store


def ensure_index_with_action(
    video_id: str,
    languages: Optional[list[str]] = None,
    force_rebuild: bool = False,
):
    """
    Ensure a usable index exists and return (vector_store, actual_action).

    The action is determined while holding the per-video lock, so
    concurrent preparation requests receive an accurate result.
    """


    if not video_id or not video_id.strip():
        raise ValueError(
            "video_id cannot be empty."
        )

    video_id = video_id.strip()

    lifecycle_lock = _get_index_lock(
        video_id
    )

    with lifecycle_lock:

        # ----------------------------------------------------
        # 1. Determine state AFTER acquiring the lock
        # ----------------------------------------------------

        state = get_index_state(
            video_id
        )

        action = get_index_action(
            state
        )

        if force_rebuild and state is IndexState.VALID:
            action = IndexAction.REBUILD

        if (
            state is IndexState.VALID
            and languages is not None
            and not index_matches_requested_languages(
                video_id,
                languages,
            )
        ):
            action = IndexAction.REBUILD

        # ----------------------------------------------------
        # 2. Reuse
        # ----------------------------------------------------

        if action is IndexAction.REUSE:
            return (
                load_vector_store(video_id),
                action,
            )

        # ----------------------------------------------------
        # 3. Create / rebuild
        # ----------------------------------------------------

        if action in (
            IndexAction.CREATE,
            IndexAction.REBUILD,
        ):
            clear_vector_store_cache()

            create_index(
                video_id,
                languages=languages,
            )

            clear_vector_store_cache()

            # ------------------------------------------------
            # 4. Verify persisted result
            # ------------------------------------------------

            final_state = get_index_state(
                video_id
            )

            if final_state is not IndexState.VALID:
                raise RuntimeError(
                    "Index creation completed, but the persisted "
                    f"index is not valid. "
                    f"Final state: {final_state.value}"
                )

            # Browser transcripts remain a per-video cache so retries and
            # later rebuilds do not require another YouTube network acquisition.
            return (
                load_vector_store(video_id),
                action,
            )

        raise RuntimeError(
            f"Unsupported lifecycle action: {action}"
        )

# ============================================================