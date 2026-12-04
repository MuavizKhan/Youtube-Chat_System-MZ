from types import SimpleNamespace

import pytest

from Backend.rag_system import browser_transcripts, indexing
from Backend.rag_system.browser_transcripts import (
    BrowserTranscriptSubmission,
    fingerprint_browser_transcript,
    load_browser_transcript,
    stage_browser_transcript,
)
from Backend.rag_system.video_metadata import (
    BrowserVideoMetadata,
    canonical_video_identifiers,
    correct_technical_identifier_spelling,
    format_video_metadata_context,
    normalize_video_metadata,
)


VIDEO_ID = "C-KqNLIKrXM"


def metadata_payload():
    return {
        "title": "Ollama Masterclass: Open-Source LLMs",
        "description": "A detailed guide to local language models.",
        "chapters": [
            {
                "title": "Exploring the Ollama Model Library",
                "start_seconds": 1650.0,
                "source": "player_chapters",
            },
            {
                "title": "Basic CLI Commands and Model Interaction",
                "start_seconds": 2215.0,
                "source": "player_chapters",
            },
        ],
    }


def test_canonical_identifiers_are_extracted_from_title_and_chapters():
    identifiers = canonical_video_identifiers(metadata_payload())

    assert "Ollama" in identifiers
    assert "LLMs" in identifiers


def test_generic_chapter_words_are_not_canonical_identifiers():
    identifiers = canonical_video_identifiers(metadata_payload())

    assert "Commands" not in identifiers
    assert "Interaction" not in identifiers
    assert "Ollama" in identifiers


def test_one_character_identifier_error_is_corrected_from_metadata():
    corrected, changes = correct_technical_identifier_spelling(
        "The speaker demonstrates olama pull and olama rm.",
        metadata_payload(),
    )

    assert corrected == "The speaker demonstrates ollama pull and ollama rm."
    assert [item["canonical"] for item in changes] == ["Ollama", "Ollama"]


def test_identifier_correction_preserves_plural_forms_of_metadata_words():
    metadata = {
        "title": "I Got into Nawazuddin Siddiqui’s Mind",
        "chapters": [
            {"title": "Actor and Acting", "start_seconds": 10.0},
            {"title": "Actor Journey", "start_seconds": 20.0},
        ],
    }
    text = "The discussion covers actors and their experiences."

    corrected, changes = correct_technical_identifier_spelling(text, metadata)

    assert corrected == text
    assert changes == []


def test_contextual_two_edit_identifier_variants_are_corrected():
    text = (
        "Use Olam CLI and install the Olam library; "
        "run OLAM CLI after correcting Ollmaa CLI."
    )
    corrected, changes = correct_technical_identifier_spelling(
        text,
        metadata_payload(),
    )

    assert corrected == (
        "Use Ollama CLI and install the Ollama library; "
        "run OLLAMA CLI after correcting Ollama CLI."
    )
    assert len(changes) == 4
    assert [item["canonical"] for item in changes] == ["Ollama"] * 4


def test_two_edit_identifier_match_requires_technical_context():
    text = (
        "The Olam group met yesterday. "
        "A separate model was discussed afterward."
    )
    corrected, changes = correct_technical_identifier_spelling(
        text,
        metadata_payload(),
    )

    assert corrected == text
    assert changes == []


def test_two_edit_identifier_match_requires_strong_metadata_corroboration():
    metadata = {"title": "Ollama Masterclass", "chapters": []}
    text = "Use Olam CLI to run the model."

    corrected, changes = correct_technical_identifier_spelling(text, metadata)

    assert corrected == text
    assert changes == []


def test_two_edit_identifier_match_skips_ambiguous_canonical_candidates():
    metadata = {
        "title": "Ollama Olamia Developer Guide",
        "chapters": [
            {"title": "Using Ollama CLI", "start_seconds": 10},
            {"title": "Using Olamia CLI", "start_seconds": 20},
        ],
    }
    text = "Use Olam CLI."

    corrected, changes = correct_technical_identifier_spelling(text, metadata)

    assert corrected == text
    assert changes == []


def test_identifier_correction_preserves_case_style():
    corrected, changes = correct_technical_identifier_spelling(
        "Olama is discussed; OLAMA is also mentioned.",
        metadata_payload(),
    )

    assert corrected == "Ollama is discussed; OLLAMA is also mentioned."
    assert len(changes) == 2


def test_identifier_correction_does_not_guess_without_metadata():
    text = "The speaker demonstrates olama pull."
    corrected, changes = correct_technical_identifier_spelling(text, None)

    assert corrected == text
    assert changes == []


def test_identifier_correction_skips_ambiguous_candidates():
    metadata = {
        "title": "Ollama Olama Developer Guide",
        "chapters": [],
    }
    text = "The speaker mentions olama."
    corrected, changes = correct_technical_identifier_spelling(text, metadata)

    assert corrected == text
    assert changes == []


def test_identifier_correction_does_not_rewrite_unrelated_words():
    corrected, changes = correct_technical_identifier_spelling(
        "The speaker discusses the libary and olama.",
        metadata_payload(),
    )

    assert corrected == "The speaker discusses the libary and ollama."
    assert len(changes) == 1


def test_metadata_prompt_is_explicitly_not_transcript_evidence():
    context = format_video_metadata_context(metadata_payload())

    assert "spelling reference only" in context
    assert "NOT transcript evidence" in context
    assert "Ollama" in context
    assert "1650.00s" in context


def test_video_metadata_schema_rejects_non_chronological_chapters():
    with pytest.raises(ValueError, match="strictly increasing"):
        BrowserVideoMetadata.model_validate({
            "title": "Test",
            "chapters": [
                {"title": "Second", "start_seconds": 10},
                {"title": "First", "start_seconds": 5},
            ],
        })


def test_browser_video_metadata_round_trips_with_transcript(tmp_path, monkeypatch):
    monkeypatch.setattr(
        browser_transcripts,
        "BROWSER_TRANSCRIPT_DIRECTORY",
        tmp_path,
    )
    submission = BrowserTranscriptSubmission(
        video_id=VIDEO_ID,
        language="Hindi (auto-generated)",
        language_code="hi",
        is_generated=True,
        video_metadata=metadata_payload(),
        snippets=[
            {"text": "ओलामा पुल", "start": 1650.0, "duration": 3.0},
            {"text": "ओलामा आर", "start": 1653.0, "duration": 4.0},
        ],
    )

    staged = stage_browser_transcript(submission)
    loaded = load_browser_transcript(VIDEO_ID)

    assert staged.is_file()
    assert loaded.video_metadata["title"] == "Ollama Masterclass: Open-Source LLMs"
    assert loaded.video_metadata["chapters"][0]["title"] == (
        "Exploring the Ollama Model Library"
    )
    assert loaded.snippets[0].text == "ओलामा पुल"


def test_metadata_changes_are_included_in_browser_transcript_fingerprint():
    base = {
        "video_id": VIDEO_ID,
        "language": "Hindi",
        "language_code": "hi",
        "is_generated": True,
        "snippets": [{"text": "ओलामा पुल", "start": 0, "duration": 1}],
    }
    first = BrowserTranscriptSubmission(**base)
    second = BrowserTranscriptSubmission(
        **base,
        video_metadata=metadata_payload(),
    )

    assert fingerprint_browser_transcript(first) != fingerprint_browser_transcript(second)


def test_index_metadata_retains_video_metadata_separately_from_caption_text():
    transcript = SimpleNamespace(
        video_id=VIDEO_ID,
        language="Hindi",
        language_code="hi",
        is_generated=True,
        source="youtube_browser_captions",
        fingerprint="f" * 64,
        video_metadata=metadata_payload(),
        snippets=[
            SimpleNamespace(text="ओलामा पुल", start=0.0, duration=2.0),
            SimpleNamespace(text="ओलामा आर", start=2.0, duration=2.0),
        ],
    )

    documents = indexing.transcript_to_documents(transcript)
    chunks = indexing.split_into_timestamped_chunks(documents)
    persisted = indexing.build_index_metadata(chunks)

    assert persisted["video_metadata"]["title"] == metadata_payload()["title"]
    assert "Ollama" not in " ".join(item.page_content for item in chunks)
    assert "ओलामा" in " ".join(item.page_content for item in chunks)


def test_index_video_metadata_rejects_invalid_video_ids():
    from Backend.rag_system.video_metadata import get_index_video_metadata

    assert get_index_video_metadata("../outside") is None


def test_normalize_video_metadata_returns_none_for_legacy_index():
    assert normalize_video_metadata(None) is None
