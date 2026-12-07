from types import SimpleNamespace
import json

import pytest
from langchain_core.documents import Document

from Backend.rag_system import chain, claim_verification, evidence_assessment
from Backend.rag_system.evidence_assessment import AssessmentRunStatus, EvidencePassage
from Backend.rag_system.evidence_contracts import (
    EvidenceAspect,
    EvidenceReference,
    EvidenceSupportStatus,
    QuestionAnalysis,
    QuestionIntent,
)


Q03_VIDEO_ID = "MdeQMVBuGgY"
Q03_QUESTION = "What businesses or companies does Vijay Mallya discuss in the interview?"
FALLBACK_ANSWER = "I couldn't find enough information about that in the video."


def make_document(chunk_id, text, *, start=10.0):
    return Document(
        page_content=text,
        metadata={
            "chunk_id": chunk_id,
            "video_id": Q03_VIDEO_ID,
            "start": start,
            "end": start + 20.0,
            "language_code": "en",
        },
    )


def completed_diagnostics(passages, analysis):
    return SimpleNamespace(
        status=AssessmentRunStatus.COMPLETED,
        error_code=None,
        input_chars=sum(len(item.text) for item in passages),
        input_limit_chars=12_000,
        passage_count=len(passages),
        aspect_count=len(analysis.aspects),
        request_count=1,
        elapsed_ms=1.0,
        input_tokens=100,
        output_tokens=50,
        output_chars=100,
        finish_reason="stop",
        validation_error_code=None,
    )


def test_q03_registry_exposes_entity_aliases_and_all_reviewed_relationships():
    mappings = chain._registered_source_interpretations_for_question(
        Q03_VIDEO_ID,
        Q03_QUESTION,
    )

    assert any(
        "I acquired Eden" in mapping["source_phrases"]
        and mapping["canonical_claim"] == "Mallya says he acquired Air Deccan"
        for mapping in mappings
    )
    assert any(
        "air deckin" in mapping["source_phrases"]
        and mapping["canonical_claim"] == "Air Deccan"
        for mapping in mappings
    )
    assert any(
        "Royal Challenges Bangalore" in mapping["source_phrases"]
        and mapping["canonical_claim"] == "Royal Challengers Bangalore"
        for mapping in mappings
    )
    assert any(
        "because the whiskey was Royal Challenge and that's how RCB was born"
        in mapping["source_phrases"]
        and mapping["canonical_claim"]
        == "Royal Challengers Bangalore is the cricket franchise; Royal Challenge is the whisky brand"
        for mapping in mappings
    )


def test_claim_verifier_preserves_rebranding_and_low_cost_aliases_during_compaction(monkeypatch):
    source_text = (
        "Unrelated interview context. " * 45
        + "So we just called it King Fisher Red. "
        + "Other discussion about the airline and its history. " * 55
        + "Kingfisher red stood for low cost. "
        + "Additional unrelated discussion. " * 45
    )
    document = make_document(77, source_text)
    first_phrase = "So we just called it King Fisher Red"
    second_phrase = "Kingfisher red stood for low cost"
    window_size = claim_verification.MAX_PASSAGE_CHARS
    window_step = max(24, window_size // 4)
    first_start = (source_text.index(first_phrase) // window_step) * window_step
    second_start = (source_text.index(second_phrase) // window_step) * window_step
    visible_context = (
        source_text[first_start:first_start + window_size]
        + " … "
        + source_text[second_start:second_start + window_size]
    )
    assert source_text not in visible_context

    mappings = chain._registered_source_interpretations_for_question(
        Q03_VIDEO_ID,
        Q03_QUESTION,
    )

    def fake_assessment(analysis, passages, client, **kwargs):
        assert len(passages) == 1
        attached = "\n".join(passages[0].registered_interpretations)
        assert "Air Deccan was rebranded as Kingfisher Red" in attached
        assert "Kingfisher Red was the low-cost airline offering" in attached
        assert first_phrase in passages[0].text
        assert second_phrase in passages[0].text
        assert len(passages[0].text) <= claim_verification.MAX_PASSAGE_CHARS
        return SimpleNamespace(
            diagnostics=completed_diagnostics(passages, analysis),
            assessments=[
                SimpleNamespace(
                    aspect_id="claim_01",
                    status=EvidenceSupportStatus.SUPPORTED,
                    supporting_evidence=(passages[0].references[0],),
                ),
                SimpleNamespace(
                    aspect_id="claim_02",
                    status=EvidenceSupportStatus.SUPPORTED,
                    supporting_evidence=(passages[0].references[0],),
                ),
            ],
            notes=(),
        )

    monkeypatch.setattr(
        claim_verification,
        "assess_evidence_support",
        fake_assessment,
    )
    result = claim_verification.verify_answer_claims(
        answer=(
            "Air Deccan was rebranded as Kingfisher Red. "
            "Kingfisher Red was the low-cost airline offering."
        ),
        question=Q03_QUESTION,
        video_id=Q03_VIDEO_ID,
        retrieved_results=[(document, 0.1)],
        included_chunk_ids=["77"],
        prompt_visible_context=visible_context,
        client=object(),
        fallback_answer=FALLBACK_ANSWER,
        registered_source_interpretations=mappings,
    )

    assert result["status"] == "completed"
    assert result["supported_claim_count"] == 2
    assert result["removed_claim_count"] == 0
    assert result["supported_chunk_ids"] == ["77"]


def test_claim_verifier_uses_a_registered_alias_only_when_exact_phrase_is_visible(monkeypatch):
    source_text = (
        "The interviewer asks Mallya to explain the airline's history. " * 18
        + "I acquired Eden, which everybody says was a big mistake. "
        + "The discussion continues with other details about the airline. " * 18
    )
    document = make_document(71, source_text)
    mappings = chain._registered_source_interpretations_for_question(
        Q03_VIDEO_ID,
        Q03_QUESTION,
    )
    observed = {}

    def fake_assessment(analysis, passages, client, **kwargs):
        observed["passages"] = passages
        assert len(passages) == 1
        assert any(
            "I acquired Eden" in item
            and "Mallya says he acquired Air Deccan" in item
            for item in passages[0].registered_interpretations
        )
        return SimpleNamespace(
            diagnostics=completed_diagnostics(passages, analysis),
            assessments=[
                SimpleNamespace(
                    aspect_id="claim_01",
                    status=EvidenceSupportStatus.SUPPORTED,
                    supporting_evidence=(passages[0].references[0],),
                ),
            ],
            notes=(),
        )

    monkeypatch.setattr(
        claim_verification,
        "assess_evidence_support",
        fake_assessment,
    )
    result = claim_verification.verify_answer_claims(
        answer="Mallya acquired Air Deccan.",
        question=Q03_QUESTION,
        video_id=Q03_VIDEO_ID,
        retrieved_results=[(document, 0.1)],
        included_chunk_ids=["71"],
        prompt_visible_context=source_text,
        client=object(),
        fallback_answer=FALLBACK_ANSWER,
        registered_source_interpretations=mappings,
    )

    assert result["status"] == "completed"
    assert result["supported_claim_count"] == 1
    assert result["removed_claim_count"] == 0
    assert result["supported_chunk_ids"] == ["71"]
    assert "I acquired Eden" in observed["passages"][0].text
    assert len(observed["passages"][0].text) <= claim_verification.MAX_PASSAGE_CHARS


def test_registered_interpretation_deterministically_resolves_assessor_missing(monkeypatch):
    source_text = (
        "The interviewer asks Mallya to explain the airline's history. " * 18
        + "I acquired Eden, which everybody says was a big mistake. "
        + "The discussion continues with other details about the airline. " * 18
    )
    document = make_document(71, source_text)
    mappings = chain._registered_source_interpretations_for_question(
        Q03_VIDEO_ID,
        Q03_QUESTION,
    )

    def fake_assessment(analysis, passages, client, **kwargs):
        assert len(passages) == 1
        assert any(
            "I acquired Eden" in interpretation
            and "Mallya says he acquired Air Deccan" in interpretation
            for interpretation in passages[0].registered_interpretations
        )
        return SimpleNamespace(
            diagnostics=completed_diagnostics(passages, analysis),
            assessments=[
                SimpleNamespace(
                    aspect_id="claim_01",
                    status=EvidenceSupportStatus.MISSING,
                    support_score=0.0,
                    supporting_evidence=(),
                    contradicting_evidence=(),
                ),
            ],
            notes=(
                SimpleNamespace(
                    aspect_id="claim_01",
                    summary="The transcript mentions Eden, not Air Deccan.",
                ),
            ),
        )

    monkeypatch.setattr(
        claim_verification,
        "assess_evidence_support",
        fake_assessment,
    )
    result = claim_verification.verify_answer_claims(
        answer="Mallya says he acquired Air Deccan.",
        question=Q03_QUESTION,
        video_id=Q03_VIDEO_ID,
        retrieved_results=[(document, 0.1)],
        included_chunk_ids=["71"],
        prompt_visible_context=source_text,
        client=object(),
        fallback_answer=FALLBACK_ANSWER,
        registered_source_interpretations=mappings,
    )

    assert result["status"] == "completed"
    assert result["supported_claim_count"] == 1
    assert result["partial_claim_count"] == 0
    assert result["removed_claim_count"] == 0
    assert "Mallya says he acquired Air Deccan" in result["answer"]
    assert result["supported_chunk_ids"] == ["71"]
    assert result["registered_interpretation_applied_claim_count"] == 1
    assert result["claim_evidence"][0]["registered_interpretation_applied"] is True
    assert result["claim_evidence"][0]["registered_interpretation_chunk_ids"] == ["71"]
    assert result["claim_evidence"][0]["verification_method"] == (
        "registered_interpretation_exact_match"
    )


def test_registered_interpretation_does_not_support_extra_claims(monkeypatch):
    source_text = (
        "The interviewer asks Mallya to explain the airline's history. " * 18
        + "I acquired Eden, which everybody says was a big mistake. "
        + "The discussion continues with other details about the airline. " * 18
    )
    document = make_document(71, source_text)
    mappings = chain._registered_source_interpretations_for_question(
        Q03_VIDEO_ID,
        Q03_QUESTION,
    )

    def fake_assessment(analysis, passages, client, **kwargs):
        return SimpleNamespace(
            diagnostics=completed_diagnostics(passages, analysis),
            assessments=[
                SimpleNamespace(
                    aspect_id="claim_01",
                    status=EvidenceSupportStatus.MISSING,
                    support_score=0.0,
                    supporting_evidence=(),
                    contradicting_evidence=(),
                ),
            ],
            notes=(),
        )

    monkeypatch.setattr(
        claim_verification,
        "assess_evidence_support",
        fake_assessment,
    )
    result = claim_verification.verify_answer_claims(
        answer="Mallya says he acquired Air Deccan and founded it.",
        question=Q03_QUESTION,
        video_id=Q03_VIDEO_ID,
        retrieved_results=[(document, 0.1)],
        included_chunk_ids=["71"],
        prompt_visible_context=source_text,
        client=object(),
        fallback_answer=FALLBACK_ANSWER,
        registered_source_interpretations=mappings,
    )

    assert result["status"] == "completed"
    assert result["supported_claim_count"] == 0
    assert result["removed_claim_count"] == 1
    assert result["registered_interpretation_applied_claim_count"] == 0
    assert result["answer"] == FALLBACK_ANSWER


def test_registered_interpretation_never_overrides_contradictory_assessment(monkeypatch):
    source_text = (
        "The interviewer asks Mallya to explain the airline's history. " * 18
        + "I acquired Eden, which everybody says was a big mistake. "
        + "The discussion continues with other details about the airline. " * 18
    )
    document = make_document(71, source_text)
    mappings = chain._registered_source_interpretations_for_question(
        Q03_VIDEO_ID,
        Q03_QUESTION,
    )

    def fake_assessment(analysis, passages, client, **kwargs):
        return SimpleNamespace(
            diagnostics=completed_diagnostics(passages, analysis),
            assessments=[
                SimpleNamespace(
                    aspect_id="claim_01",
                    status=EvidenceSupportStatus.CONTRADICTED,
                    support_score=0.0,
                    supporting_evidence=(),
                    contradicting_evidence=(passages[0].references[0],),
                ),
            ],
            notes=(),
        )

    monkeypatch.setattr(
        claim_verification,
        "assess_evidence_support",
        fake_assessment,
    )
    result = claim_verification.verify_answer_claims(
        answer="Mallya says he acquired Air Deccan.",
        question=Q03_QUESTION,
        video_id=Q03_VIDEO_ID,
        retrieved_results=[(document, 0.1)],
        included_chunk_ids=["71"],
        prompt_visible_context=source_text,
        client=object(),
        fallback_answer=FALLBACK_ANSWER,
        registered_source_interpretations=mappings,
    )

    assert result["status"] == "completed"
    assert result["supported_claim_count"] == 0
    assert result["removed_claim_count"] == 1
    assert result["registered_interpretation_applied_claim_count"] == 0
    assert result["answer"] == FALLBACK_ANSWER


def test_claim_verifier_preserves_aliases_split_across_visible_caption_rows(monkeypatch):
    flattened_text = "Unrelated flattened transcript text. " * 35
    document = make_document(77, flattened_text)
    document.metadata["transcript_segments"] = [
        {"start": 0.0, "end": 2.0, "text": "So we just called it King Fisher"},
        {"start": 2.0, "end": 4.0, "text": "Red"},
        {"start": 10.0, "end": 11.0, "text": "Kingfisher red stood for"},
        {"start": 11.0, "end": 12.0, "text": "low cost"},
        {"start": 20.0, "end": 22.0, "text": "I acquired Eden, which was a mistake"},
    ]
    visible_context = "\\n".join((
        flattened_text[:claim_verification.MAX_PASSAGE_CHARS],
        "- [00:00–00:02] So we just called it King Fisher",
        "- [00:02–00:04] Red",
        "- [00:10–00:11] Kingfisher red stood for",
        "- [00:11–00:12] low cost",
    ))
    mappings = chain._registered_source_interpretations_for_question(
        Q03_VIDEO_ID,
        Q03_QUESTION,
    )

    def fake_assessment(analysis, passages, client, **kwargs):
        assert len(passages) == 1
        passage = passages[0]
        attached = "\\n".join(passage.registered_interpretations)
        assert "Air Deccan was rebranded as Kingfisher Red" in attached
        assert "Kingfisher Red was the low-cost airline offering" in attached
        assert "I acquired Eden" not in attached
        assert "So we just called it King Fisher Red" in passage.text
        assert "Kingfisher red stood for low cost" in passage.text
        assert "I acquired Eden" not in passage.text
        return SimpleNamespace(
            diagnostics=completed_diagnostics(passages, analysis),
            assessments=[
                SimpleNamespace(
                    aspect_id="claim_01",
                    status=EvidenceSupportStatus.SUPPORTED,
                    supporting_evidence=(passage.references[0],),
                ),
                SimpleNamespace(
                    aspect_id="claim_02",
                    status=EvidenceSupportStatus.SUPPORTED,
                    supporting_evidence=(passage.references[0],),
                ),
            ],
            notes=(),
        )

    monkeypatch.setattr(
        claim_verification,
        "assess_evidence_support",
        fake_assessment,
    )
    result = claim_verification.verify_answer_claims(
        answer=(
            "Air Deccan was rebranded as Kingfisher Red. "
            "Kingfisher Red was the low-cost airline offering."
        ),
        question=Q03_QUESTION,
        video_id=Q03_VIDEO_ID,
        retrieved_results=[(document, 0.1)],
        included_chunk_ids=["77"],
        prompt_visible_context=visible_context,
        client=object(),
        fallback_answer=FALLBACK_ANSWER,
        registered_source_interpretations=mappings,
    )

    assert result["status"] == "completed"
    assert result["supported_claim_count"] == 2
    assert result["removed_claim_count"] == 0


def test_claim_verifier_does_not_apply_alias_from_a_non_visible_chunk(monkeypatch):
    hidden_alias_document = make_document(
        71,
        "I acquired Eden, which everybody says was a big mistake.",
    )
    visible_document = make_document(
        72,
        "The Air Deccan operation was rebranded as Kingfisher Red.",
        start=40.0,
    )
    visible_context = visible_document.page_content
    mappings = chain._registered_source_interpretations_for_question(
        Q03_VIDEO_ID,
        Q03_QUESTION,
    )
    observed = {}

    def fake_assessment(analysis, passages, client, **kwargs):
        observed["passages"] = passages
        assert all(
            "I acquired Eden" not in "\n".join(item.registered_interpretations)
            for item in passages
        )
        assert all(
            reference.chunk_id != "71"
            for item in passages
            for reference in item.references
        )
        return SimpleNamespace(
            diagnostics=completed_diagnostics(passages, analysis),
            assessments=[
                SimpleNamespace(
                    aspect_id="claim_01",
                    status=EvidenceSupportStatus.MISSING,
                    supporting_evidence=(),
                ),
            ],
            notes=(),
        )

    monkeypatch.setattr(
        claim_verification,
        "assess_evidence_support",
        fake_assessment,
    )
    result = claim_verification.verify_answer_claims(
        answer="Mallya acquired Air Deccan.",
        question=Q03_QUESTION,
        video_id=Q03_VIDEO_ID,
        retrieved_results=[
            (hidden_alias_document, 0.1),
            (visible_document, 0.2),
        ],
        included_chunk_ids=["71", "72"],
        prompt_visible_context=visible_context,
        client=object(),
        fallback_answer=FALLBACK_ANSWER,
        registered_source_interpretations=mappings,
    )

    assert result["status"] == "completed"
    assert result["removed_claim_count"] == 1
    assert result["answer"] == FALLBACK_ANSWER
    assert len(observed["passages"]) == 1


def test_registered_interpretations_are_serialized_separately_from_transcript_text():
    note = (
        "The exact transcript phrase 'I acquired Eden' is a curated, "
        "video-scoped caption alias for 'Mallya says he acquired Air Deccan'."
    )
    passage = EvidencePassage(
        passage_id="A01",
        text="I acquired Eden, which everybody says was a big mistake.",
        references=(EvidenceReference(Q03_VIDEO_ID, "71", 10.0, 30.0),),
        transcript_language="en",
        registered_interpretations=(note,),
    )
    analysis = QuestionAnalysis(
        intent=QuestionIntent.DIRECT_FACT,
        language="en",
        video_id=Q03_VIDEO_ID,
        subject=Q03_QUESTION,
        aspects=(
            EvidenceAspect(
                aspect_id="claim_01",
                description="Mallya acquired Air Deccan.",
            ),
        ),
    )

    payload = json.loads(
        evidence_assessment._build_compact_prompt_payload(
            analysis,
            (passage,),
            0.75,
        )
    )

    assert payload["passages"][0][3] == passage.text
    assert payload["passages"][0][4] == [note]
    assert "registered_interpretations" in evidence_assessment._passage_payload(passage)
    assert "exact source phrase" in evidence_assessment.COMPACT_SYSTEM_PROMPT
    assert "exact source phrase" in evidence_assessment.SYSTEM_PROMPT


def test_q03_full_answer_verifier_receives_all_six_entity_and_four_relationship_mappings(monkeypatch):
    documents = [
        make_document(
            101,
            "United Breweries Limited and United Spirits are discussed as businesses.",
        ),
        make_document(
            102,
            "I acquired Eden, which everybody says was a big mistake. "
            "Air Deccan was an existing airline.",
            start=40.0,
        ),
        make_document(
            103,
            "So we just called it King Fisher Red. "
            "King Fisher Red stood for low cost. "
            "The airline was called Kingfisher Red.",
            start=70.0,
        ),
        make_document(
            104,
            "Royal Challenges Bangalore is the cricket franchise. "
            "Royal Challenge is the whisky brand, because the whiskey was "
            "Royal Challenge and that's how RCB was born.",
            start=100.0,
        ),
    ]
    answer = (
        "The businesses, brands, and teams discussed include United Breweries, "
        "United Spirits, Air Deccan, Kingfisher Red, Royal Challengers Bangalore "
        "(RCB), and Royal Challenge. "
        "Mallya says he acquired Air Deccan. "
        "Air Deccan was rebranded as Kingfisher Red, the low-cost airline offering. "
        "Royal Challengers Bangalore is the cricket franchise; Royal Challenge "
        "is the whisky brand."
    )
    mappings = chain._registered_source_interpretations_for_question(
        Q03_VIDEO_ID,
        Q03_QUESTION,
    )
    observed = {}

    def fake_assessment(analysis, passages, client, **kwargs):
        observed["passages"] = passages
        assert len(analysis.aspects) == 4
        assert len(passages) == len(documents)
        notes = [
            interpretation
            for passage in passages
            for interpretation in passage.registered_interpretations
        ]
        expected_claims = (
            "United Breweries",
            "United Spirits",
            "Air Deccan",
            "Kingfisher Red",
            "Royal Challengers Bangalore",
            "Royal Challenge",
            "Mallya says he acquired Air Deccan",
            "Air Deccan was rebranded as Kingfisher Red",
            "Kingfisher Red was the low-cost airline offering",
            "Royal Challengers Bangalore is the cricket franchise; "
            "Royal Challenge is the whisky brand",
        )
        for expected in expected_claims:
            assert any(expected in note for note in notes), expected

        references = tuple(
            passage.references[0]
            for passage in passages
        )
        return SimpleNamespace(
            diagnostics=completed_diagnostics(passages, analysis),
            assessments=[
                SimpleNamespace(
                    aspect_id=aspect.aspect_id,
                    status=EvidenceSupportStatus.SUPPORTED,
                    supporting_evidence=references,
                )
                for aspect in analysis.aspects
            ],
            notes=(),
        )

    monkeypatch.setattr(
        claim_verification,
        "assess_evidence_support",
        fake_assessment,
    )
    result = claim_verification.verify_answer_claims(
        answer=answer,
        question=Q03_QUESTION,
        video_id=Q03_VIDEO_ID,
        retrieved_results=[
            (document, 0.1 + index * 0.01)
            for index, document in enumerate(documents)
        ],
        included_chunk_ids=[str(document.metadata["chunk_id"]) for document in documents],
        prompt_visible_context="\\n".join(
            document.page_content for document in documents
        ),
        client=object(),
        fallback_answer=FALLBACK_ANSWER,
        registered_source_interpretations=mappings,
    )

    assert result["status"] == "completed"
    assert result["claim_count"] == 4
    assert result["supported_claim_count"] == 4
    assert result["partial_claim_count"] == 0
    assert result["removed_claim_count"] == 0
    assert set(result["supported_chunk_ids"]) == {
        str(document.metadata["chunk_id"]) for document in documents
    }
    assert len(observed["passages"]) == 4


def test_claim_verifier_reserves_registered_acquisition_alias_under_passage_cap(monkeypatch):
    documents = [
        make_document(
            29,
            "United Breweries, United Spirits, Air Deccan, Kingfisher Red, "
            "Royal Challengers Bangalore and Royal Challenge are discussed.",
        ),
        make_document(
            70,
            "I acquired Eden, which everybody says was a big mistake.",
            start=40.0,
        ),
        make_document(
            77,
            "So we just called it King Fisher Red. "
            "King Fisher Red stood for low cost.",
            start=70.0,
        ),
        make_document(
            87,
            "Because the whiskey was Royal Challenge and that's how RCB was born. "
            "Royal Challengers Bangalore is the cricket franchise; "
            "Royal Challenge is the whisky brand.",
            start=100.0,
        ),
    ]
    decoy_text = (
        "Mallya discusses the businesses United Breweries, United Spirits, "
        "Air Deccan, Kingfisher Red, Royal Challengers Bangalore and Royal Challenge."
    )
    documents.extend(
        make_document(200 + index, decoy_text, start=200.0 + index * 20.0)
        for index in range(13)
    )
    answer = (
        "The businesses, brands, and teams discussed are United Breweries, "
        "United Spirits, Air Deccan, Kingfisher Red, Royal Challengers Bangalore "
        "(RCB), and Royal Challenge. "
        "Mallya says he acquired Air Deccan. "
        "Air Deccan was rebranded as Kingfisher Red, the low-cost airline offering. "
        "Royal Challengers Bangalore is the cricket franchise; Royal Challenge "
        "is the whisky brand."
    )
    mappings = chain._registered_source_interpretations_for_question(
        Q03_VIDEO_ID,
        Q03_QUESTION,
    )
    observed = {}

    def fake_assessment(analysis, passages, client, **kwargs):
        observed["passages"] = passages
        assert len(passages) == claim_verification.MAX_PASSAGES
        acquisition_passages = [
            passage
            for passage in passages
            if any(reference.chunk_id == "70" for reference in passage.references)
        ]
        assert len(acquisition_passages) == 1
        acquisition_passage = acquisition_passages[0]
        assert "I acquired Eden" in acquisition_passage.text
        assert any(
            "Mallya says he acquired Air Deccan" in interpretation
            for interpretation in acquisition_passage.registered_interpretations
        )
        references = tuple(
            passage.references[0]
            for passage in passages
        )
        return SimpleNamespace(
            diagnostics=completed_diagnostics(passages, analysis),
            assessments=[
                SimpleNamespace(
                    aspect_id=aspect.aspect_id,
                    status=EvidenceSupportStatus.SUPPORTED,
                    supporting_evidence=references,
                )
                for aspect in analysis.aspects
            ],
            notes=(),
        )

    monkeypatch.setattr(
        claim_verification,
        "assess_evidence_support",
        fake_assessment,
    )
    result = claim_verification.verify_answer_claims(
        answer=answer,
        question=Q03_QUESTION,
        video_id=Q03_VIDEO_ID,
        retrieved_results=[
            (document, 0.1 + index * 0.01)
            for index, document in enumerate(documents)
        ],
        included_chunk_ids=[
            str(document.metadata["chunk_id"])
            for document in documents
        ],
        prompt_visible_context="\n".join(
            document.page_content for document in documents
        ),
        client=object(),
        fallback_answer=FALLBACK_ANSWER,
        registered_source_interpretations=mappings,
    )

    assert result["status"] == "completed"
    assert result["claim_count"] == 4
    assert result["supported_claim_count"] == 4
    assert result["removed_claim_count"] == 0
    assert "70" in result["assessment_registered_interpretation_chunk_ids"]
    assert len(observed["passages"]) == claim_verification.MAX_PASSAGES


def test_ordinary_answer_is_withheld_when_evidence_verification_does_not_complete():
    with pytest.raises(chain.ProviderRateLimitError) as rate_limited:
        chain._require_completed_answer_verification({
            "status": "provider_error",
            "error_code": "provider_rate_limited",
            "retry_after_seconds": 38.7,
        })

    assert rate_limited.value.retry_after_seconds == 38.7

    with pytest.raises(RuntimeError, match="verification did not complete"):
        chain._require_completed_answer_verification({
            "status": "invalid_response",
            "error_code": "invalid_assessment_response",
        })

    chain._require_completed_answer_verification({"status": "completed"})
    chain._require_completed_answer_verification({
        "status": "no_prompt_visible_evidence",
    })
