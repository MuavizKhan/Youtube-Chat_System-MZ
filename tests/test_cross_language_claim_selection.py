"""Regression tests for cross-language evidence window selection."""

from types import SimpleNamespace

from langchain_core.documents import Document

from Backend.rag_system import claim_verification
from Backend.rag_system.evidence_assessment import AssessmentRunStatus
from Backend.rag_system.evidence_contracts import EvidenceReference, EvidenceSupportStatus


def test_english_claim_selects_relevant_hindi_window_with_multilingual_similarity(monkeypatch):
    opening = "यह वीडियो सामान्य परिचय और पुराने संदर्भ के बारे में बताता है।"
    relevant = "मॉडल टूल स्कीमा पढ़ता है, सही टूल चुनता है और आवश्यक पैरामीटर की वैल्यू निकालता है।"
    closing = "इसके बाद वक्ता टूल कॉल के अगले चरण को समझाता है।"
    source = f"{opening} {relevant} {closing}"
    claim = "The model reads a tool schema, selects a tool, and extracts its required parameter."

    def fake_similarity(claims, windows):
        assert list(claims) == [claim]
        return [[
            0.08 if opening in window else
            0.97 if relevant in window else
            0.12
            for window in windows
        ]]

    monkeypatch.setattr(claim_verification, "_semantic_similarity_matrix", fake_similarity)

    excerpt = claim_verification._select_relevant_excerpt(
        source,
        [claim],
        claim_verification._terms(claim),
        max_chars=120,
        prefer_semantic=True,
    )

    assert relevant in excerpt
    assert opening not in excerpt
    assert len(excerpt) <= 120


def test_claim_audit_passes_transcript_language_and_keeps_candidate_claim_provenance(monkeypatch):
    opening = "यह वीडियो सामान्य परिचय और पुराने संदर्भ के बारे में बताता है।"
    relevant = "मॉडल टूल स्कीमा पढ़ता है, सही टूल चुनता है और आवश्यक पैरामीटर की वैल्यू निकालता है।"
    filler = "यहां वक्ता विषय को आगे बढ़ाते हुए एक और उदाहरण देता है।"
    source = opening + " " + (filler * 12) + " " + relevant
    claim = "The model reads a tool schema, selects a tool, and extracts its required parameter."
    document = Document(
        page_content=source,
        metadata={
            "chunk_id": "86",
            "video_id": "video-1",
            "start": 4700.0,
            "end": 4790.0,
            "language_code": "hi",
            "language": "Hindi",
        },
    )
    observed = {}

    def fake_similarity(claims, windows):
        assert list(claims) == [claim]
        return [[
            0.05 if opening in window else
            0.99 if relevant in window else
            0.10
            for window in windows
        ]]

    def fake_assessment(analysis, passages, client, **kwargs):
        observed["language"] = passages[0].transcript_language
        observed["text"] = passages[0].text
        observed["max_input_chars"] = kwargs["max_input_chars"]
        return SimpleNamespace(
            diagnostics=SimpleNamespace(
                status=AssessmentRunStatus.COMPLETED,
                error_code=None,
                input_chars=4000,
                input_limit_chars=kwargs["max_input_chars"],
                passage_count=len(passages),
                aspect_count=len(analysis.aspects),
                request_count=1,
                elapsed_ms=1.0,
                input_tokens=100,
                output_tokens=80,
                finish_reason="stop",
                output_chars=200,
                validation_error_code=None,
            ),
            assessments=[
                SimpleNamespace(
                    aspect_id="claim_01",
                    status=EvidenceSupportStatus.SUPPORTED,
                    support_score=0.94,
                    supporting_evidence=(
                        EvidenceReference("video-1", "86", 4700.0, 4790.0),
                    ),
                )
            ],
            notes=(SimpleNamespace(
                aspect_id="claim_01",
                summary="The passage explains how a model reads a tool schema and extracts its parameters.",
            ),),
        )

    monkeypatch.setattr(claim_verification, "_semantic_similarity_matrix", fake_similarity)
    monkeypatch.setattr(claim_verification, "assess_evidence_support", fake_assessment)

    result = claim_verification.verify_answer_claims(
        answer=f"1. {claim}",
        question="Summarize the relevant development.",
        video_id="video-1",
        retrieved_results=[(document, 0.0)],
        included_chunk_ids=["86"],
        prompt_visible_context=source,
        client=object(),
        fallback_answer="I couldn't find enough information about that in the video.",
        structured_claims=[
            {
                "text": claim,
                "evidence_chunk_ids": ["86"],
                "is_backup": True,
            }
        ],
    )

    assert observed["language"] == "hi"
    assert relevant in observed["text"]
    assert opening not in observed["text"]
    assert observed["max_input_chars"] == 12_000
    assert result["supported_claim_count"] == 1
    assert result["claim_evidence"][0]["support_score"] == 0.94
    assert result["claim_evidence"][0]["assessment_summary"] == (
        "The passage explains how a model reads a tool schema and extracts its parameters."
    )
    assert result["candidate_claim_manifest"] == [
        {
            "claim_index": 1,
            "text": claim,
            "evidence_chunk_ids": ["86"],
            "is_backup": True,
        }
    ]
    assert result["assessment_input_limit_chars"] == 12_000
    assert result["assessment_batches"][0]["transcript_languages"] == ["hi"]



def test_cross_language_audit_fails_closed_when_semantic_selection_is_unavailable(monkeypatch):
    source = (
        "यह वीडियो सामान्य परिचय और पुराने संदर्भ के बारे में बताता है। "
        + "वक्ता टूल स्कीमा और पैरामीटर के बारे में विस्तार से समझाता है। " * 10
    )
    claim = "The speaker explains how a model reads a tool schema and extracts parameters."
    document = Document(
        page_content=source,
        metadata={
            "chunk_id": "cross-language-1",
            "video_id": "video-1",
            "start": 0.0,
            "end": 90.0,
            "language_code": "hi",
        },
    )
    monkeypatch.setattr(
        claim_verification,
        "_semantic_similarity_matrix",
        lambda claims, windows: None,
    )

    def unexpected_assessment(*args, **kwargs):
        raise AssertionError("The provider must not assess a lexically selected fallback.")

    monkeypatch.setattr(
        claim_verification,
        "assess_evidence_support",
        unexpected_assessment,
    )

    result = claim_verification.verify_answer_claims(
        answer=f"1. {claim}",
        question="Summarize the video.",
        video_id="video-1",
        retrieved_results=[(document, 0.0)],
        included_chunk_ids=["cross-language-1"],
        prompt_visible_context=source,
        client=object(),
        fallback_answer="I couldn't find enough information about that in the video.",
        structured_claims=[
            {
                "text": claim,
                "evidence_chunk_ids": ["cross-language-1"],
                "is_backup": False,
            }
        ],
    )

    assert result["status"] == AssessmentRunStatus.PROVIDER_ERROR.value
    assert result["error_code"] == "multilingual_evidence_selection_unavailable"
    assert result["supported_claim_count"] == 0
    assert result["candidate_claim_manifest"][0]["text"] == claim



def test_many_claims_sharing_one_hindi_source_window_keep_full_context_budget(monkeypatch):
    opening = "यह वीडियो सामान्य पृष्ठभूमि और परिचय को समझाता है। "
    relevant = "मॉडल टूल स्कीमा पढ़ता है, सही टूल चुनता है और आवश्यक पैरामीटर निकालता है। "
    closing = "इसके बाद वक्ता अगले चरण और उदाहरण को विस्तार से समझाता है। "
    source = (opening * 10) + (relevant * 3) + (closing * 10)
    claims = [
        "The model reads a tool schema.",
        "The model selects the correct tool.",
        "The model extracts a parameter.",
        "The required parameter is identified from the prompt.",
        "The model decides which tool to use.",
        "Tool selection happens before execution.",
        "The schema describes tool parameters.",
        "The speaker explains the tool-calling sequence.",
    ]

    def fake_similarity(_claims, windows):
        relevant_index = next(
            index for index, window in enumerate(windows)
            if "टूल स्कीमा" in window
        )
        return [
            [
                0.99 if index == relevant_index else 0.05
                for index in range(len(windows))
            ]
            for _claim in claims
        ]

    monkeypatch.setattr(
        claim_verification,
        "_semantic_similarity_matrix",
        fake_similarity,
    )

    excerpt = claim_verification._select_relevant_excerpt(
        source,
        claims,
        set(),
        max_chars=640,
        prefer_semantic=True,
    )

    assert len(excerpt) >= 560
    assert len(excerpt) <= 640
    assert "टूल स्कीमा" in excerpt
    assert excerpt in source


def test_long_compound_claim_selects_multiple_hindi_evidence_windows(monkeypatch):
    opening = "यह वीडियो सामान्य परिचय और पुराने संदर्भ के बारे में बताता है।"
    definition = "एलएलएम जटिल न्यूरल नेटवर्क हैं जिनमें बहुत सी परतें और कनेक्शन होते हैं।"
    classification = "उपलब्धता और नियंत्रण के आधार पर मॉडल प्रोपराइटरी या ओपन सोर्स होते हैं।"
    closing = "इसके बाद वक्ता अगले विषय पर आगे बढ़ता है।"
    filler = "वक्ता इस हिस्से में एक अलग उदाहरण दिखाता है और प्रक्रिया का अगला चरण समझाता है।"
    source = " ".join([opening, definition, *([filler] * 9), classification, closing])
    claim = (
        "The speaker explains that LLMs are complex neural networks, "
        "classifies models as proprietary or open-source, and explains why "
        "proprietary model access requires cloud hosting and subscription fees."
    )
    observed = {}

    def fake_similarity(queries, windows):
        observed["queries"] = list(queries)
        rows = []
        for query in queries:
            target = (
                definition if "neural networks" in query
                else classification if "proprietary" in query or "open-source" in query
                else closing
            )
            rows.append([
                0.98 if target in window else 0.05
                for window in windows
            ])
        return rows

    monkeypatch.setattr(
        claim_verification,
        "_semantic_similarity_matrix",
        fake_similarity,
    )

    assert len(source) > 420
    excerpt = claim_verification._select_relevant_excerpt(
        source,
        [claim],
        claim_verification._terms(claim),
        max_chars=420,
        prefer_semantic=True,
    )

    assert len(observed["queries"]) >= 2
    assert any("neural networks" in query for query in observed["queries"])
    assert any("proprietary" in query or "open-source" in query for query in observed["queries"])
    assert definition in excerpt
    assert classification in excerpt
    assert len(excerpt) <= 420


def test_overview_prompts_forbid_product_background_inference():
    from Backend.rag_system.overview_prompts import (
        OVERVIEW_FINAL_PROMPT,
        OVERVIEW_MAP_PROMPT,
        OVERVIEW_REDUCE_PROMPT,
    )

    map_prompt = OVERVIEW_MAP_PROMPT.messages[0].prompt.template
    reduce_prompt = OVERVIEW_REDUCE_PROMPT.messages[0].prompt.template
    final_prompt = OVERVIEW_FINAL_PROMPT.messages[0].prompt.template

    assert "general industry" in map_prompt
    assert "closed evidence boundary" in reduce_prompt
    assert "product's features" in final_prompt


def test_ar09_english_claim_receives_exact_arabic_source_interpretation(monkeypatch):
    from Backend.rag_system import chain

    video_id = "fAd2nKfrDB8"
    question = "How does the speaker describe the role of sound in guiding perception?"
    claim = (
        "The speaker describes sound as an important compass for our perception "
        "of the world."
    )
    source = (
        "الصوت هو بوصلة مهمة جداً لإدراكنا للعالم. "
        "الصوت بيشيل إشارات عن العالم مكناش هنعرفها بالرؤية لوحدها. "
        "كأن الصوت فعلاً بيغير شكل إللي بنشوفه قدامنا."
    )
    document = Document(
        page_content=source,
        metadata={
            "chunk_id": "ar-perception-1",
            "video_id": video_id,
            "start": 190.0,
            "end": 205.0,
            "language_code": "ar",
        },
    )
    observed = {}

    def fake_assessment(analysis, passages, client, **kwargs):
        observed["passage"] = passages[0]
        return SimpleNamespace(
            diagnostics=SimpleNamespace(
                status=AssessmentRunStatus.COMPLETED,
                error_code=None,
                input_chars=2000,
                input_limit_chars=kwargs["max_input_chars"],
                passage_count=len(passages),
                aspect_count=len(analysis.aspects),
                request_count=1,
                elapsed_ms=1.0,
                input_tokens=100,
                output_tokens=50,
                finish_reason="stop",
                output_chars=120,
                validation_error_code=None,
            ),
            assessments=[
                SimpleNamespace(
                    aspect_id="claim_01",
                    status=EvidenceSupportStatus.SUPPORTED,
                    support_score=0.95,
                    supporting_evidence=(
                        EvidenceReference(video_id, "ar-perception-1", 190.0, 205.0),
                    ),
                )
            ],
            notes=(SimpleNamespace(
                aspect_id="claim_01",
                summary="The registered Arabic caption explicitly describes sound as a compass for perception.",
            ),),
        )

    monkeypatch.setattr(
        claim_verification,
        "assess_evidence_support",
        fake_assessment,
    )
    interpretations = chain._registered_source_interpretations_for_question(
        video_id,
        question,
    )
    result = claim_verification.verify_answer_claims(
        answer=f"1. {claim}",
        question=question,
        video_id=video_id,
        retrieved_results=[(document, 0.49)],
        included_chunk_ids=["ar-perception-1"],
        prompt_visible_context=source,
        client=object(),
        fallback_answer="I couldn't find enough information about that in the video.",
        structured_claims=[
            {
                "text": claim,
                "evidence_chunk_ids": ["ar-perception-1"],
                "is_backup": False,
            }
        ],
        registered_source_interpretations=interpretations,
    )

    passage = observed["passage"]
    assert passage.transcript_language == "ar"
    assert "الصوت هو بوصلة مهمة" in passage.text
    assert any(
        "Sound is an important compass for our perception of the world"
        in item
        for item in passage.registered_interpretations
    )
    assert result["supported_claim_count"] == 1
    assert result["answer"].startswith("1. The speaker describes sound")
    assert result["supported_chunk_ids"] == ["ar-perception-1"]
    assert result["assessment_registered_interpretation_chunk_ids"] == [
        "ar-perception-1"
    ]


def test_ar09_unstructured_claims_reserve_registered_arabic_passage_without_direct_ids(monkeypatch):
    from Backend.rag_system import chain

    video_id = "fAd2nKfrDB8"
    question = "How does the speaker describe the role of sound in guiding perception?"
    first_claim = (
        "The speaker describes sound as an important compass for our perception of the world."
    )
    second_claim = (
        "The speaker explains that sound carries information about the world that vision alone cannot provide."
    )
    mapped_source = (
        "الصوت هو بوصلة مهمة جداً لإدراكنا للعالم. "
        "الصوت بيشيل إشارات عن العالم مكناش هنعرفها بالرؤية لوحدها."
    )
    documents = []
    filler_texts = []
    for index in range(12):
        text = f"يتناول المتحدث مثالاً عاماً رقم {index + 1} عن طبيعة الصوت."
        filler_texts.append(text)
        documents.append(Document(
            page_content=text,
            metadata={
                "chunk_id": f"filler-{index + 1}",
                "video_id": video_id,
                "start": float(index * 20),
                "end": float(index * 20 + 10),
                "language_code": "ar",
            },
        ))

    mapped_document = Document(
        page_content=mapped_source,
        metadata={
            "chunk_id": "ar-perception-mapped",
            "video_id": video_id,
            "start": 190.0,
            "end": 205.0,
            "language_code": "ar",
        },
    )
    retrieved = [(document, 0.7 + index * 0.01) for index, document in enumerate(documents)]
    retrieved.append((mapped_document, 0.49))
    included_ids = [
        *[f"filler-{index + 1}" for index in range(12)],
        "ar-perception-mapped",
    ]
    prompt_context = "\n".join([*filler_texts, mapped_source])
    observed = {}

    def fake_assessment(analysis, passages, client, **kwargs):
        observed["passages"] = tuple(passages)
        references = (
            EvidenceReference(
                video_id,
                "ar-perception-mapped",
                190.0,
                205.0,
            ),
        )
        return SimpleNamespace(
            diagnostics=SimpleNamespace(
                status=AssessmentRunStatus.COMPLETED,
                error_code=None,
                input_chars=4000,
                input_limit_chars=kwargs["max_input_chars"],
                passage_count=len(passages),
                aspect_count=len(analysis.aspects),
                request_count=1,
                elapsed_ms=1.0,
                input_tokens=200,
                output_tokens=100,
                finish_reason="stop",
                output_chars=300,
                validation_error_code=None,
            ),
            assessments=[
                SimpleNamespace(
                    aspect_id=aspect.aspect_id,
                    status=EvidenceSupportStatus.SUPPORTED,
                    support_score=0.95,
                    supporting_evidence=references,
                )
                for aspect in analysis.aspects
            ],
            notes=[
                SimpleNamespace(
                    aspect_id=aspect.aspect_id,
                    summary="The exact Arabic source phrases support the registered English interpretation.",
                )
                for aspect in analysis.aspects
            ],
        )

    monkeypatch.setattr(
        claim_verification,
        "assess_evidence_support",
        fake_assessment,
    )
    answer = f"{first_claim} {second_claim}"
    result = claim_verification.verify_answer_claims(
        answer=answer,
        question=question,
        video_id=video_id,
        retrieved_results=retrieved,
        included_chunk_ids=included_ids,
        prompt_visible_context=prompt_context,
        client=object(),
        fallback_answer="I couldn't find enough information about that in the video.",
        registered_source_interpretations=(
            chain._registered_source_interpretations_for_question(video_id, question)
        ),
    )

    selected_passages = observed["passages"]
    mapped_passage = next(
        passage for passage in selected_passages
        if passage.references[0].chunk_id == "ar-perception-mapped"
    )
    assert len(selected_passages) == claim_verification.MAX_PASSAGES
    assert mapped_passage.transcript_language == "ar"
    assert "الصوت هو بوصلة مهمة" in mapped_passage.text
    assert len(mapped_passage.registered_interpretations) == 2
    assert result["supported_claim_count"] == 2
    assert result["removed_claim_count"] == 0
    assert result["supported_chunk_ids"] == ["ar-perception-mapped"]
    assert result["assessment_registered_interpretation_chunk_ids"] == [
        "ar-perception-mapped"
    ]
    assert result["candidate_claim_manifest"] == []


