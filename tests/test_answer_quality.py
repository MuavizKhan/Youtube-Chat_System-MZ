from types import SimpleNamespace
import json
import re

import pytest
from langchain_core.documents import Document

from Backend.rag_system import chain, claim_verification, overview_core, overview_prompts, overview_summarization
from Backend.rag_system.evidence_assessment import AssessmentRunStatus
from Backend.rag_system.evidence_contracts import EvidenceReference, EvidenceSupportStatus


def make_doc(chunk_id, start, text):
    return Document(
        page_content=text,
        metadata={
            "chunk_id": chunk_id,
            "video_id": "video-1",
            "start": start,
            "end": start + 15,
        },
    )


def test_overview_single_section_returns_only_valid_source_linked_points():
    documents = [
        make_doc(1, 0, "The speaker introduces the topic."),
        make_doc(2, 15, "The speaker explains the main idea."),
    ]

    def generate(prompt):
        return json.dumps({
            "points": [{
                "text": "The video introduces and explains its main topic.",
                "evidence_ids": ["P00001", "P00002"],
            }]
        })

    result = overview_summarization.summarize_video_overview(
        documents=documents,
        question="Summarize this video.",
        generate_text=generate,
    )

    assert result["retrieval_trace"]["route"] == "video_wide_overview"
    assert result["retrieval_trace"]["overview"]["coverage_mode"] == "full_transcript"
    assert "introduces and explains" in result["answer"]
    assert [item[0].metadata["chunk_id"] for item in result["retrieved_results"]] == [1, 2]
    assert [
        item[0].metadata["chunk_id"]
        for item in result["verification_results"]
    ] == [1, 2]
    assert result["generation_trace"]["context_budget"]["verification_chunk_ids"] == [
        "1", "2"
    ]


def test_overview_long_video_uses_chronological_map_reduce_and_reports_sampling():
    documents = [
        make_doc(index, index * 15, f"Transcript segment {index}. " + ("detail " * 110))
        for index in range(1, 102)
    ]
    calls = []

    def generate(prompt):
        calls.append(prompt)
        prompt_text = "\n".join(message.content for message in prompt.to_messages())
        ids = re.findall(r"\bP\d{5}\b", prompt_text)
        assert ids
        selected_id = (
            ids[-1]
            if "Inspect only the closing portion" in prompt_text
            or "Inspect only the final two transcript passages" in prompt_text
            else ids[0]
        )
        return json.dumps({
            "points": [{
                "text": "A supported development in this section.",
                "evidence_ids": [selected_id],
            }]
        })

    result = overview_summarization.summarize_video_overview(
        documents=documents,
        question="Summarize the complete story in 5 pointers.",
        generate_text=generate,
    )

    stats = result["retrieval_trace"]["overview"]
    assert stats["coverage_mode"] == "timeline_stratified"
    assert stats["selected_fraction"] < 1
    assert stats["section_count"] > 1
    assert stats["map_calls"] == stats["section_count"]
    assert len(calls) == stats["map_calls"] + 2
    assert "samples sections across the full timeline" in result["answer"]
    assert len(result["retrieved_results"]) <= stats["selected_document_count"]
    assert stats["section_count"] <= len(result["verification_results"]) <= (
        stats["section_count"] + overview_summarization.MAX_TERMINAL_TAIL_FINDINGS
    )
    assert len(result["verification_results"]) > len(result["retrieved_results"])
    assert stats["section_count"] <= len(
        result["generation_trace"]["context_budget"]["verification_chunk_ids"]
    ) <= stats["section_count"] + overview_summarization.MAX_TERMINAL_TAIL_FINDINGS


@pytest.mark.regression
def test_77_chunk_video_of_about_60k_characters_keeps_full_chronological_coverage():
    documents = [
        make_doc(
            index,
            (index - 1) * 45,
            f"Transcript segment {index}. " + ("context " * 95),
        )
        for index in range(1, 78)
    ]
    calls = []

    def generate(prompt):
        calls.append(prompt)
        prompt_text = "\n".join(
            message.content for message in prompt.to_messages()
        )
        ids = re.findall(r"\bP\d{5}\b", prompt_text)
        assert ids
        selected_id = (
            ids[-1]
            if "Inspect only the closing portion" in prompt_text
            or "Inspect only the final two transcript passages" in prompt_text
            else ids[0]
        )
        return json.dumps({
            "points": [{
                "text": "A chronological development in this part of the video.",
                "evidence_ids": [selected_id],
            }]
        })

    result = overview_summarization.summarize_video_overview(
        documents=documents,
        question="Summarize this entire video chronologically.",
        generate_text=generate,
    )

    stats = result["retrieval_trace"]["overview"]
    assert stats["coverage_mode"] == "full_transcript"
    assert stats["indexed_document_count"] == 77
    assert stats["selected_document_count"] == 77
    assert stats["selected_fraction"] == 1.0
    assert stats["section_count"] <= overview_core.MAX_SECTIONS
    assert stats["map_calls"] == stats["section_count"]
    assert len(calls) == stats["map_calls"] + 2
    assert stats["selected_source_chars"] == stats["indexed_source_chars"]


def test_overview_adaptively_samples_when_uneven_chunks_exceed_section_limit():
    # This transcript exceeds the 80,000-character source budget and contains
    # uneven chunks. Even after the initial timeline sample, four early timeline
    # bins retain enough large chunks to exceed the 12,000-character section
    # cap. The overview must sample more coarsely instead of falling back to
    # sparse similarity retrieval.
    documents = [
        make_doc(
            index,
            index * 15,
            (
                "Opening development " + ("x" * (6000 - len("Opening development")))
                if index <= 12
                else "Later development " + ("y" * (2000 - len("Later development")))
            ),
        )
        for index in range(1, 25)
    ]
    calls = []

    def generate(prompt):
        calls.append(prompt)
        prompt_text = "\n".join(message.content for message in prompt.to_messages())
        evidence_ids = re.findall(r"\bP\d{5}\b", prompt_text)
        assert evidence_ids
        return json.dumps({
            "points": [{
                "text": "A transcript-supported development.",
                "evidence_ids": [evidence_ids[0]],
            }]
        })

    result = overview_summarization.summarize_video_overview(
        documents=documents,
        question="Summarize this entire video chronologically.",
        generate_text=generate,
    )

    stats = result["retrieval_trace"]["overview"]
    assert stats["coverage_mode"] == "timeline_stratified"
    assert stats["section_limit_sampling"] is True
    assert stats["selected_document_count"] < len(documents)
    assert stats["selected_fraction"] < 1
    assert 1 <= stats["section_count"] <= overview_core.MAX_SECTIONS
    assert stats["map_calls"] == stats["section_count"]
    assert len(calls) == stats["map_calls"] + 3
    assert "samples sections across the full timeline" in result["answer"]


def test_parse_points_accepts_one_valid_json_payload_with_model_wrapping_text():
    payload = {
        "points": [{
            "text": "The speaker introduces the topic.",
            "evidence_ids": ["P00001"],
        }]
    }
    raw = (
        "Here is the requested response:\n"
        "```json\n"
        + json.dumps(payload)
        + "\n```\n"
        "The response is complete."
    )

    result = overview_core.parse_points(
        raw,
        allowed_ids={"P00001"},
        limit=3,
    )

    assert result == payload["points"]


def test_parse_points_rejects_multiple_ambiguous_json_payloads():
    payload = {
        "points": [{
            "text": "The speaker introduces the topic.",
            "evidence_ids": ["P00001"],
        }]
    }
    raw = json.dumps(payload) + "\n" + json.dumps(payload)

    with pytest.raises(overview_core.OverviewError, match="multiple ambiguous"):
        overview_core.parse_points(
            raw,
            allowed_ids={"P00001"},
            limit=3,
        )


def test_overview_rejects_model_invented_evidence_ids():
    with pytest.raises(overview_summarization.OverviewError):
        overview_summarization.summarize_video_overview(
            documents=[make_doc(1, 0, "A transcript statement.")],
            question="Summarize this video.",
            generate_text=lambda _prompt: json.dumps({
                "points": [{"text": "Unsupported.", "evidence_ids": ["P99999"]}]
            }),
        )


def test_claim_splitter_removes_timestamp_footer_and_preserves_bullets():
    claims = claim_verification.split_answer_claims(
        "1. The speaker introduces the project.\n"
        "2. The project has three stages.\n"
        "Relevant timestamps: 00:10–00:30"
    )
    assert claims == [
        "The speaker introduces the project.",
        "The project has three stages.",
    ]


@pytest.mark.parametrize(
    "answer,question",
    [
        ("The event occurred in 1997.", "When did it happen?"),
        ("Grand Terror Auto is the expanded name of GTA.", "What is GTA?"),
        ("The study included 35 participants.", "What study was mentioned?"),
        ("One supported point. Another supported point.", "What happened?"),
    ],
)
def test_fact_sensitive_or_compound_answers_require_audit(answer, question):
    assert claim_verification.should_verify_answer(answer, question)


def test_simple_short_answer_does_not_add_a_verification_call():
    assert not claim_verification.should_verify_answer("It is a vibration plate.", "What is it?")


def test_completed_claim_audit_removes_unsupported_claim_and_filters_to_supporting_chunks(monkeypatch):
    documents = [
        (make_doc(1, 0, "The speaker describes a study with 35 participants."), 0.1),
        (make_doc(2, 15, "The speaker mentions a company promotion."), 0.2),
    ]

    def fake_assessment(analysis, passages, client, **kwargs):
        assert len(analysis.aspects) == 2
        assert len(passages) == 2
        assert {ref.chunk_id for passage in passages for ref in passage.references} == {"1", "2"}
        return SimpleNamespace(
            diagnostics=SimpleNamespace(status=AssessmentRunStatus.COMPLETED, error_code=None),
            assessments=[
                SimpleNamespace(
                    aspect_id="claim_01",
                    status=EvidenceSupportStatus.SUPPORTED,
                    supporting_evidence=(EvidenceReference("video-1", "1", 0, 15),),
                ),
                SimpleNamespace(
                    aspect_id="claim_02",
                    status=EvidenceSupportStatus.MISSING,
                    supporting_evidence=(),
                ),
            ],
        )

    monkeypatch.setattr(claim_verification, "assess_evidence_support", fake_assessment)
    result = claim_verification.verify_answer_claims(
        answer="1. The video describes a study with 35 participants.\n"
              "2. The company promotion is proven effective.",
        question="What does the video say about the study and promotion?",
        video_id="video-1",
        retrieved_results=documents,
        included_chunk_ids=["1", "2"],
        prompt_visible_context=(
            "The speaker describes a study with 35 participants. "
            "The speaker mentions a company promotion."
        ),
        client=object(),
        fallback_answer="I couldn't find enough information about that in the video.",
    )

    assert result["status"] == "completed"
    assert result["supported_claim_count"] == 1
    assert result["removed_claim_count"] == 1
    assert "study with 35 participants" in result["answer"]
    assert "proven effective" not in result["answer"]
    assert result["supported_chunk_ids"] == ["1"]


def test_claim_audit_does_not_call_unseen_retrieval_candidates(monkeypatch):
    documents = [
        (make_doc(1, 0, "Evidence in the generation prompt."), 0.1),
        (make_doc(2, 15, "Candidate not included in generation."), 0.2),
    ]
    seen = {}

    def fake_assessment(analysis, passages, client, **kwargs):
        seen["references"] = [
            ref.chunk_id for passage in passages for ref in passage.references
        ]
        return SimpleNamespace(
            diagnostics=SimpleNamespace(status=AssessmentRunStatus.COMPLETED, error_code=None),
            assessments=[
                SimpleNamespace(
                    aspect_id="claim_01",
                    status=EvidenceSupportStatus.SUPPORTED,
                    supporting_evidence=(EvidenceReference("video-1", "1", 0, 15),),
                ),
                SimpleNamespace(
                    aspect_id="claim_02",
                    status=EvidenceSupportStatus.MISSING,
                    supporting_evidence=(),
                ),
            ],
        )

    monkeypatch.setattr(claim_verification, "assess_evidence_support", fake_assessment)
    claim_verification.verify_answer_claims(
        answer="The first fact is supported. The second fact is not supported.",
        question="Explain the result.",
        video_id="video-1",
        retrieved_results=documents,
        included_chunk_ids=["1"],
        prompt_visible_context="Evidence in the generation prompt.",
        client=object(),
        fallback_answer="I couldn't find enough information about that in the video.",
    )
    assert seen["references"] == ["1"]


def test_claim_audit_uses_only_exact_text_visible_in_prompt(monkeypatch):
    hidden_tail = (
        "The introduction describes the subject in broad terms. "
        + ("The opening details repeat the general background. " * 5)
        + "The actual release date was 1997."
    )
    document = make_doc(3, 30, hidden_tail)
    prompt_excerpt = hidden_tail[:115]
    observed = {}

    def fake_assessment(analysis, passages, client, **kwargs):
        observed["texts"] = [passage.text for passage in passages]
        return SimpleNamespace(
            diagnostics=SimpleNamespace(status=AssessmentRunStatus.COMPLETED, error_code=None),
            assessments=[
                SimpleNamespace(
                    aspect_id="claim_01",
                    status=EvidenceSupportStatus.MISSING,
                    supporting_evidence=(),
                ),
            ],
        )

    monkeypatch.setattr(claim_verification, "assess_evidence_support", fake_assessment)
    result = claim_verification.verify_answer_claims(
        answer="The actual release date was 1997.",
        question="When did it first release?",
        video_id="video-1",
        retrieved_results=[(document, 0.1)],
        included_chunk_ids=["3"],
        prompt_visible_context=prompt_excerpt,
        client=object(),
        fallback_answer="I couldn't find enough information about that in the video.",
    )

    assert observed["texts"]
    assert "1997" not in " ".join(observed["texts"])
    assert result["removed_claim_count"] == 1
    assert result["supported_chunk_ids"] == []





def test_claim_audit_uses_exact_prompt_visible_caption_metadata_when_chunk_text_differs(monkeypatch):
    caption_text = (
        "Kingfisher Airlines offered premium seating and in-flight dining."
    )
    document = Document(
        page_content="The flattened indexed chunk has a different text representation.",
        metadata={
            "chunk_id": 52,
            "video_id": "video-1",
            "start": 10.0,
            "end": 14.0,
            "language_code": "en",
            "transcript_segments": [
                {
                    "segment_id": 7,
                    "start": 10.0,
                    "end": 14.0,
                    "text": caption_text,
                }
            ],
        },
    )
    prompt_context = (
        "[SOURCE 1]\n"
        "Video ID: video-1\n"
        "Transcript caption segments in chronological order:\n"
        f"- [00:10–00:14] {caption_text}"
    )
    observed = {}

    def fake_assessment(analysis, passages, client, **kwargs):
        observed["passages"] = passages
        return SimpleNamespace(
            diagnostics=SimpleNamespace(
                status=AssessmentRunStatus.COMPLETED,
                error_code=None,
            ),
            assessments=[
                SimpleNamespace(
                    aspect_id="claim_01",
                    status=EvidenceSupportStatus.SUPPORTED,
                    supporting_evidence=(
                        EvidenceReference("video-1", "52", 10, 14),
                    ),
                ),
            ],
        )

    monkeypatch.setattr(
        claim_verification,
        "assess_evidence_support",
        fake_assessment,
    )
    result = claim_verification.verify_answer_claims(
        answer=caption_text,
        question="What amenities did the airline offer?",
        video_id="video-1",
        retrieved_results=[(document, 0.1)],
        included_chunk_ids=["52"],
        prompt_visible_context=prompt_context,
        client=object(),
        fallback_answer="I couldn't find enough information about that in the video.",
    )

    assert len(observed["passages"]) == 1
    assert caption_text in observed["passages"][0].text
    assert [
        reference.chunk_id
        for reference in observed["passages"][0].references
    ] == ["52"]
    assert result["status"] == "completed"
    assert result["supported_chunk_ids"] == ["52"]


def test_claim_audit_does_not_trust_caption_metadata_without_visible_timestamp_row(monkeypatch):
    caption_text = (
        "Kingfisher Airlines offered premium seating and in-flight dining."
    )
    document = Document(
        page_content="The flattened indexed chunk has a different text representation.",
        metadata={
            "chunk_id": 53,
            "video_id": "video-1",
            "start": 10.0,
            "end": 14.0,
            "language_code": "en",
            "transcript_segments": [
                {
                    "segment_id": 8,
                    "start": 10.0,
                    "end": 14.0,
                    "text": caption_text,
                }
            ],
        },
    )

    def unexpected_assessment(*args, **kwargs):
        raise AssertionError("Unshown caption metadata must not reach evidence assessment.")

    monkeypatch.setattr(
        claim_verification,
        "assess_evidence_support",
        unexpected_assessment,
    )
    result = claim_verification.verify_answer_claims(
        answer=caption_text,
        question="What amenities did the airline offer?",
        video_id="video-1",
        retrieved_results=[(document, 0.1)],
        included_chunk_ids=["53"],
        prompt_visible_context=caption_text,
        client=object(),
        fallback_answer="I couldn't find enough information about that in the video.",
    )

    assert result["status"] == "no_prompt_visible_evidence"
    assert result["supported_chunk_ids"] == []


def test_claim_audit_verifies_twenty_one_overview_candidates_in_three_bounded_batches(monkeypatch):
    documents = [
        make_doc(
            index,
            index * 60,
            f"The transcript directly describes independent event number {index}.",
        )
        for index in range(1, 22)
    ]
    claims = [
        {
            "text": f"The speaker describes independent event number {index}.",
            "evidence_chunk_ids": [str(index)],
            "is_backup": index > 7,
        }
        for index in range(1, 22)
    ]
    observed_batches = []

    def fake_assessment(analysis, passages, client, **kwargs):
        chunk_ids = [
            passage.references[0].chunk_id
            for passage in passages
        ]
        observed_batches.append({
            "aspect_count": len(analysis.aspects),
            "chunk_ids": chunk_ids,
        })
        return SimpleNamespace(
            diagnostics=SimpleNamespace(
                status=AssessmentRunStatus.COMPLETED,
                error_code=None,
                input_chars=1000,
                input_limit_chars=8000,
                passage_count=len(passages),
                aspect_count=len(analysis.aspects),
                request_count=1,
                elapsed_ms=10.0,
                input_tokens=100,
                output_tokens=100,
                finish_reason="stop",
                output_chars=100,
                validation_error_code=None,
            ),
            assessments=[
                SimpleNamespace(
                    aspect_id=aspect.aspect_id,
                    status=EvidenceSupportStatus.SUPPORTED,
                    supporting_evidence=(passages[index].references[0],),
                )
                for index, aspect in enumerate(analysis.aspects)
            ],
        )

    monkeypatch.setattr(
        claim_verification,
        "assess_evidence_support",
        fake_assessment,
    )
    result = claim_verification.verify_answer_claims(
        answer="\n".join(
            f"{index}. The speaker describes independent event number {index}."
            for index in range(1, 11)
        ),
        question="Summarize the full video.",
        video_id="video-1",
        retrieved_results=[
            (document, float(index))
            for index, document in enumerate(documents)
        ],
        included_chunk_ids=[str(index) for index in range(1, 22)],
        prompt_visible_context="\n".join(
            document.page_content for document in documents
        ),
        client=object(),
        fallback_answer="I couldn't find enough information about that in the video.",
        structured_claims=claims,
    )

    assert [item["aspect_count"] for item in observed_batches] == [8, 8, 5]
    assert [item["chunk_ids"] for item in observed_batches] == [
        [str(index) for index in range(1, 9)],
        [str(index) for index in range(9, 17)],
        [str(index) for index in range(17, 22)],
    ]
    assert result["status"] == "completed"
    assert result["claim_count"] == 21
    assert result["truncated_claim_count"] == 0
    assert result["assessment_batch_count"] == 3
    assert result["supported_claim_count"] == 21
    assert set(result["supported_chunk_ids"]) == {
        str(index) for index in range(1, 22)
    }

def test_unstructured_answer_claims_keep_the_existing_fourteen_claim_ceiling(monkeypatch):
    documents = [
        make_doc(
            index,
            index * 60,
            f"The transcript directly describes independent event number {index}.",
        )
        for index in range(1, 16)
    ]
    observed_batches = []

    def fake_assessment(analysis, passages, client, **kwargs):
        observed_batches.append(len(analysis.aspects))
        return SimpleNamespace(
            diagnostics=SimpleNamespace(
                status=AssessmentRunStatus.COMPLETED,
                error_code=None,
                input_chars=1000,
                input_limit_chars=8000,
                passage_count=len(passages),
                aspect_count=len(analysis.aspects),
                request_count=1,
                elapsed_ms=10.0,
                input_tokens=100,
                output_tokens=100,
                finish_reason="stop",
                output_chars=100,
                validation_error_code=None,
            ),
            assessments=[
                SimpleNamespace(
                    aspect_id=aspect.aspect_id,
                    status=EvidenceSupportStatus.SUPPORTED,
                    supporting_evidence=(passages[index].references[0],),
                )
                for index, aspect in enumerate(analysis.aspects)
            ],
        )

    monkeypatch.setattr(
        claim_verification,
        "assess_evidence_support",
        fake_assessment,
    )
    result = claim_verification.verify_answer_claims(
        answer="\n".join(
            f"{index}. The speaker describes independent event number {index}."
            for index in range(1, 16)
        ),
        question="List the developments described in the video.",
        video_id="video-1",
        retrieved_results=[
            (document, float(index))
            for index, document in enumerate(documents)
        ],
        included_chunk_ids=[str(index) for index in range(1, 16)],
        prompt_visible_context="\n".join(
            document.page_content for document in documents
        ),
        client=object(),
        fallback_answer="I couldn't find enough information about that in the video.",
    )

    assert observed_batches == [8, 6]
    assert result["status"] == "completed"
    assert result["claim_count"] == 14
    assert result["truncated_claim_count"] == 1
    assert result["assessment_batch_count"] == 2
    assert result["supported_claim_count"] == 14


def test_overview_claim_audit_keeps_each_point_bound_to_its_own_visible_evidence(monkeypatch):
    documents = [
        make_doc(index, index * 60, f"General transcript context {index}.")
        for index in range(1, 15)
    ]
    documents[12].page_content = (
        "During the final act, a blue lantern is carried across the stage."
    )
    documents[13].page_content = (
        "In the closing interview, the speaker describes a quiet garden next to the old station."
    )
    visible_context = "\n".join(document.page_content for document in documents)
    observed = {}

    def fake_assessment(analysis, passages, client, **kwargs):
        observed["passages"] = {
            reference.chunk_id: passage.text
            for passage in passages
            for reference in passage.references
        }
        return SimpleNamespace(
            diagnostics=SimpleNamespace(
                status=AssessmentRunStatus.COMPLETED,
                error_code=None,
                input_chars=1000,
                input_limit_chars=8000,
                passage_count=len(passages),
                aspect_count=len(analysis.aspects),
                request_count=1,
                elapsed_ms=10.0,
                input_tokens=100,
                output_tokens=100,
                finish_reason="stop",
                output_chars=100,
                validation_error_code=None,
            ),
            assessments=[
                SimpleNamespace(
                    aspect_id="claim_01",
                    status=EvidenceSupportStatus.SUPPORTED,
                    supporting_evidence=(EvidenceReference("video-1", "13", 780, 795),),
                ),
                SimpleNamespace(
                    aspect_id="claim_02",
                    status=EvidenceSupportStatus.SUPPORTED,
                    supporting_evidence=(EvidenceReference("video-1", "14", 840, 855),),
                ),
            ],
        )

    monkeypatch.setattr(claim_verification, "assess_evidence_support", fake_assessment)
    result = claim_verification.verify_answer_claims(
        answer=(
            "1. The presenter mentions a light source being moved through the performance space.\n"
            "2. The final conversation includes a description of a tranquil outdoor space by a railway building."
        ),
        question="Summarize the final part of this video.",
        video_id="video-1",
        retrieved_results=[(document, float(index)) for index, document in enumerate(documents)],
        included_chunk_ids=[str(index) for index in range(1, 15)],
        prompt_visible_context=visible_context,
        client=object(),
        fallback_answer="I couldn't find enough information about that in the video.",
        structured_claims=[
            {"text": "The presenter mentions a light source being moved through the performance space.", "evidence_chunk_ids": ["13"]},
            {"text": "The final conversation includes a description of a tranquil outdoor space by a railway building.", "evidence_chunk_ids": ["14"]},
        ],
    )

    assert list(observed["passages"])[:2] == ["13", "14"]
    assert "blue lantern" in observed["passages"]["13"].casefold()
    assert "quiet garden" in observed["passages"]["14"].casefold()
    assert result["status"] == "completed"
    assert result["supported_claim_count"] == 2
    assert result["assessment_selected_chunk_ids"][:2] == ["13", "14"]

def test_sampling_disclosure_is_not_a_transcript_claim_and_survives_verification(monkeypatch):
    document = make_doc(7, 60, "The speaker introduces the community project.")
    observed = {}

    def fake_assessment(analysis, passages, client, **kwargs):
        observed["claims"] = [aspect.description for aspect in analysis.aspects]
        assert len(passages) == 1
        return SimpleNamespace(
            diagnostics=SimpleNamespace(
                status=AssessmentRunStatus.COMPLETED,
                error_code=None,
            ),
            assessments=[
                SimpleNamespace(
                    aspect_id="claim_01",
                    status=EvidenceSupportStatus.SUPPORTED,
                    supporting_evidence=(
                        EvidenceReference("video-1", "7", 60, 75),
                    ),
                )
            ],
        )

    monkeypatch.setattr(
        claim_verification,
        "assess_evidence_support",
        fake_assessment,
    )
    answer = (
        overview_summarization.OVERVIEW_SAMPLING_DISCLOSURE
        + "\n\n1. The speaker introduces the community project."
    )
    result = claim_verification.verify_answer_claims(
        answer=answer,
        question="What does the speaker say about the source?",
        video_id="video-1",
        retrieved_results=[(document, 0.0)],
        included_chunk_ids=["7"],
        prompt_visible_context=document.page_content,
        client=object(),
        fallback_answer="I couldn't find enough information about that in the video.",
    )

    assert observed["claims"] == ["The speaker introduces the community project."]
    assert result["supported_claim_count"] == 1
    assert overview_summarization.OVERVIEW_SAMPLING_DISCLOSURE in result["answer"]


def test_overview_rejects_documents_from_multiple_videos():
    first = make_doc(1, 0, "First video's transcript.")
    second = Document(
        page_content="Second video's transcript.",
        metadata={
            "chunk_id": 2,
            "video_id": "video-2",
            "start": 15,
            "end": 30,
        },
    )
    with pytest.raises(overview_summarization.OverviewError, match="exactly one video"):
        overview_summarization.summarize_video_overview(
            documents=[first, second],
            question="Summarize this video.",
            generate_text=lambda _prompt: json.dumps({
                "points": [{"text": "Unsupported.", "evidence_ids": ["P00001"]}]
            }),
        )




def test_single_section_overview_reserves_verified_alternatives_for_short_videos():
    documents = [
        make_doc(1, 0, "The speaker introduces the first subject."),
        make_doc(2, 15, "The speaker gives a separate middle example."),
        make_doc(3, 30, "The speaker reaches a distinct conclusion."),
        make_doc(4, 45, "The speaker adds one final practical detail."),
    ]
    observed = {}

    def generate(prompt):
        prompt_text = "\n".join(message.content for message in prompt.to_messages())
        observed["maximum_points"] = re.search(
            r"Maximum points: (\d+)",
            prompt_text,
        ).group(1)
        return json.dumps({
            "points": [
                {
                    "text": "The host introduces an urban gardening project.",
                    "evidence_ids": ["P00001"],
                },
                {
                    "text": "A guest compares hydroponics with soil growing.",
                    "evidence_ids": ["P00002"],
                },
                {
                    "text": "A storm damages the greenhouse roof.",
                    "evidence_ids": ["P00003"],
                },
                {
                    "text": "The discussion ends with a plan to rebuild the greenhouse.",
                    "evidence_ids": ["P00004"],
                },
            ]
        })

    result = overview_summarization.summarize_video_overview(
        documents=documents,
        question="Summarize this video in one point.",
        generate_text=generate,
        requested_points=1,
    )

    stats = result["retrieval_trace"]["overview"]
    assert stats["section_count"] == 1
    assert observed["maximum_points"] == str(
        1 + overview_summarization.MAX_BACKUP_POINTS_PER_BUCKET
    )
    assert stats["returned_point_count"] == 1
    assert stats["single_section_backup_candidate_count"] == 2
    assert stats["backup_candidate_point_count"] == 2
    assert len(result["verification_claims"]) == 3
    assert result["verification_claims"][0]["is_backup"] is False
    assert all(item["is_backup"] for item in result["verification_claims"][1:])
    assert len(result["verification_results"]) == 3
    assert [
        pair[0].metadata["chunk_id"]
        for pair in result["verification_results"]
    ] == [1, 2, 3]
    assert result["verification_claims"][0]["evidence_chunk_ids"] == ["1"]

def test_overview_can_skip_empty_timeline_section_without_fabricating_points():
    documents = [
        make_doc(1, 0, "Opening context. " + ("opening detail " * 500)),
        make_doc(2, 300, "Later important development. " + ("later detail " * 500)),
    ]
    calls = []

    def generate(prompt):
        calls.append(prompt)
        prompt_text = "\n".join(message.content for message in prompt.to_messages())
        if "Recover transcript findings for an uncovered chronological interval" in prompt_text:
            return json.dumps({"points": []})
        if len(calls) == 1:
            return json.dumps({"points": []})
        identifiers = re.findall(r"\bP\d{5}\b", prompt_text)
        return json.dumps({
            "points": [{
                "text": "The later section contains a supported development.",
                "evidence_ids": [identifiers[0]],
            }]
        })

    result = overview_summarization.summarize_video_overview(
        documents=documents,
        question="Summarize the complete video.",
        generate_text=generate,
    )

    assert len(calls) == 5
    assert "later section" in result["answer"]
    assert [pair[0].metadata["chunk_id"] for pair in result["retrieved_results"]] == [2]
    recovery = result["retrieval_trace"]["overview"]["uncovered_bucket_recovery"]
    assert recovery["status"] == "incomplete"
    assert recovery["buckets"]["1"]["finding_count"] == 0
    assert recovery["buckets"]["1"]["attempted_batch_count"] == 1
    assert recovery["buckets"]["1"]["source_chunk_ids"] == ["1"]


def test_claim_audit_fails_open_with_explicit_diagnostic_on_provider_error(monkeypatch):
    document = make_doc(4, 45, "The speaker describes an event with several details.")

    def fail_assessment(*args, **kwargs):
        raise RuntimeError("provider unavailable")

    monkeypatch.setattr(claim_verification, "assess_evidence_support", fail_assessment)
    original = "The speaker describes an event. The event had three stages."
    result = claim_verification.verify_answer_claims(
        answer=original,
        question="Summarize what happened.",
        video_id="video-1",
        retrieved_results=[(document, 0.1)],
        included_chunk_ids=["4"],
        prompt_visible_context=document.page_content,
        client=object(),
        fallback_answer="I couldn't find enough information about that in the video.",
    )

    assert result["answer"] == original
    assert result["status"] == "provider_error"
    assert result["error_code"] == "unexpected_assessment_error"
    assert result["removed_claim_count"] == 0


def test_claim_audit_exposes_sanitized_assessment_response_diagnostics(monkeypatch):
    document = make_doc(6, 90, "The speaker describes an event with several details.")
    diagnostics = SimpleNamespace(
        status=claim_verification.AssessmentRunStatus.INVALID_RESPONSE,
        error_code="invalid_assessment_response",
        input_chars=7902,
        input_limit_chars=8000,
        passage_count=12,
        aspect_count=7,
        request_count=3,
        elapsed_ms=18432.5,
        input_tokens=5200,
        output_tokens=900,
        finish_reason="length",
        output_chars=3600,
        validation_error_code="invalid_json",
        retry_after_seconds=17.0,
    )

    def fake_assessment(*args, **kwargs):
        return SimpleNamespace(diagnostics=diagnostics)

    monkeypatch.setattr(claim_verification, "assess_evidence_support", fake_assessment)
    result = claim_verification.verify_answer_claims(
        answer="The speaker describes an event. The event had three stages.",
        question="Summarize what happened.",
        video_id="video-1",
        retrieved_results=[(document, 0.1)],
        included_chunk_ids=["6"],
        prompt_visible_context=document.page_content,
        client=object(),
        fallback_answer="I couldn't find enough information about that in the video.",
    )

    assert result["status"] == "invalid_response"
    assert result["assessment_validation_error_code"] == "invalid_json"
    assert result["assessment_finish_reason"] == "length"
    assert result["assessment_output_chars"] == 3600
    assert result["assessment_output_tokens"] == 900
    assert result["assessment_elapsed_ms"] == 18432.5
    assert result["retry_after_seconds"] == 17.0
    assert result["answer"] == "The speaker describes an event. The event had three stages."


def test_claim_audit_verifies_ten_claims_in_bounded_batches(monkeypatch):
    document = make_doc(5, 60, "The speaker provides a long series of independent facts. " * 20)
    observed_batches = []

    def fake_assessment(analysis, passages, client, **kwargs):
        observed_batches.append(len(analysis.aspects))
        return SimpleNamespace(
            diagnostics=SimpleNamespace(
                status=AssessmentRunStatus.COMPLETED,
                error_code=None,
                input_chars=1000,
                input_limit_chars=8000,
                passage_count=len(passages),
                aspect_count=len(analysis.aspects),
                request_count=1,
                elapsed_ms=10.0,
                input_tokens=100,
                output_tokens=100,
                finish_reason="stop",
                output_chars=100,
                validation_error_code=None,
            ),
            assessments=[
                SimpleNamespace(
                    aspect_id=f"claim_{index:02d}",
                    status=EvidenceSupportStatus.SUPPORTED,
                    supporting_evidence=(EvidenceReference("video-1", "5", 60, 75),),
                )
                for index in range(1, len(analysis.aspects) + 1)
            ],
        )

    monkeypatch.setattr(claim_verification, "assess_evidence_support", fake_assessment)
    answer = "\n".join(f"{index}. Supported independent statement {index}." for index in range(1, 11))
    result = claim_verification.verify_answer_claims(
        answer=answer,
        question="Summarize the key facts.",
        video_id="video-1",
        retrieved_results=[(document, 0.1)],
        included_chunk_ids=["5"],
        prompt_visible_context=document.page_content,
        client=object(),
        fallback_answer="I couldn't find enough information about that in the video.",
    )

    assert observed_batches == [8, 2]
    assert result["assessment_batch_count"] == 2
    assert result["claim_count"] == 10
    assert result["truncated_claim_count"] == 0
    assert result["supported_claim_count"] == 10
    assert "Supported independent statement 10" in result["answer"]
    assert "verification limit" not in result["answer"]



def test_overview_fills_underproduced_reducer_from_chronological_map_findings():
    documents = [
        make_doc(
            index,
            index * 120,
            f"Distinct section {index} describes a separate event. " + (f"detail-{index} " * 750),
        )
        for index in range(1, 7)
    ]
    map_calls = 0

    def generate(prompt):
        nonlocal map_calls
        prompt_text = "\n".join(message.content for message in prompt.to_messages())
        if "Inspect only the closing portion" in prompt_text:
            evidence_ids = re.findall(r"\bP\d{5}\b", prompt_text)
            assert evidence_ids
            return json.dumps({
                "points": [{
                    "text": "Distinct section 6 describes a separate event.",
                    "evidence_ids": [evidence_ids[-1]],
                }]
            })

        if "Section findings:" in prompt_text:
            return json.dumps({
                "points": [{
                    "text": "Distinct section 1 describes a separate event.",
                    "evidence_ids": ["P00001"],
                }]
            })

        map_calls += 1
        section_match = re.search(r"Chronological section (\d+) of", prompt_text)
        assert section_match
        section_number = int(section_match.group(1))
        evidence_id = re.search(r"\[(P\d{5})\]", prompt_text).group(1)
        return json.dumps({
            "points": [{
                "text": f"Distinct section {section_number} describes a separate event.",
                "evidence_ids": [evidence_id],
            }]
        })

    result = overview_summarization.summarize_video_overview(
        documents=documents,
        question="Summarize this video in 5 pointers.",
        generate_text=generate,
    )

    stats = result["retrieval_trace"]["overview"]
    assert stats["section_count"] == 6
    assert stats["reducer_returned_point_count"] == 1
    assert stats["map_fallback_points_added"] == 4
    assert stats["returned_point_count"] == 5
    assert stats["point_count_satisfied"] is True
    assert map_calls == 6
    assert [pair[0].metadata["chunk_id"] for pair in result["retrieved_results"]] == [1, 2, 3, 5, 6]
    assert stats["timeline_coverage"]["covered_buckets"] == [1, 2, 3, 4, 5]
    assert stats["timeline_coverage"]["missing_buckets"] == []
    assert stats["map_finding_count"] == 6
    assert stats["map_section_point_counts"] == [1, 1, 1, 1, 1, 1]
    assert stats["map_finding_timeline_coverage"]["missing_buckets"] == []
    assert len(result["verification_claims"]) == 6
    assert result["verification_claims"][-1]["is_backup"] is True
    assert stats["backup_candidate_point_count"] == 1
    assert result["verification_claims"][0]["evidence_chunk_ids"] == ["1"]


def test_overview_response_format_uses_strict_schema_for_gpt_oss():
    response_format = overview_prompts.overview_response_format_for_model(
        "openai/gpt-oss-20b"
    )

    assert response_format["type"] == "json_schema"
    schema = response_format["json_schema"]
    assert schema["strict"] is True
    assert schema["schema"]["required"] == ["points"]
    assert schema["schema"]["additionalProperties"] is False
    point_schema = schema["schema"]["properties"]["points"]["items"]
    assert point_schema["required"] == ["text", "evidence_ids"]
    assert point_schema["additionalProperties"] is False


def test_overview_response_format_uses_json_mode_for_other_groq_models():
    assert overview_prompts.overview_response_format_for_model(
        "llama-3.3-70b-versatile"
    ) == {"type": "json_object"}


def test_generate_with_groq_forwards_requested_response_format(monkeypatch):
    expected_answer = json.dumps({"points": []})
    captured = {}
    response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                finish_reason="stop",
                message=SimpleNamespace(content=expected_answer),
            )
        ],
        usage=SimpleNamespace(
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
        ),
    )

    class FakeCompletions:
        def create(self, **kwargs):
            captured.update(kwargs)
            return response

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=FakeCompletions())
    )
    prompt_value = SimpleNamespace(
        messages=[
            SimpleNamespace(type="system", content="Return JSON only."),
            SimpleNamespace(type="human", content="Summarize this section."),
        ]
    )
    response_format = overview_prompts.overview_response_format_for_model(
        "openai/gpt-oss-20b"
    )
    monkeypatch.setattr(chain, "GROQ_MAX_RETRIES", 0)

    answer = chain.generate_with_groq(
        client=client,
        prompt_value=prompt_value,
        response_format=response_format,
    )

    assert answer == expected_answer
    assert captured["response_format"] == response_format
    assert captured["max_completion_tokens"] == chain.GROQ_MAX_TOKENS
    assert captured["model"] == chain.GROQ_MODEL_ID


def test_generate_with_groq_downgrades_once_after_json_schema_validation_error(monkeypatch):
    expected_answer = json.dumps({
        "points": [{
            "text": "The speaker introduces the central topic.",
            "evidence_ids": ["P00001"],
        }]
    })
    response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                finish_reason="stop",
                message=SimpleNamespace(content=expected_answer),
            )
        ],
        usage=SimpleNamespace(
            prompt_tokens=10,
            completion_tokens=12,
            total_tokens=22,
        ),
    )
    captured_formats = []

    class JsonValidationError(Exception):
        status_code = 400
        body = {"error": {"code": "json_validate_failed"}}

    class FakeCompletions:
        def create(self, **kwargs):
            captured_formats.append(kwargs.get("response_format"))
            if len(captured_formats) == 1:
                raise JsonValidationError("Groq rejected strict JSON generation.")
            return response

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=FakeCompletions())
    )
    prompt_value = SimpleNamespace(
        messages=[
            SimpleNamespace(type="system", content="Return JSON only."),
            SimpleNamespace(type="human", content="Summarize this section."),
        ]
    )
    strict_format = overview_prompts.overview_response_format_for_model(
        "openai/gpt-oss-20b"
    )
    monkeypatch.setattr(chain, "GROQ_MAX_RETRIES", 0)

    answer = chain.generate_with_groq(
        client=client,
        prompt_value=prompt_value,
        response_format=strict_format,
    )

    assert answer == expected_answer
    assert captured_formats == [
        strict_format,
        overview_prompts.OVERVIEW_JSON_OBJECT_RESPONSE_FORMAT,
    ]


def test_explicit_overview_failure_does_not_fall_back_to_top_k_rag(monkeypatch):
    class ForbiddenRagFallback:
        def invoke(self, payload):
            pytest.fail(
                "A failed whole-video overview must not invoke targeted top-k RAG."
            )

    monkeypatch.setattr(chain, "LLM_PROVIDER", "groq")
    monkeypatch.setattr(chain, "extract_video_id", lambda _value: "video-1")
    monkeypatch.setattr(chain, "load_ready_index", lambda _video_id: object())
    monkeypatch.setattr(chain, "create_llm_client", lambda: object())
    monkeypatch.setattr(chain, "create_groq_client", lambda **_kwargs: object())
    monkeypatch.setattr(
        chain,
        "build_rag_chain",
        lambda **_kwargs: ForbiddenRagFallback(),
    )
    monkeypatch.setattr(
        chain,
        "_build_overview_continuation_plan",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        chain,
        "_build_answer_revision_plan",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        chain,
        "resolve_conversational_query_plan",
        lambda **kwargs: (kwargs["question"], []),
    )
    monkeypatch.setattr(chain, "_is_explicit_overview_request", lambda _q: True)
    monkeypatch.setattr(chain, "is_overview_question", lambda _q: True)
    monkeypatch.setattr(
        chain,
        "get_all_documents",
        lambda _store: [make_doc(1, 0, "A transcript section.")],
    )

    def fail_overview(**_kwargs):
        raise overview_summarization.OverviewError(
            "Overview model returned invalid JSON."
        )

    monkeypatch.setattr(chain, "summarize_video_overview", fail_overview)

    with pytest.raises(
        RuntimeError,
        match="Whole-video overview generation failed",
    ):
        chain.answer_question(
            video_reference="video-1",
            question="Summarize this entire video chronologically in 7 points.",
            conversation_history=[],
        )


def test_generate_with_groq_keeps_prose_sanitization_without_response_format(monkeypatch):
    captured = {}
    response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                finish_reason="stop",
                message=SimpleNamespace(content="A normal prose answer."),
            )
        ],
        usage=SimpleNamespace(
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
        ),
    )

    class FakeCompletions:
        def create(self, **kwargs):
            captured.update(kwargs)
            return response

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=FakeCompletions())
    )
    prompt_value = SimpleNamespace(
        messages=[
            SimpleNamespace(type="system", content="Answer normally."),
            SimpleNamespace(type="human", content="What happened?"),
        ]
    )
    sanitizer_calls = []

    def fake_sanitizer(value):
        sanitizer_calls.append(value)
        return "sanitized prose"

    monkeypatch.setattr(chain, "GROQ_MAX_RETRIES", 0)
    monkeypatch.setattr(chain, "sanitize_generated_answer", fake_sanitizer)

    answer = chain.generate_with_groq(
        client=client,
        prompt_value=prompt_value,
    )

    assert answer == "sanitized prose"
    assert sanitizer_calls == ["A normal prose answer."]
    assert "response_format" not in captured


def test_generate_with_llm_forwards_response_format_to_groq(monkeypatch):
    captured = {}
    response_format = overview_prompts.overview_response_format_for_model(
        "openai/gpt-oss-20b"
    )

    def fake_generate_with_groq(
        *,
        client,
        prompt_value,
        response_format=None,
        max_completion_tokens=None,
    ):
        captured["client"] = client
        captured["prompt_value"] = prompt_value
        captured["response_format"] = response_format
        captured["max_completion_tokens"] = max_completion_tokens
        return "generated"

    monkeypatch.setattr(chain, "LLM_PROVIDER", "groq")
    monkeypatch.setattr(chain, "generate_with_groq", fake_generate_with_groq)

    result = chain.generate_with_llm(
        client="test-client",
        prompt_value="test-prompt",
        response_format=response_format,
    )

    assert result == "generated"
    assert captured["client"] == "test-client"
    assert captured["prompt_value"] == "test-prompt"
    assert captured["response_format"] == response_format




def test_claim_verification_compacts_visible_excerpts_to_fit_assessment_budget(monkeypatch):
    first = make_doc(
        1,
        0,
        "The speaker discusses cobalt extraction from the northern mine. "
        + ("Cobalt mining and extraction details. " * 30),
    )
    second = make_doc(
        2,
        120,
        "The speaker reports lithium prices increased in the coastal market. "
        + ("Lithium market and price details. " * 30),
    )
    visible_context = first.page_content + "\n" + second.page_content
    answer = (
        "1. The speaker discusses cobalt extraction from the northern mine.\n"
        "2. The speaker reports lithium prices increased in the coastal market."
    )
    attempted_passage_lengths = []

    def fake_assessment(analysis, passages, client, **kwargs):
        lengths = [len(passage.text) for passage in passages]
        attempted_passage_lengths.append(lengths)
        assert all(passage.text in visible_context for passage in passages)

        input_limit = kwargs["max_input_chars"]
        input_chars = 11_000 + sum(lengths)
        over_budget = input_chars > input_limit
        diagnostics = SimpleNamespace(
            status=(
                AssessmentRunStatus.BUDGET_EXCEEDED
                if over_budget
                else AssessmentRunStatus.COMPLETED
            ),
            error_code=(
                "assessment_input_character_budget_exceeded"
                if over_budget
                else None
            ),
            input_chars=input_chars,
            input_limit_chars=input_limit,
            passage_count=len(passages),
            aspect_count=len(analysis.aspects),
            request_count=0 if over_budget else 1,
        )
        if over_budget:
            return SimpleNamespace(diagnostics=diagnostics, assessments=[])
        assessments = [
            SimpleNamespace(
                aspect_id=aspect.aspect_id,
                status=EvidenceSupportStatus.SUPPORTED,
                supporting_evidence=(passages[index].references[0],),
            )
            for index, aspect in enumerate(analysis.aspects)
        ]
        return SimpleNamespace(diagnostics=diagnostics, assessments=assessments)

    monkeypatch.setattr(
        claim_verification,
        "assess_evidence_support",
        fake_assessment,
    )

    result = claim_verification.verify_answer_claims(
        answer=answer,
        question="Summarize the key facts.",
        video_id="video-1",
        retrieved_results=[(first, 0.1), (second, 0.2)],
        included_chunk_ids=["1", "2"],
        prompt_visible_context=visible_context,
        client=object(),
        fallback_answer="I couldn't find enough information about that in the video.",
    )

    assert [max(lengths) for lengths in attempted_passage_lengths] == [
        633, 557, 475
    ]
    assert result["status"] == "completed"
    assert result["claim_count"] == 2
    assert result["supported_claim_count"] == 2
    assert result["assessment_compaction_attempts"] == 3
    assert result["assessment_passage_excerpt_limit"] == 480
    assert result["assessment_input_chars"] <= 12_000
    assert result["assessment_input_limit_chars"] == 12_000
    assert set(result["supported_chunk_ids"]) == {"1", "2"}


def test_claim_verification_compacts_eight_claim_overview_below_live_budget(monkeypatch):
    documents = [
        make_doc(
            index,
            index * 30,
            (
                f"The speaker describes timeline event {index} in detail, including "
                "the people, place, and circumstances around this development. "
                + (f"Supporting transcript context for timeline event {index}. " * 20)
            ),
        )
        for index in range(1, 9)
    ]
    visible_context = "\n".join(item.page_content for item in documents)
    claims = [
        (
            f"The speaker describes timeline event {index} and explains "
            "the main development during this part of the interview."
        )
        for index in range(1, 9)
    ]
    answer = "\n".join(
        f"{index}. {claim}" for index, claim in enumerate(claims, start=1)
    )
    attempted = []

    def fake_assessment(analysis, passages, client, **kwargs):
        lengths = [len(item.text) for item in passages]
        attempted.append((lengths, len(analysis.aspects)))
        assert len(passages) == 8
        assert len(analysis.aspects) == 8
        assert all(item.text in visible_context for item in passages)

        # Eight full 640-character evidence excerpts fit beneath the
        # enlarged 12,000-character claim-audit ceiling.
        input_chars = 6_851 + sum(lengths)
        input_limit = kwargs["max_input_chars"]
        over_budget = input_chars > input_limit
        diagnostics = SimpleNamespace(
            status=(
                AssessmentRunStatus.BUDGET_EXCEEDED
                if over_budget
                else AssessmentRunStatus.COMPLETED
            ),
            error_code=(
                "assessment_input_character_budget_exceeded"
                if over_budget
                else None
            ),
            input_chars=input_chars,
            input_limit_chars=input_limit,
            passage_count=len(passages),
            aspect_count=len(analysis.aspects),
            request_count=0 if over_budget else 1,
        )
        if over_budget:
            return SimpleNamespace(diagnostics=diagnostics, assessments=[])

        assessments = [
            SimpleNamespace(
                aspect_id=aspect.aspect_id,
                status=EvidenceSupportStatus.SUPPORTED,
                supporting_evidence=(passages[index].references[0],),
            )
            for index, aspect in enumerate(analysis.aspects)
        ]
        return SimpleNamespace(
            diagnostics=diagnostics,
            assessments=assessments,
        )

    monkeypatch.setattr(
        claim_verification,
        "assess_evidence_support",
        fake_assessment,
    )

    result = claim_verification.verify_answer_claims(
        answer=answer,
        question="Summarize this entire video chronologically.",
        video_id="video-1",
        retrieved_results=[
            (document, float(index))
            for index, document in enumerate(documents, start=1)
        ],
        included_chunk_ids=[str(index) for index in range(1, 9)],
        prompt_visible_context=visible_context,
        client=object(),
        fallback_answer="I couldn't find enough information about that in the video.",
    )

    assert [max(lengths) for lengths, _ in attempted] == [589]
    assert all(aspect_count == 8 for _, aspect_count in attempted)
    assert result["status"] == "completed"
    assert result["claim_count"] == 8
    assert result["truncated_claim_count"] == 0
    assert result["supported_claim_count"] == 8
    assert result["partial_claim_count"] == 0
    assert result["removed_claim_count"] == 0
    assert result["assessment_input_chars"] <= 12_000
    assert result["assessment_input_limit_chars"] == 12_000
    assert result["assessment_compaction_attempts"] == 1
    assert result["assessment_passage_excerpt_limit"] == 640
    assert len(result["supported_chunk_ids"]) == 8



def test_whole_video_summary_follow_ups_stay_on_async_job_path():
    original_question = "Summarize the entire video chronologically in 7 points."
    partial_answer = (
        "1. The video opens with the central question.\n"
        "2. The speaker introduces the first argument."
    )
    history = [
        {"role": "user", "content": original_question},
        {"role": "assistant", "content": partial_answer},
    ]

    assert chain.requires_async_chat_job(
        "Continue the summary with the remaining points.",
        history,
    )
    assert chain.requires_async_chat_job(
        "Make it simpler.",
        history,
    )
    assert not chain.requires_async_chat_job(
        "What is the central argument?",
        history,
    )



def test_whole_video_overview_timestamps_use_preverified_source_ranges_for_cross_language_claims():
    answer = (
        "1. The speaker explains how the model selects tools.\n"
        "2. The speaker demonstrates extracting a required parameter."
    )
    sources = [
        {
            "source_id": 1,
            "start": 4700.0,
            "end": 4790.0,
            "distance": 0.0,
            "transcript_text": "मॉडल टूल स्कीमा पढ़ता है और सही टूल चुनता है।",
        },
        {
            "source_id": 2,
            "start": 6100.0,
            "end": 6170.0,
            "distance": 0.0,
            "transcript_text": "वक्ता पैरामीटर की वैल्यू निकालने का तरीका बताता है।",
        },
    ]

    result = chain.append_verified_response_timestamps(
        answer=answer,
        question="Summarize the entire video.",
        sources=sources,
        retrieval_trace={
            "route": "video_wide_overview",
            "verified_claim_count": 2,
        },
        has_evidence=True,
    )

    assert "Relevant timestamps:" in result
    assert "01:18:20" in result
    assert "01:41:40" in result
    assert result.index("01:18:20") < result.index("01:41:40")
