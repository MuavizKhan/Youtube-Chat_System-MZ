import pytest
from langchain_core.documents import Document

from Backend.rag_system.config import (
    DENSE_FACET_RERANK_WEIGHT,
    DENSE_LEXICAL_RRF_WEIGHT,
    RAG_RERANK_BATCH_SIZE,
    RAG_RERANK_CANDIDATE_K,
    RAG_RERANK_ENABLED,
    RAG_RERANK_MAX_LENGTH,
    RAG_RERANK_MODEL,
)
from Backend.rag_system.evaluation import (
    EXPECTED_RETRIEVAL,
    TEST_QUESTIONS,
    BENCHMARK_THRESHOLDS,
    MAX_DISTANCE,
    build_benchmark_metrics,
    build_evaluation_summary,
    build_gold_benchmark_metrics,
    build_gold_context_benchmark_metrics,
    build_gold_retrieval_gap_diagnostics,
    build_end_to_end_retrieval_diagnostics,
    evaluate_gold_context_benchmark_thresholds,
    evaluate_benchmark_thresholds,
    evaluate_gold_benchmark_thresholds,
    evaluate_temporal_benchmark_thresholds,
    build_temporal_benchmark_metrics,
    _build_temporal_result_record,
    evaluate_retrieval_result,
    _build_gold_result_record,
    _build_gold_context_result_record,
    _build_result_record,
)
from Backend.rag_system.benchmark_registry import (
    VIDEO_BENCHMARKS,
    BENCHMARK_CURATION_BLOCKERS,
    describe_video_benchmark,
    get_video_benchmark,
)
from Backend.rag_system.gold_evidence import (
    GOLD_EVIDENCE_CASES,
    GOLD_EVIDENCE_VIDEO_ID,
    GoldEvidenceCase,
    get_gold_evidence_case,
    matched_gold_groups,
    normalize_evidence_text,
)
from Backend.rag_system.temporal_evidence import (
    GOLD_TEMPORAL_VIDEO_ID,
    TEMPORAL_BENCHMARK_THRESHOLDS,
    TEMPORAL_EVIDENCE_CASES,
    get_temporal_evidence_case,
)


@pytest.mark.regression
def test_ids_and_expectations_are_complete():
    ids = [item["id"] for item in TEST_QUESTIONS]

    assert len(ids) == len(set(ids)) == 13
    assert set(EXPECTED_RETRIEVAL) == set(ids)
    assert EXPECTED_RETRIEVAL["Q01"] == "must_retrieve"
    assert EXPECTED_RETRIEVAL["Q11"] == "must_retrieve"
    assert EXPECTED_RETRIEVAL["Q12"] == "may_retrieve"
    assert EXPECTED_RETRIEVAL["Q13"] == "must_not_retrieve"


@pytest.mark.regression
def test_video_benchmark_registry_scopes_cases_and_records_source_metadata():
    benchmark = get_video_benchmark(GOLD_EVIDENCE_VIDEO_ID)

    assert benchmark is not None
    assert benchmark.transcript_language == "en"
    assert benchmark.video_url.endswith(GOLD_EVIDENCE_VIDEO_ID)
    assert benchmark.transcript_source_kind == "published_transcript_copy"
    assert set(benchmark.gold_evidence_by_question) == {
        f"Q{i:02d}" for i in range(1, 11)
    }
    assert set(benchmark.temporal_evidence_by_question) == {"Q11"}
    assert len(benchmark.question_cases_for_evaluation()) == 13
    assert benchmark.question_cases_for_evaluation()[0]["expected"] == "must_retrieve"

    description = describe_video_benchmark(GOLD_EVIDENCE_VIDEO_ID)
    assert description["status"] == "configured"
    assert description["question_count"] == 13
    assert description["gold_evidence_case_count"] == 10
    assert description["temporal_evidence_case_count"] == 1
    assert description["transcript_source"]["url"] == benchmark.transcript_source_url


@pytest.mark.regression
def test_pilot_registry_has_five_videos_and_four_cases_per_new_video():
    assert len(VIDEO_BENCHMARKS) == 5

    new_benchmarks = [
        benchmark
        for video_id, benchmark in VIDEO_BENCHMARKS.items()
        if video_id != GOLD_EVIDENCE_VIDEO_ID
    ]
    assert len(new_benchmarks) == 4
    assert {benchmark.transcript_language for benchmark in new_benchmarks} == {
        "en", "hi", "ar"
    }

    for benchmark in new_benchmarks:
        cases = benchmark.question_cases_for_evaluation()
        question_ids = [case["id"] for case in cases]
        expected_case_count = (
            5 if benchmark.transcript_language == "en" else 10
        )
        expected_gold_case_count = (
            4 if benchmark.transcript_language == "en" else 8
        )

        assert len(question_ids) == len(set(question_ids)) == expected_case_count
        assert set(question_ids) == set(benchmark.expected_retrieval)
        assert len(benchmark.gold_evidence_cases) == expected_gold_case_count
        assert len(benchmark.temporal_evidence_cases) == 0
        assert {
            case.question_id for case in benchmark.gold_evidence_cases
        }.issubset(question_ids)
        assert cases[-1]["expected"] == "must_not_retrieve"
        native_cases = [
            case for case in cases
            if case.get("query_language", "en") == benchmark.transcript_language
        ]
        assert all(
            case.get("query_language", "en") == "en"
            for case in cases
            if case not in native_cases
        )
        case_types = {case["type"] for case in cases}
        assert "direct_fact" in case_types
        assert "specific_detail" in case_types
        assert case_types.intersection({"multi_part", "explanation"})
        assert "unrelated" in case_types
        assert benchmark.runtime_seconds and benchmark.runtime_seconds > 0
        assert benchmark.transcript_word_count and benchmark.transcript_word_count > 0
        assert benchmark.transcript_source_url.startswith("https://")
        assert benchmark.annotation_source_urls
        assert benchmark.caption_track_kind in {
            "youtube_auto_generated",
            "youtube_channel_published",
        }
        assert benchmark.caption_validation_note


@pytest.mark.regression
def test_urdu_caption_sourcing_blocker_is_explicit_not_a_fake_benchmark():
    assert BENCHMARK_CURATION_BLOCKERS["language"] == "ur"
    assert BENCHMARK_CURATION_BLOCKERS["status"] == "blocked_pending_source_verification"
    assert "publisher-uploaded Urdu caption track" in BENCHMARK_CURATION_BLOCKERS["reason"]
    assert all(
        benchmark.transcript_language != "ur"
        for benchmark in VIDEO_BENCHMARKS.values()
    )


@pytest.mark.regression
def test_registered_caption_phrases_match_representative_transcript_text():
    from Backend.rag_system.gold_evidence import matched_gold_groups

    fixtures = {
        "pOnl-Zndcls": (
            "The speaker says small talk is difficult.",
            "EW03",
        ),
        "A-JBaNvv3Tk": (
            "Open-source models may have no alignment whatsoever.",
            "AI02",
        ),
        "INpnuL7qnzY": (
            "पहला बड़ा किसान आंदोलन बिजोलिया में था; 84 प्रकार के कर और चवरी कर का उल्लेख है।",
            "HI01",
        ),
        "fAd2nKfrDB8": (
            "الهدوء التام مبيديش الراحة؛ نبض قلبك حركة الدم والصوت هو بوصلة مهمة.",
            "AR01",
        ),
    }
    for video_id, (transcript, question_id) in fixtures.items():
        benchmark = VIDEO_BENCHMARKS[video_id]
        case = benchmark.gold_evidence_by_question[question_id]
        assert matched_gold_groups(transcript, case) == {0}


@pytest.mark.regression
def test_unregistered_video_is_not_reported_as_a_passing_benchmark():
    video_id = "AbcdefGhijk"

    assert get_video_benchmark(video_id) is None
    description = describe_video_benchmark(video_id)
    assert description["status"] == "not_configured"
    assert "no quality pass/fail is claimed" in description["message"]


@pytest.mark.regression
def test_result_record_accepts_question_ids_scoped_to_a_video():
    # The same ID namespace is not globally reserved across video manifests.
    record = _build_result_record(
        test_case={
            "id": "HI01",
            "type": "unanswerable",
            "question": "Which fact is not in this transcript?",
            "expected": "must_not_retrieve",
        },
        results=[],
    )

    assert record["expected"] == "must_not_retrieve"
    assert record["passed"] is True


@pytest.mark.regression
def test_gold_evidence_annotations_cover_content_cases():
    assert [case.question_id for case in GOLD_EVIDENCE_CASES] == [
        f"Q{i:02d}" for i in range(1, 11)
    ]
    assert all(
        0.0 < case.min_group_coverage <= 1.0
        for case in GOLD_EVIDENCE_CASES
    )
    assert all(
        case.min_context_group_coverage is None
        or 0.0 < case.min_context_group_coverage <= 1.0
        for case in GOLD_EVIDENCE_CASES
    )
    assert all(
        case.min_generation_context_group_coverage is None
        or 0.0 < case.min_generation_context_group_coverage <= 1.0
        for case in GOLD_EVIDENCE_CASES
    )
    assert get_gold_evidence_case("Q03").min_group_coverage == pytest.approx(2 / 3)
    assert get_gold_evidence_case("Q03").min_context_group_coverage == 1.0
    assert get_gold_evidence_case("Q09").min_group_coverage == pytest.approx(2 / 3)
    assert get_gold_evidence_case("Q09").min_context_group_coverage == 1.0
    for question_id in ("Q04", "Q05", "Q09", "Q10"):
        assert (
            get_gold_evidence_case(question_id).min_generation_context_group_coverage
            == 1.0
        )


@pytest.mark.regression
def test_gold_phrase_matching_joins_adjacent_timestamped_caption_rows():
    case = GoldEvidenceCase(
        question_id="LIVE01",
        groups=(("global financial crisis",), ("airport fees",)),
        min_group_coverage=1.0,
    )
    transcript = (
        "[SOURCE 1]\n"
        "Transcript caption segments in chronological order:\n"
        "- [01:17:46–01:17:49] You ever heard of the global financial\n"
        "- [01:17:48–01:17:53] crisis, right? Did it not impact India?\n"
        "[SOURCE 2]\n"
        "- [01:18:00–01:18:04] the airline could not pay airport\n"
        "- [01:18:04–01:18:08] fees or landing charges."
    )

    assert matched_gold_groups(transcript, case) == {0, 1}


@pytest.mark.regression
def test_gold_phrase_matching_never_joins_caption_rows_across_sources():
    case = GoldEvidenceCase(
        question_id="LIVE02",
        groups=(("global financial crisis",),),
        min_group_coverage=1.0,
    )
    transcript = (
        "[SOURCE 1]\n"
        "- [01:17:46–01:17:49] global financial\n"
        "[SOURCE 2]\n"
        "- [01:17:48–01:17:53] crisis."
    )

    assert matched_gold_groups(transcript, case) == set()


@pytest.mark.regression
def test_gold_phrase_matching_joins_adjacent_non_latin_caption_rows():
    case = GoldEvidenceCase(
        question_id="LIVE03",
        groups=(("किसान आंदोलन",), ("نبض القلب",)),
        min_group_coverage=1.0,
    )
    transcript = (
        "[SOURCE 1]\n"
        "- [00:10–00:12] किसान\n"
        "- [00:12–00:14] आंदोलन का उल्लेख है।\n"
        "[SOURCE 2]\n"
        "- [00:20–00:22] نبض\n"
        "- [00:22–00:24] القلب واضح."
    )

    assert matched_gold_groups(transcript, case) == {0, 1}


@pytest.mark.regression
def test_gold_phrase_matching_is_case_insensitive():
    case = get_gold_evidence_case("Q06")

    matched = matched_gold_groups(
        "A BRAND NEEDS A PERSONALITY and surrogate advertising were central.",
        case,
    )

    assert matched == {0, 1}


@pytest.mark.regression
def test_q06_registered_fallback_uses_transcript_supported_personality_wording():
    case = get_gold_evidence_case("Q06")
    answer = case.generation_fallback_answer

    assert "brand needs a personality" in answer
    assert "gave Kingfisher a very colorful personality" in answer
    assert "surrogate advertising" in answer
    assert "full water business around Kingfisher" in answer
    assert "fun, exciting and vibrant" not in answer
    assert matched_gold_groups(answer, case) == {0, 1, 2}


@pytest.mark.regression
@pytest.mark.parametrize(
    ("text", "phrase"),
    [
        ("Kingfisher — Airlines!", "kingfisher airlines"),
        ("किंगफिशर—एयरलाइंस", "किंगफिशर एयरलाइंस"),
        ("کنگفشر\u200c ائیرلائنز", "کنگفشر ائیرلائنز"),
        ("مَالِيَا نے کہا", "ماليا نے کہا"),
    ],
)
def test_evidence_normalization_preserves_unicode_scripts_and_text_boundaries(
    text,
    phrase,
):
    normalized_text = normalize_evidence_text(text)
    normalized_phrase = normalize_evidence_text(phrase)

    assert normalized_phrase
    assert normalized_phrase in normalized_text


@pytest.mark.regression
def test_gold_evidence_matching_works_for_non_latin_scripts():
    cases_and_text = [
        (
            GoldEvidenceCase(
                question_id="HI01",
                groups=(("किंगफिशर एयरलाइंस",),),
                min_group_coverage=1.0,
            ),
            "वीडियो में किंगफिशर—एयरलाइंस का उल्लेख है।",
        ),
        (
            GoldEvidenceCase(
                question_id="UR01",
                groups=(("کنگفشر ائیرلائنز",),),
                min_group_coverage=1.0,
            ),
            "ویڈیو میں کنگفشر\u200c ائیرلائنز کا ذکر ہے۔",
        ),
        (
            GoldEvidenceCase(
                question_id="AR01",
                groups=(("ماليا تحدث عن الشركة",),),
                min_group_coverage=1.0,
            ),
            "مَالِيَا تحدث عن الشركة.",
        ),
    ]

    for case, transcript_text in cases_and_text:
        assert matched_gold_groups(transcript_text, case) == {0}


@pytest.mark.regression
@pytest.mark.parametrize(
    "question_id,count,expected",
    [
        ("Q01", 1, True),
        ("Q01", 0, False),
        ("Q12", 0, True),
        ("Q12", 4, True),
        ("Q13", 0, True),
        ("Q13", 1, False),
    ],
)
def test_expectation_contract(question_id, count, expected):
    passed, _ = evaluate_retrieval_result(question_id, count)
    assert passed is expected


@pytest.mark.regression
def test_negative_retrieval_count_is_rejected():
    with pytest.raises(ValueError):
        evaluate_retrieval_result("Q01", -1)


@pytest.mark.regression
def test_benchmark_metrics_measure_recall_and_rejection():
    results = [
        {
            "id": "Q01",
            "expected": "must_retrieve",
            "passed": True,
            "retrieved": 2,
            "best_distance": 0.42,
        },
        {
            "id": "Q02",
            "expected": "must_retrieve",
            "passed": True,
            "retrieved": 3,
            "best_distance": 0.58,
        },
        {
            "id": "Q12",
            "expected": "may_retrieve",
            "passed": True,
            "retrieved": 0,
            "best_distance": None,
        },
        {
            "id": "Q13",
            "expected": "must_not_retrieve",
            "passed": True,
            "retrieved": 0,
            "best_distance": None,
        },
    ]

    metrics = build_benchmark_metrics(results)

    assert metrics["must_retrieve_cases"] == 2
    assert metrics["must_retrieve_passed"] == 2
    assert metrics["must_retrieve_recall"] == pytest.approx(1.0)
    assert metrics["must_not_retrieve_cases"] == 1
    assert metrics["must_not_retrieve_passed"] == 1
    assert metrics["must_not_retrieve_rejection_rate"] == pytest.approx(1.0)
    assert metrics["strict_pass_rate"] == pytest.approx(1.0)
    assert metrics["strict_max_best_distance"] == pytest.approx(0.58)
    assert metrics["strict_mean_best_distance"] == pytest.approx(0.50)


@pytest.mark.regression
def test_benchmark_thresholds_pass_for_clean_suite():
    metrics = {
        "strict_pass_rate": 1.0,
        "must_retrieve_recall": 1.0,
        "must_not_retrieve_rejection_rate": 1.0,
        "strict_max_best_distance": MAX_DISTANCE,
    }

    passed, failures = evaluate_benchmark_thresholds(metrics)

    assert passed
    assert failures == []


@pytest.mark.regression
def test_benchmark_thresholds_fail_when_positive_case_is_missed():
    metrics = {
        "strict_pass_rate": 11 / 12,
        "must_retrieve_recall": 10 / 11,
        "must_not_retrieve_rejection_rate": 1.0,
        "strict_max_best_distance": 1.0,
    }

    passed, failures = evaluate_benchmark_thresholds(metrics)

    assert not passed
    assert "strict_pass_rate_below_threshold" in failures
    assert "must_retrieve_recall_below_threshold" in failures


@pytest.mark.regression
def test_benchmark_thresholds_fail_when_unrelated_query_retrieves():
    metrics = {
        "strict_pass_rate": 11 / 12,
        "must_retrieve_recall": 1.0,
        "must_not_retrieve_rejection_rate": 0.0,
        "strict_max_best_distance": 1.0,
    }

    passed, failures = evaluate_benchmark_thresholds(metrics)

    assert not passed
    assert (
        "must_not_retrieve_rejection_rate_below_threshold"
        in failures
    )


@pytest.mark.regression
def test_benchmark_thresholds_fail_when_distance_contract_is_violated():
    metrics = {
        "strict_pass_rate": 1.0,
        "must_retrieve_recall": 1.0,
        "must_not_retrieve_rejection_rate": 1.0,
        "strict_max_best_distance": BENCHMARK_THRESHOLDS[
            "strict_max_best_distance"
        ] + 0.01,
    }

    passed, failures = evaluate_benchmark_thresholds(metrics)

    assert not passed
    assert "strict_best_distance_above_threshold" in failures


@pytest.mark.regression
def test_gold_result_record_scores_top_k_against_curated_groups():
    test_case = TEST_QUESTIONS[0]
    results = [
        (
            Document(
                page_content=(
                    "Kingfisher Airlines started off as a single class "
                    "airline, low cost, but with a difference. The best "
                    "flying experience we had ever seen. It had in flight, "
                    "entertainment and it offered meals."
                ),
                metadata={},
            ),
            0.10,
        ),
        (
            Document(
                page_content="Unrelated transcript text.",
                metadata={},
            ),
            0.20,
        ),
        (
            Document(
                page_content="More unrelated transcript text.",
                metadata={},
            ),
            0.30,
        ),
        (
            Document(
                page_content="Another unrelated transcript text.",
                metadata={},
            ),
            0.40,
        ),
    ]

    result = _build_gold_result_record(
        test_case=test_case,
        results=results,
    )

    assert result["hit_at_k"]
    assert result["first_relevant_rank"] == 1
    assert result["mrr"] == pytest.approx(1.0)
    assert result["matched_gold_groups"] == 3
    assert result["group_coverage"] == pytest.approx(1.0)
    assert result["precision_at_k"] == pytest.approx(0.25)
    assert result["passed"]


@pytest.mark.regression
def test_gold_benchmark_metrics_and_thresholds_pass():
    gold_results = [
        {
            "id": "Q01",
            "hit_at_k": True,
            "group_coverage": 1.0,
            "mrr": 1.0,
            "precision_at_k": 0.50,
            "passed": True,
        },
        {
            "id": "Q02",
            "hit_at_k": True,
            "group_coverage": 1.0,
            "mrr": 0.50,
            "precision_at_k": 0.25,
            "passed": True,
        },
    ]

    metrics = build_gold_benchmark_metrics(gold_results)

    assert metrics["cases"] == 2
    assert metrics["hit_rate_at_k"] == pytest.approx(1.0)
    assert metrics["mean_group_coverage"] == pytest.approx(1.0)
    assert metrics["mrr"] == pytest.approx(0.75)
    assert metrics["mean_precision_at_k"] == pytest.approx(0.375)
    assert metrics["pass_rate"] == pytest.approx(1.0)

    passed, failures = evaluate_gold_benchmark_thresholds(metrics)

    assert passed
    assert failures == []


@pytest.mark.regression
def test_gold_benchmark_thresholds_fail_on_missing_evidence():
    metrics = {
        "cases": 10,
        "hit_rate_at_k": 0.9,
        "mean_group_coverage": 0.55,
        "mrr": 0.4,
        "mean_precision_at_k": 0.10,
    }

    passed, failures = evaluate_gold_benchmark_thresholds(metrics)

    assert not passed
    assert "gold_hit_rate_below_threshold" in failures
    assert "gold_group_coverage_below_threshold" in failures
    assert "gold_mrr_below_threshold" in failures
    assert "gold_precision_below_threshold" in failures


@pytest.mark.regression
def test_gold_retrieval_gap_diagnostic_distinguishes_index_presence_from_retrieval():
    case = get_gold_evidence_case("Q06")

    matching = Document(
        page_content=(
            "a brand needs a personality and surrogate advertising "
            "with a full water business around Kingfisher"
        ),
        metadata={"chunk_id": 23},
    )
    unrelated = Document(
        page_content="Unrelated transcript.",
        metadata={"chunk_id": 24},
    )

    class FakeDocstore:
        def search(self, docstore_id):
            return {
                "matching": matching,
                "unrelated": unrelated,
            }.get(docstore_id)

    class FakeVectorStore:
        index_to_docstore_id = {
            0: "matching",
            1: "unrelated",
        }
        docstore = FakeDocstore()

    diagnostics = build_gold_retrieval_gap_diagnostics(
        FakeVectorStore(),
        [case],
        {
            "Q06": [(matching, 0.2)],
        },
    )

    groups = diagnostics[0]["groups"]

    assert groups[0]["candidate_count"] >= 1
    assert groups[0]["retrieved_candidate_chunk_ids"] == [23]
    assert groups[1]["candidate_count"] >= 1
    assert groups[1]["retrieved_candidate_chunk_ids"] == [23]
    assert groups[2]["candidate_count"] >= 1
    assert groups[2]["retrieved_candidate_chunk_ids"] == [23]



@pytest.mark.regression
def test_summary_contains_benchmark_and_gold_contract():
    results = [
        {
            "id": "Q01",
            "expected": "must_retrieve",
            "passed": True,
            "retrieved": 2,
            "best_distance": 0.42,
        },
        {
            "id": "Q12",
            "expected": "may_retrieve",
            "passed": True,
            "retrieved": 0,
            "best_distance": None,
        },
        {
            "id": "Q13",
            "expected": "must_not_retrieve",
            "passed": True,
            "retrieved": 0,
            "best_distance": None,
        },
    ]

    gold_results = [
        {
            "id": "Q01",
            "hit_at_k": True,
            "group_coverage": 1.0,
            "mrr": 1.0,
            "precision_at_k": 0.25,
            "passed": True,
        }
    ]

    summary = build_evaluation_summary(
        "MdeQMVBuGgY",
        results,
        gold_results=gold_results,
    )

    assert summary["total"] == 3
    assert summary["passed"] == 3
    assert summary["failed"] == 0
    assert summary["pass_rate"] == pytest.approx(1.0)
    assert summary["strict_total"] == 2
    assert summary["strict_passed"] == 2
    assert summary["strict_pass_rate"] == pytest.approx(1.0)
    assert summary["benchmark_passed"]
    assert summary["benchmark_failures"] == []
    assert summary["gold_benchmark"]["passed"]
    assert summary["gold_benchmark"]["metrics"]["hit_rate_at_k"] == pytest.approx(
        1.0
    )


@pytest.mark.regression
def test_summary_contains_production_context_gold_benchmark():
    results = [
        {
            "id": "Q01",
            "expected": "must_retrieve",
            "passed": True,
            "retrieved": 2,
            "best_distance": 0.42,
        }
    ]
    context_results = [
        {
            "id": "Q01",
            "evidence_presence": True,
            "group_coverage": 2 / 3,
            "relevance_ratio": 0.20,
            "passed": True,
        }
    ]

    summary = build_evaluation_summary(
        "MdeQMVBuGgY",
        results,
        gold_context_results=context_results,
    )

    assert summary["gold_context_benchmark"]["passed"]
    assert summary["gold_context_benchmark"]["failures"] == []
    assert (
        summary["gold_context_benchmark"]["metrics"]["case_pass_rate"]
        == pytest.approx(1.0)
    )

    reranker_config = summary["retrieval_config"]
    assert reranker_config["rerank_enabled"] is RAG_RERANK_ENABLED
    assert reranker_config["rerank_model"] == RAG_RERANK_MODEL
    assert reranker_config["rerank_candidate_k"] == RAG_RERANK_CANDIDATE_K
    assert reranker_config["rerank_batch_size"] == RAG_RERANK_BATCH_SIZE
    assert reranker_config["rerank_max_length"] == RAG_RERANK_MAX_LENGTH
    assert reranker_config["dense_facet_rerank_weight"] == DENSE_FACET_RERANK_WEIGHT
    assert reranker_config["dense_lexical_rrf_weight"] == DENSE_LEXICAL_RRF_WEIGHT



def _temporal_document(
    start,
    end,
    *,
    video_id=GOLD_TEMPORAL_VIDEO_ID,
    text="Kingfisher Airlines and its financial turmoil.",
):
    metadata = {"video_id": video_id}
    if start is not None:
        metadata["start"] = start
    if end is not None:
        metadata["end"] = end
    return Document(page_content=text, metadata=metadata)


@pytest.mark.regression
def test_temporal_gold_windows_are_ordered_and_question_specific():
    cases = TEMPORAL_EVIDENCE_CASES
    assert [case.question_id for case in cases] == ["Q11"]

    case = get_temporal_evidence_case("Q11")
    assert len(case.windows) == 2
    assert case.windows[0].start_seconds == pytest.approx(4040.0)
    assert case.windows[0].end_seconds == pytest.approx(5700.0)
    assert case.windows[1].start_seconds == pytest.approx(7171.0)
    assert case.windows[1].end_seconds == pytest.approx(8172.0)
    assert all(
        window.start_seconds < window.end_seconds
        for window in case.windows
    )
    assert 0.0 < case.min_window_coverage <= 1.0


@pytest.mark.regression
def test_temporal_result_scores_relevant_sections_and_valid_provenance():
    test_case = next(item for item in TEST_QUESTIONS if item["id"] == "Q11")
    results = [
        (
            _temporal_document(4100, 4200),
            0.1,
        ),
        (
            _temporal_document(7200, 7300, text="Banks and Kingfisher debt."),
            0.2,
        ),
        (
            _temporal_document(9000, 9100, text="Unrelated later section."),
            0.3,
        ),
    ]

    result = _build_temporal_result_record(test_case, results)

    assert result["hit_at_k"]
    assert result["first_relevant_rank"] == 1
    assert result["mrr"] == pytest.approx(1.0)
    assert result["matched_windows"] == 2
    assert result["matched_section_ids"] == [
        "kingfisher_rise_and_fall",
        "kingfisher_financial_turmoil",
    ]
    assert result["window_coverage"] == pytest.approx(1.0)
    assert result["timestamp_validity_rate"] == pytest.approx(1.0)
    assert result["source_identity_validity_rate"] == pytest.approx(1.0)
    assert result["passed"]


@pytest.mark.regression
def test_temporal_result_requires_topic_evidence_inside_gold_window():
    test_case = next(item for item in TEST_QUESTIONS if item["id"] == "Q11")
    results = [
        (
            _temporal_document(
                4100,
                4200,
                text="A completely unrelated conversation about gardening.",
            ),
            0.1,
        )
    ]

    result = _build_temporal_result_record(test_case, results)

    assert not result["hit_at_k"]
    assert result["matched_windows"] == 0
    assert not result["passed"]


@pytest.mark.regression
def test_temporal_result_fails_when_retrieved_timestamps_miss_gold_windows():
    test_case = next(item for item in TEST_QUESTIONS if item["id"] == "Q11")
    results = [(_temporal_document(9000, 9100), 0.1)]

    result = _build_temporal_result_record(test_case, results)

    assert not result["hit_at_k"]
    assert result["matched_windows"] == 0
    assert result["window_coverage"] == pytest.approx(0.0)
    assert not result["passed"]


@pytest.mark.regression
@pytest.mark.parametrize(
    "start,end",
    [
        (None, 4100),
        (-1, 4100),
        (4200, 4100),
        (float("nan"), 4200),
        (4100, float("inf")),
        (True, 4200),
    ],
)
def test_temporal_result_rejects_invalid_timestamp_bounds(start, end):
    test_case = next(item for item in TEST_QUESTIONS if item["id"] == "Q11")
    result = _build_temporal_result_record(
        test_case,
        [(_temporal_document(start, end), 0.1)],
    )

    assert result["timestamp_validity_rate"] == pytest.approx(0.0)
    assert not result["passed"]


@pytest.mark.regression
def test_temporal_result_rejects_sources_from_another_video():
    test_case = next(item for item in TEST_QUESTIONS if item["id"] == "Q11")
    result = _build_temporal_result_record(
        test_case,
        [(_temporal_document(4100, 4200, video_id="Gfr50f6ZBvo"), 0.1)],
    )

    assert result["timestamp_validity_rate"] == pytest.approx(1.0)
    assert result["source_identity_validity_rate"] == pytest.approx(0.0)
    assert not result["hit_at_k"]
    assert not result["passed"]


@pytest.mark.regression
def test_temporal_benchmark_metrics_and_thresholds_pass():
    metrics = {
        "cases": 1,
        "hit_rate_at_k": 1.0,
        "mean_window_coverage": 0.5,
        "timestamp_validity_rate": 1.0,
        "source_identity_validity_rate": 1.0,
        "mrr": 0.5,
    }

    passed, failures = evaluate_temporal_benchmark_thresholds(metrics)

    assert passed
    assert failures == []
    assert metrics["hit_rate_at_k"] >= TEMPORAL_BENCHMARK_THRESHOLDS["hit_rate_at_k"]
    assert metrics["mean_window_coverage"] >= TEMPORAL_BENCHMARK_THRESHOLDS["mean_window_coverage"]


@pytest.mark.regression
def test_temporal_benchmark_thresholds_fail_on_bad_timestamps_or_misses():
    metrics = {
        "cases": 1,
        "hit_rate_at_k": 0.0,
        "mean_window_coverage": 0.0,
        "timestamp_validity_rate": 0.5,
        "source_identity_validity_rate": 0.0,
        "mrr": 0.0,
    }

    passed, failures = evaluate_temporal_benchmark_thresholds(metrics)

    assert not passed
    assert "temporal_hit_rate_below_threshold" in failures
    assert "temporal_window_coverage_below_threshold" in failures
    assert "temporal_timestamp_validity_below_threshold" in failures
    assert "temporal_source_identity_below_threshold" in failures
    assert "temporal_mrr_below_threshold" in failures


@pytest.mark.regression
def test_summary_includes_temporal_benchmark():
    results = [
        {
            "id": "Q11",
            "expected": "must_retrieve",
            "passed": True,
            "retrieved": 1,
            "best_distance": 0.1,
        }
    ]
    temporal_results = [
        {
            "id": "Q11",
            "hit_at_k": True,
            "window_coverage": 0.5,
            "timestamp_validity_rate": 1.0,
            "source_identity_validity_rate": 1.0,
            "mrr": 1.0,
            "passed": True,
        }
    ]

    summary = build_evaluation_summary(
        GOLD_TEMPORAL_VIDEO_ID,
        results,
        temporal_results=temporal_results,
    )

    assert summary["temporal_benchmark"]["passed"]
    assert summary["temporal_benchmark"]["failures"] == []
    assert summary["temporal_benchmark"]["metrics"]["hit_rate_at_k"] == 1.0


@pytest.mark.regression
def test_temporal_benchmark_does_not_treat_empty_results_as_pass():
    metrics = build_temporal_benchmark_metrics([])
    passed, failures = evaluate_temporal_benchmark_thresholds(metrics)

    assert not passed
    assert failures == ["temporal_benchmark_has_no_cases"]



@pytest.mark.regression
def test_video_specific_gold_benchmarks_are_skipped_for_other_videos(monkeypatch):
    from Backend.rag_system import evaluation

    other_video_id = "AbcdefGhijk"
    monkeypatch.setattr(
        evaluation,
        "extract_video_id",
        lambda _reference: other_video_id,
    )
    monkeypatch.setattr(
        evaluation,
        "load_vector_store",
        lambda _video_id: object(),
    )
    monkeypatch.setattr(
        evaluation,
        "retrieve_question_context",
        lambda **_kwargs: [],
    )

    summary = evaluation.evaluate_video(
        "https://www.youtube.com/watch?v=AbcdefGhijk",
        display=False,
    )

    assert summary["video_id"] == other_video_id
    assert summary["benchmark_configuration"]["status"] == "not_configured"
    assert summary["benchmark_metrics"] == {
        "status": "not_configured",
        "cases": 0,
    }
    assert summary["benchmark_passed"] is False
    assert summary["benchmark_failures"] == ["no_benchmark_configured"]
    assert summary["gold_benchmark"] is None
    assert summary["temporal_benchmark"] is None



@pytest.mark.regression
def test_gold_context_result_scores_final_expanded_context():
    test_case = TEST_QUESTIONS[0]
    context = [
        (
            Document(
                page_content=(
                    "Kingfisher Airlines started off as a single class "
                    "airline. It had inflight entertainment and offered meals."
                ),
                metadata={},
            ),
            1.0,
        ),
        (
            Document(
                page_content=(
                    "The best flying experience that India had ever seen."
                ),
                metadata={},
            ),
            1.0,
        ),
        (
            Document(
                page_content="Unrelated surrounding transcript.",
                metadata={},
            ),
            1.0,
        ),
    ]

    from Backend.rag_system.evaluation import (
        _build_gold_context_result_record,
    )

    result = _build_gold_context_result_record(
        test_case,
        context,
    )

    assert result["evidence_presence"]
    assert result["matched_gold_groups"] == 3
    assert result["group_coverage"] == pytest.approx(1.0)
    assert result["relevance_ratio"] == pytest.approx(2 / 3)
    assert result["passed"]


@pytest.mark.regression
def test_end_to_end_retrieval_diagnostics_classify_stage_misses(monkeypatch):
    documents = [
        Document(
            page_content="group zero evidence",
            metadata={"chunk_id": 10, "start": 0, "end": 5},
        ),
        Document(
            page_content="group one evidence",
            metadata={"chunk_id": 20, "start": 10, "end": 15},
        ),
        Document(
            page_content="group two evidence",
            metadata={"chunk_id": 30, "start": 20, "end": 25},
        ),
    ]

    class FakeStore:
        index_to_docstore_id = {"a": "a", "b": "b", "c": "c"}

        class _Docstore:
            def search(self, key):
                return {
                    "a": documents[0],
                    "b": documents[1],
                    "c": documents[2],
                }.get(key)

        docstore = _Docstore()

    pipeline = {
        "dense_question": True,
        "reranking_enabled": True,
        "query_variants": ["original", "focused"],
        "semantic_k": 8,
        "semantic_fetch_k": 16,
        "lexical_limit": 8,
        "anchor_limit": 8,
        "semantic_stages": [
            {
                "query": "original",
                "raw_candidates": [(documents[0], 0.1, 1)],
                "mmr_results": [(documents[0], 0.1)],
            },
            {
                "query": "focused",
                "raw_candidates": [
                    (documents[1], 0.2, 2),
                    (documents[2], 0.3, 3),
                ],
                "mmr_results": [],
            },
        ],
        "semantic_fused": [(documents[0], 0.1)],
        "lexical": [(documents[2], 0.9)],
        "hybrid_fused": [
            (documents[0], 0.1),
            (documents[2], 0.3),
        ],
        "cross_encoder_reranked": [
            (documents[2], 0.15),
            (documents[0], 0.05),
        ],
        "facet_soft_reranked": [
            (documents[0], 0.05),
            (documents[2], 0.15),
        ],
        "facet_candidate_rankings": {
            "causal_factors::semantic": [(documents[0], 0.1), (documents[2], 0.2)],
            "policy_governance::lexical": [(documents[2], 0.9)],
        },
        "anchor_selection_trace": {
            "initial_diverse_anchor_chunk_ids": [10, 20],
            "facet_candidate_sources": [],
            "reserve_proposals": [],
            "reserve_replacements": [],
        },
        "anchors": [(documents[0], 0.1)],
        "final_context": [(documents[0], 0.1)],
    }

    monkeypatch.setattr(
        "Backend.rag_system.evaluation.diagnose_retrieval_pipeline",
        lambda *args, **kwargs: pipeline,
    )
    monkeypatch.setattr(
        "Backend.rag_system.evaluation.get_all_documents",
        lambda _store: documents,
    )

    # Use a tiny synthetic gold case through the existing immutable shape.
    synthetic = GoldEvidenceCase(
        question_id="Q01",
        groups=(
            ("group zero evidence",),
            ("group one evidence",),
            ("group two evidence",),
        ),
        min_group_coverage=1 / 3,
    )

    test_case = {
        "id": "Q01",
        "type": "direct_fact",
        "question": "What is the test evidence?",
    }

    diagnostics = build_end_to_end_retrieval_diagnostics(
        FakeStore(),
        [test_case],
        [synthetic],
    )

    diagnostic = diagnostics[0]
    groups = diagnostic["groups"]

    assert diagnostic["reranking_enabled"] is True
    assert diagnostic["anchor_selection_trace"]["initial_diverse_anchor_chunk_ids"] == [10, 20]
    assert diagnostic["cross_encoder_reranked_top_chunk_ids"] == [30, 10]
    assert diagnostic["facet_soft_reranked_top_chunk_ids"] == [10, 30]

    assert groups[0]["diagnosis"] == "reached_final_context"
    assert groups[0]["candidates"][0]["semantic_mmr_rank"] == 1
    assert groups[0]["candidates"][0]["cross_encoder_rank"] == 2
    assert groups[0]["candidates"][0]["facet_soft_reranked_rank"] == 1
    assert groups[0]["candidates"][0]["facet_candidate_ranks"] == {
        "causal_factors::semantic": 1
    }

    assert groups[1]["diagnosis"] == "mmr_selection_miss"
    assert groups[1]["candidates"][0]["facet_candidate_ranks"] == {}
    assert groups[1]["candidates"][0]["raw_faiss_rank"] == 2
    assert groups[1]["candidates"][0]["semantic_mmr_rank"] is None

    # This gold candidate survives the Cross-Encoder but is downgraded by
    # facet support before anchor selection removes it from production context.
    assert groups[2]["diagnosis"] == "anchor_selection_miss"
    assert groups[2]["candidates"][0]["hybrid_fused_rank"] == 2
    assert groups[2]["candidates"][0]["cross_encoder_rank"] == 1
    assert groups[2]["candidates"][0]["facet_soft_reranked_rank"] == 2
    assert groups[2]["candidates"][0]["facet_candidate_ranks"] == {
        "causal_factors::semantic": 2,
        "policy_governance::lexical": 1,
    }
    assert groups[2]["candidates"][0]["anchor_rank"] is None

    # A candidate can be present in raw FAISS results but fail the production
    # distance gate. The diagnostic severity map must recognize that stage.
    from Backend.rag_system.evaluation import _group_diagnosis

    assert _group_diagnosis([
        {
            "diagnosis": "faiss_distance_gate_miss",
        },
    ]) == "faiss_distance_gate_miss"

    # The benchmark scores only the first TOP_K anchors, while dense retrieval
    # can select a larger anchor set. The diagnostic must make that cutoff
    # explicit and distinguish a selected-but-late anchor from a context-only
    # neighbor, without changing the production selection itself.
    monkeypatch.setattr("Backend.rag_system.evaluation.TOP_K", 1)
    pipeline["anchors"] = [
        (documents[0], 0.1),
        (documents[1], 0.2),
    ]
    pipeline["final_context"] = [
        (documents[0], 0.1),
        (documents[2], 0.3),
    ]
    diagnostics = build_end_to_end_retrieval_diagnostics(
        FakeStore(),
        [test_case],
        [synthetic],
    )
    groups = diagnostics[0]["groups"]

    assert groups[0]["raw_anchor_top_k_evidence_present"] is True
    assert groups[0]["raw_anchor_top_k_status"] == "evidence_in_top_k"
    assert groups[1]["raw_anchor_top_k_status"] == "evidence_anchor_beyond_top_k"
    assert groups[1]["candidates"][0]["anchor_rank"] == 2
    assert groups[1]["candidates"][0]["raw_anchor_top_k_rank"] is None
    assert groups[1]["candidates"][0]["raw_anchor_top_k_status"] == "selected_beyond_top_k"
    assert groups[2]["raw_anchor_top_k_status"] == "evidence_recovered_only_by_context_expansion"
    assert groups[2]["candidates"][0]["raw_anchor_top_k_status"] == "context_neighbor_only"
    assert groups[2]["candidates"][0]["text_preview"] == "group two evidence"
    assert groups[2]["candidates"][0]["start_seconds"] == 20
    assert groups[2]["candidates"][0]["end_seconds"] == 25


@pytest.mark.regression
def test_q03_requires_complete_production_context_without_changing_anchor_threshold():
    test_case = {
        "id": "Q03",
        "type": "direct_fact",
        "question": (
            "What businesses or companies does Vijay Mallya discuss "
            "in the interview?"
        ),
    }
    partial = [
        (
            Document(
                page_content="United Breweries is discussed in the interview.",
                metadata={"chunk_id": 28},
            ),
            0.2,
        ),
        (
            Document(
                page_content="Kingfisher Red was discussed as a brand.",
                metadata={"chunk_id": 77},
            ),
            0.3,
        ),
    ]

    raw_result = _build_gold_result_record(test_case, partial)
    partial_context_result = _build_gold_context_result_record(test_case, partial)

    assert raw_result["group_coverage"] == pytest.approx(2 / 3)
    assert raw_result["required_group_coverage"] == pytest.approx(2 / 3)
    assert raw_result["passed"] is True
    assert partial_context_result["group_coverage"] == pytest.approx(2 / 3)
    assert partial_context_result["required_group_coverage"] == 1.0
    assert partial_context_result["passed"] is False

    complete_context = partial + [
        (
            Document(
                page_content="Royal Challengers Bangalore is also discussed.",
                metadata={"chunk_id": 40},
            ),
            0.4,
        ),
    ]
    complete_context_result = _build_gold_context_result_record(
        test_case,
        complete_context,
    )

    assert complete_context_result["group_coverage"] == 1.0
    assert complete_context_result["required_group_coverage"] == 1.0
    assert complete_context_result["passed"] is True


@pytest.mark.regression
def test_q09_requires_complete_production_context_without_changing_anchor_threshold():
    test_case = {
        "id": "Q09",
        "type": "specific_detail",
        "question": "What does Vijay Mallya say about Indian government policy?",
    }
    partial = [
        (
            Document(
                page_content="I asked only for policy changes.",
                metadata={"chunk_id": 110},
            ),
            0.2,
        ),
        (
            Document(
                page_content="He said the banks will support you.",
                metadata={"chunk_id": 106},
            ),
            0.3,
        ),
    ]

    raw_result = _build_gold_result_record(test_case, partial)
    partial_context_result = _build_gold_context_result_record(test_case, partial)

    assert raw_result["group_coverage"] == pytest.approx(2 / 3)
    assert raw_result["passed"] is True
    assert partial_context_result["group_coverage"] == pytest.approx(2 / 3)
    assert partial_context_result["required_group_coverage"] == 1.0
    assert partial_context_result["passed"] is False

    complete_context = partial + [
        (
            Document(
                page_content=(
                    "The price of crude affected aviation turbine fuel and "
                    "ad valorum sales tax."
                ),
                metadata={"chunk_id": 82},
            ),
            0.4,
        ),
    ]
    complete_context_result = _build_gold_context_result_record(
        test_case,
        complete_context,
    )

    assert complete_context_result["group_coverage"] == 1.0
    assert complete_context_result["passed"] is True


@pytest.mark.regression
def test_gold_context_benchmark_metrics_and_thresholds_pass():
    context_results = [
        {
            "evidence_presence": True,
            "group_coverage": 1.0,
            "relevance_ratio": 0.25,
            "passed": True,
        },
        {
            "evidence_presence": True,
            "group_coverage": 2 / 3,
            "relevance_ratio": 0.20,
            "passed": True,
        },
    ]

    metrics = build_gold_context_benchmark_metrics(context_results)

    assert metrics["cases"] == 2
    assert metrics["evidence_presence_rate"] == pytest.approx(1.0)
    assert metrics["mean_group_coverage"] == pytest.approx(5 / 6)
    assert metrics["mean_relevance_ratio"] == pytest.approx(0.225)
    assert metrics["case_pass_rate"] == pytest.approx(1.0)

    passed, failures = evaluate_gold_context_benchmark_thresholds(metrics)

    assert passed
    assert failures == []



@pytest.mark.unit
def test_result_record_preserves_query_language():
    test_case = {
        "id": "AR07",
        "type": "specific_detail",
        "question": "كم قد تصل تكلفة الجلوس لمدة ساعة داخل غرفة أورفيلد؟",
        "query_language": "ar",
        "expected": "must_retrieve",
    }
    result = _build_result_record(
        test_case,
        [
            (
                Document(
                    page_content="600 دولار",
                    metadata={"chunk_id": 1},
                ),
                0.2,
            )
        ],
    )

    assert result["query_language"] == "ar"
