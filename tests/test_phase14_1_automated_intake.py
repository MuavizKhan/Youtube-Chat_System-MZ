import json
from collections import Counter

import pytest

from scripts import phase14_1_automated_intake as intake


@pytest.mark.parametrize(
    ("language", "timeline_class", "expected_hint"),
    [
        ("en", "short", "under 10 minutes"),
        ("en", "medium", "10 to 30 minute"),
        ("en", "long", "long-form full-length"),
        ("hi", "short", "10 मिनट"),
        ("ar", "short", "أقل من 10 دقائق"),
    ],
)
def test_candidate_search_query_includes_the_target_timeline_hint(
    language,
    timeline_class,
    expected_hint,
):
    query = intake.build_candidate_search_query(
        language,
        "education_tutorials",
        timeline_class,
    )
    assert expected_hint in query


def test_short_english_education_query_does_not_bias_toward_complete_courses():
    query = intake.build_candidate_search_query(
        "en",
        "education_tutorials",
        "short",
    )
    assert "quick short tutorial under 10 minutes" in query
    assert "course lecture" not in query


def test_candidate_search_query_rejects_unknown_timeline_class():
    with pytest.raises(ValueError, match="No .* search hint"):
        intake.build_candidate_search_query(
            "en",
            "education_tutorials",
            "unknown",
        )


def test_arabic_long_news_query_uses_news_specific_terms_not_lesson_terms():
    query = intake.build_candidate_search_query(
        "ar",
        "news_explainers",
        "long",
    )

    assert query == (
        "نشرة إخبارية كاملة باللغة العربية تحليل إخباري "
        "تغطية إخبارية برنامج إخباري كامل أكثر من 30 دقيقة"
    )
    assert "درس" not in query
    assert "محاضرة" not in query

def test_arabic_medium_news_query_targets_ten_to_thirty_minute_news_not_lessons():
    query = intake.build_candidate_search_query(
        "ar",
        "news_explainers",
        "medium",
    )

    assert "أخبار اليوم" in query
    assert "تحليل سياسي" in query
    assert "نشرة إخبارية" in query
    assert "مدة" not in query
    assert "درس" not in query
    queries=intake.build_candidate_search_queries("ar","news_explainers","medium")
    assert queries[0]==query
    assert "أخبار عربية" in queries
    assert "نشرة إخبارية عربية" in queries
    assert len(queries)==len(set(queries))
    assert "محاضرة" not in query


def test_arabic_news_analysis_phrase_is_domain_evidence():
    evidence = intake.infer_content_domain_evidence(
        "تحليل إخباري عربي لمدة 20 دقيقة",
        "تغطية للأحداث الجارية.",
    )

    assert evidence["domain"] == "news_explainers"
    assert evidence["source"] == "title"


def test_arabic_long_culture_query_targets_documentary_history_and_thirty_minutes():
    query = intake.build_candidate_search_query(
        "ar",
        "culture_history_arts",
        "long",
    )

    assert "وثائقي تاريخي كامل" in query
    assert "الحضارات العربية" in query
    assert "الثقافة والفنون" in query
    assert "أكثر من 30 دقيقة" in query
    assert "درس" not in query
    assert "محاضرة" not in query


def test_domain_evidence_prefers_unique_title_match_over_incidental_description_terms():
    evidence = intake.infer_content_domain_evidence(
        "وثائقي تاريخي عن الحضارة العربية",
        "An interview with the director discusses the production process.",
    )

    assert evidence["domain"] == "culture_history_arts"
    assert evidence["source"] == "title"
    assert evidence["reason"] == "unique_title_match"
    culture = next(
        item for item in evidence["matched_clues"]
        if item["domain"] == "culture_history_arts"
    )
    interviews = next(
        item for item in evidence["matched_clues"]
        if item["domain"] == "interviews_podcasts"
    )
    assert culture["title_clues"]
    assert interviews["description_clues"]


def test_domain_evidence_uses_description_only_when_unambiguous():
    evidence = intake.infer_content_domain_evidence(
        "برنامج طويل",
        "A detailed history of ancient civilizations and their cultural legacy.",
    )

    assert evidence["domain"] == "culture_history_arts"
    assert evidence["source"] == "description"
    assert evidence["reason"] == "unique_description_match"


def test_domain_evidence_fails_closed_when_title_matches_multiple_domains():
    evidence = intake.infer_content_domain_evidence(
        "History of Technology: A Cultural Documentary",
        "This is a long-form presentation.",
    )

    assert evidence["domain"] is None
    assert evidence["source"] == "title"
    assert evidence["reason"] == "ambiguous_title_matches"


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        ("أسرار شمال إفريقيا: التاريخ الذي أخفوه عنك!", "culture_history_arts"),
        ("المال والأعمال في الاقتصاد الحديث", "business_workplace"),
        ("وثائقي تاريخي عن رحلة ابن بطوطة والحضارات", "culture_history_arts"),
        ("8 बजे 1 मिनट…हर ख़बर 1 मिनट में", "news_explainers"),
        ("8 बजे 1 मिनट…हर ख़बर 1 मिनट में", "news_explainers"),
        ("الأسبوع وما بعد | تحذير: البشرية تواجه الخطر الأكبر في تاريخها", "news_explainers"),
        ("صباح العربية | حلقة الاثنين كاملة", "news_explainers"),
        ("قراءة في أبرز عناوين الصحف الصادرة اليوم", "news_explainers"),
    ],
)
def test_arabic_domain_evidence_uses_whole_terms_and_recognizes_localized_formats(
    title,
    expected,
):
    evidence = intake.infer_content_domain_evidence(title, "")
    assert evidence["domain"] == expected


@pytest.mark.parametrize(
    "title",
    [
        "هروب بلا وداع.. رحلة مفزعة عاشها الأسد من القصر إلى الطائرة",
        "ليلة الانقلاب | كيف صنعت تركيا انتصارها؟",
        "وما أدراك ما صيدنايا؟ | أسرار المسلخ البشري وغرف الإعدام في عهد نظام الأسد",
    ],
)
def test_arabic_current_affairs_titles_are_news_domain_evidence(title):
    evidence = intake.infer_content_domain_evidence(title, "")

    assert evidence["domain"] == "news_explainers"
    assert evidence["source"] == "title"
    assert evidence["reason"] == "unique_title_match"


def test_specific_arabic_news_description_clue_outweighs_generic_channel_boilerplate():
    evidence = intake.infer_content_domain_evidence(
        "ما خفي أعظم.. الطوفان",
        "مقابلة مع ضيوف البرنامج. عاجل والأخبار. علوم وتقارير وثائقية.",
    )

    assert evidence["domain"] == "news_explainers"
    assert evidence["source"] == "description"
    assert evidence["reason"] == "strong_description_match"
    news = next(
        item for item in evidence["matched_clues"]
        if item["domain"] == "news_explainers"
    )
    assert news["strong_description_clues"] == ["عاجل"]


def test_generic_mixed_channel_description_still_fails_closed():
    evidence = intake.infer_content_domain_evidence(
        "برنامج خاص",
        "News, breaking, interview, science, and documentary programming.",
    )

    assert evidence["domain"] is None
    assert evidence["reason"] == "ambiguous_description_matches"



def test_arabic_north_does_not_create_a_business_clue():
    evidence = intake.infer_content_domain_evidence(
        "أسرار شمال إفريقيا: التاريخ الذي أخفوه عنك!",
        "",
    )
    assert "business_workplace" not in {
        item["domain"] for item in evidence["matched_clues"]
    }



def test_youtube_search_url_uses_current_double_encoded_duration_filters():
    from urllib.parse import parse_qs, urlparse

    long_url = intake.build_youtube_search_url("Arabic full news", long_only=True)
    medium_url = intake.build_youtube_search_url("Arabic medium news", medium_only=True)
    unfiltered_url = intake.build_youtube_search_url("Arabic news")
    subtitles_url = intake.build_youtube_search_url("Hindi interview", subtitles_only=True)
    medium_subtitles_url = intake.build_youtube_search_url(
        "Arabic business", medium_only=True, subtitles_only=True
    )
    long_subtitles_url = intake.build_youtube_search_url(
        "Arabic business", long_only=True, subtitles_only=True
    )

    assert "sp=EgIYAg%253D%253D" in long_url
    assert parse_qs(urlparse(long_url).query)["sp"] == ["EgIYAg%3D%3D"]
    assert "sp=EgIYAw%253D%253D" in medium_url
    assert parse_qs(urlparse(medium_url).query)["sp"] == ["EgIYAw%3D%3D"]
    assert parse_qs(urlparse(subtitles_url).query)["sp"] == ["EgIoAQ%3D%3D"]
    assert parse_qs(urlparse(medium_subtitles_url).query)["sp"] == ["EgQYAygB%3D%3D"]
    assert parse_qs(urlparse(long_subtitles_url).query)["sp"] == ["EgQYAigB%3D%3D"]
    assert "sp" not in parse_qs(urlparse(unfiltered_url).query)
    assert parse_qs(urlparse(long_url).query)["search_query"] == ["Arabic full news"]


def test_medium_candidates_merge_three_to_twenty_and_over_twenty_searches(monkeypatch):
    calls = []

    def fake_discover(
        _page, _query, _limit, *, long_only=False, medium_only=False, subtitles_only=False
    ):
        calls.append((medium_only, long_only, subtitles_only))
        if medium_only:
            return [
                {"video_id": "medium_bucket", "video_url": "https://www.youtube.com/watch?v=medium_bucket"},
                {"video_id": "duplicate_id", "video_url": "https://www.youtube.com/watch?v=duplicate_id"},
            ]
        if long_only:
            return [
                {"video_id": "over_twenty", "video_url": "https://www.youtube.com/watch?v=over_twenty"},
                {"video_id": "duplicate_id", "video_url": "https://www.youtube.com/watch?v=duplicate_id"},
            ]
        return []

    monkeypatch.setattr(intake, "discover_candidates", fake_discover)
    candidates = intake.discover_candidates_for_timeline(object(), "Arabic news", 100, "medium")
    assert calls == [(True, False, False), (False, True, False)]
    assert [item["video_id"] for item in candidates] == [
        "medium_bucket", "duplicate_id", "over_twenty"
    ]



def test_medium_candidates_continue_to_second_bucket_when_first_bucket_errors(monkeypatch):
    calls = []

    def fake_discover(
        _page, _query, _limit, *, long_only=False, medium_only=False, subtitles_only=False
    ):
        calls.append((medium_only, long_only, subtitles_only))
        if medium_only:
            raise RuntimeError("YouTube reported no results in the 3-20 minute bucket")
        if long_only:
            return [{
                "video_id": "over_twenty",
                "video_url": "https://www.youtube.com/watch?v=over_twenty",
            }]
        return []

    monkeypatch.setattr(intake, "discover_candidates", fake_discover)
    candidates = intake.discover_candidates_for_timeline(
        object(), "Arabic news", 100, "medium"
    )

    assert calls == [(True, False, False), (False, True, False)]
    assert [item["video_id"] for item in candidates] == ["over_twenty"]



def test_discovery_query_plan_continues_after_empty_queries_and_deduplicates(monkeypatch):
    calls=[]
    def fake(_page,query,_limit,timeline_class):
        calls.append((query,timeline_class))
        if query=="empty": return []
        return [
            {"video_id":"candidate01","video_url":"https://www.youtube.com/watch?v=candidate01"},
            {"video_id":"candidate02","video_url":"https://www.youtube.com/watch?v=candidate02"},
        ]
    monkeypatch.setattr(intake,"discover_candidates_for_timeline",fake)
    candidates,attempts=intake.discover_candidates_for_queries(object(),["empty","first","second"],3,"medium")
    assert [x["video_id"] for x in candidates]==["candidate01","candidate02"]
    assert len(calls)==3
    assert [x["status"] for x in attempts]==["empty","results","results"]


@pytest.mark.parametrize(
    ("timeline_class", "expected_calls"),
    [("short", [(False, False)]), ("long", [(False, True)])],
)
def test_non_medium_timeline_discovery_uses_only_its_duration_mode(
    monkeypatch, timeline_class, expected_calls
):
    calls = []
    def fake_discover(
        _page, _query, _limit, *, long_only=False, medium_only=False, subtitles_only=False
    ):
        calls.append((medium_only, long_only, subtitles_only))
        return []
    monkeypatch.setattr(intake, "discover_candidates", fake_discover)
    assert intake.discover_candidates_for_timeline(object(), "query", 10, timeline_class) == []
    assert calls == [(medium, long, False) for medium, long in expected_calls]

@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("https://www.youtube.com/watch?v=YcAYmIFtA0o", "YcAYmIFtA0o"),
        ("https://youtu.be/YcAYmIFtA0o?t=30", "YcAYmIFtA0o"),
        ("https://www.youtube.com/shorts/YcAYmIFtA0o", "YcAYmIFtA0o"),
        ("https://www.youtube.com/embed/YcAYmIFtA0o", "YcAYmIFtA0o"),
        ("https://notyoutube.com/watch?v=YcAYmIFtA0o", None),
        ("https://example.com/watch?v=YcAYmIFtA0o", None),
        ("not-a-url", None),
    ],
)
def test_extract_video_id_accepts_only_youtube_video_urls(value, expected):
    assert intake.extract_video_id(value) == expected


def test_add_query_parameters_preserves_youtube_video_id_and_existing_query():
    base_url = "https://www.youtube.com/watch?v=LDkvRFCm8No"

    inspection_url = intake.add_query_parameters(
        base_url,
        {"ytai_capture_inspect": "1"},
    )
    capture_url = intake.add_query_parameters(
        base_url,
        {
            "ytai_capture_language": "en",
            "ytai_capture_generated": "false",
            "ytai_capture_method": "youtube_transcript_panel",
        },
    )

    assert intake.extract_video_id(inspection_url) == "LDkvRFCm8No"
    assert intake.extract_video_id(capture_url) == "LDkvRFCm8No"
    assert intake.parse_qs(intake.urlparse(inspection_url).query) == {
        "v": ["LDkvRFCm8No"],
        "ytai_capture_inspect": ["1"],
    }
    assert intake.parse_qs(intake.urlparse(capture_url).query) == {
        "v": ["LDkvRFCm8No"],
        "ytai_capture_language": ["en"],
        "ytai_capture_generated": ["false"],
        "ytai_capture_method": ["youtube_transcript_panel"],
    }


@pytest.mark.parametrize(
    ("language", "generated", "expected_kind"),
    [
        ("en", True, "asr"),
        ("hi", False, ""),
        ("ar", True, "asr"),
    ],
)
def test_find_requested_track_matches_language_and_variant(
    language,
    generated,
    expected_kind,
):
    tracks = [
        {"languageCode": "en-US", "kind": "asr", "vssId": "a.en", "has_base_url": True},
        {"languageCode": "hi", "kind": "", "vssId": "a.hi", "has_base_url": True},
        {"languageCode": "ar", "kind": "asr", "vssId": "a.ar", "has_base_url": True},
    ]
    selected = intake.find_requested_track(
        tracks,
        language=language,
        generated=generated,
    )
    assert selected is not None
    assert selected["kind"] == expected_kind


def test_find_requested_track_does_not_silently_choose_wrong_variant():
    tracks = [
        {"languageCode": "en", "kind": "asr"},
        {"languageCode": "hi", "kind": ""},
    ]
    assert intake.find_requested_track(
        tracks,
        language="en",
        generated=False,
    ) is None


@pytest.mark.parametrize(
    ("span", "expected"),
    [
        (600, "short"),
        (600.1, "medium"),
        (1799.9, "medium"),
        (1800, "long"),
    ],
)
def test_classify_timeline_uses_caption_span_boundaries(span, expected):
    assert intake.classify_timeline(span) == expected


@pytest.mark.parametrize(
    ("duration", "timeline_class", "expected_rejection"),
    [
        (26, "long", True),
        (585, "medium", True),
        (590, "medium", True),
        (591, "medium", False),
        (600, "medium", False),
        (1789, "long", True),
        (1790, "long", False),
        (600, "short", False),
        (0, "short", True),
        (float("nan"), "long", True),
    ],
)
def test_candidate_duration_filter_rejects_only_impossible_timeline_slots(
    duration,
    timeline_class,
    expected_rejection,
):
    reason = intake.candidate_duration_filter_reason(duration, timeline_class)
    assert (reason is not None) is expected_rejection


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://www.youtube.com/shorts/abcdefghijk", True),
        ("https://m.youtube.com/shorts/abcdefghijk", True),
        ("https://www.youtube.com/watch?v=abcdefghijk", False),
        ("https://youtu.be/abcdefghijk", False),
        ("https://youtube.com.evil.example/shorts/abcdefghijk", False),
    ],
)
def test_is_youtube_shorts_url_requires_a_real_youtube_shorts_path(url, expected):
    assert intake.is_youtube_shorts_url(url) is expected


def test_candidate_prefilter_skips_shorts_only_for_transcript_panel_route():
    info = {
        "length_seconds": 2400,
        "page_url": "https://www.youtube.com/shorts/abcdefghijk",
    }

    panel_result = intake.candidate_capture_prefilter(
        info,
        "long",
        "youtube_transcript_panel",
    )
    timedtext_result = intake.candidate_capture_prefilter(
        info,
        "long",
        "youtube_player_timedtext",
    )

    assert panel_result is not None
    assert panel_result[0] == "route_filter"
    assert timedtext_result is None


def test_player_duration_prefilter_does_not_replace_caption_span_acceptance():
    info = {
        "length_seconds": 3600,
        "page_url": "https://www.youtube.com/watch?v=abcdefghijk",
    }
    assert intake.candidate_capture_prefilter(
        info,
        "long",
        "youtube_transcript_panel",
    ) is None

    slot = {
        "expected_language_code": "en",
        "expected_generated": True,
        "expected_timeline_class": "long",
    }
    metadata = {
        "transcript_language_code": "en",
        "transcript_generated": True,
        "transcript_source": "youtube_browser_captions",
        "transcript_fingerprint": "d" * 64,
        "transcript_acquisition_method": "youtube_transcript_panel",
        "transcript_timeline_span_seconds": 1799.9,
    }
    passed, detail, method = intake.validate_observed_index(metadata, slot)
    assert passed is False
    assert detail == "Caption timeline was medium (1799.9s), not long."
    # The validator intentionally preserves the observed acquisition method
    # for timeline failures; only the overall acceptance result must be false.
    assert method == "youtube_transcript_panel"


@pytest.mark.parametrize(
    ("method", "duration_seconds", "configured", "expected"),
    [
        ("youtube_transcript_panel", 1800, 60, 153),
        ("youtube_transcript_panel", 3600, 90, 261),
        ("youtube_transcript_panel", 7200, 90, 270),
        ("youtube_player_timedtext", 7200, 60, 60),
    ],
)
def test_capture_start_timeout_covers_panel_collection_budget(
    method,
    duration_seconds,
    configured,
    expected,
):
    assert intake.required_capture_start_timeout_seconds(
        configured,
        method,
        duration_seconds,
    ) == expected


def test_wait_for_staged_capture_stops_on_explicit_extension_failure(monkeypatch):
    monkeypatch.setattr(intake, "read_staged_capture", lambda _video_id: None)

    class FailedPreparationPage:
        def evaluate(self, _script):
            return {
                "video_id": "abcdefghijk",
                "capture_language": None,
                "capture_generated": None,
                "capture_method": None,
                "preparation": {
                    "status": "failed",
                    "error_code": "NO_TRANSCRIPT_PANEL",
                    "error": "YouTube did not expose its built-in transcript panel.",
                },
            }

    staged, failure = intake.wait_for_staged_capture(
        "abcdefghijk",
        expected_language="en",
        expected_generated=True,
        timeout_seconds=60,
        expected_acquisition_method="youtube_transcript_panel",
        page=FailedPreparationPage(),
        poll_interval_seconds=0.01,
    )

    assert staged is None
    assert "NO_TRANSCRIPT_PANEL" in failure
    assert "did not expose" in failure



def test_prior_candidate_exclusions_are_scoped_to_track_route_and_permanent_failures(tmp_path):
    current_extension_identity = {
        "extension_version": "1.5.7",
        "background_build_id": "phase14-1-transcript-panel-target-activation-20261222-r16",
    }
    report = {
        "extension_identity": current_extension_identity,
        "attempt_log": [
            {
                "case_id": "U14-03",
                "video_id": "E4KANa7aIHI",
                "stage": "browser_stage",
                "acquisition_method": "youtube_transcript_panel",
                "language_code": "en",
                "expected_generated": True,
                "failure_code": "NO_TRANSCRIPT_CONTROL",
            },
            {
                "case_id": "U14-03",
                "video_id": "abcdefghijk",
                "stage": "browser_stage",
                "acquisition_method": "youtube_transcript_panel",
                "language_code": "en",
                "expected_generated": True,
                "failure_code": "TRANSCRIPT_PANEL_INCOMPLETE",
            },
            {
                "case_id": "U14-04",
                "video_id": "lmnopqrstuv",
                "stage": "browser_stage",
                "acquisition_method": "youtube_transcript_panel",
                "language_code": "hi",
                "expected_generated": True,
                "failure_code": "NO_TRANSCRIPT_CONTROL",
            },
            {
                "case_id": "U14-03",
                "video_id": "wxyzABCDEFG",
                "stage": "browser_stage",
                "acquisition_method": "youtube_player_timedtext",
                "language_code": "en",
                "expected_generated": True,
                "failure_code": "NO_TRANSCRIPT_CONTROL",
            },
            {
                "case_id": "U14-05",
                "video_id": "pqrstuvwxyz",
                "stage": "browser_stage",
                "acquisition_method": "youtube_transcript_panel",
                "language_code": "en",
                "expected_generated": False,
                "failure_code": "NO_TRANSCRIPT_CONTROL",
            },
            {
                "case_id": "U14-06",
                "video_id": "BCDEFGHIJKL",
                "stage": "browser_stage",
                "acquisition_method": "youtube_transcript_panel",
                "language_code": "en",
                "expected_generated": True,
                "failure_code": "NO_TRANSCRIPT_PANEL",
            },
        ]
    }
    (tmp_path / "phase14_1_automated_intake_previous.json").write_text(
        json.dumps(report),
        encoding="utf-8",
    )

    # Same track/route failure from an older extension build must be retried.
    older_build_report = {
        "extension_identity": {
            "extension_version": "1.5.7",
            "background_build_id": "phase14-1-transcript-panel-strict-discovery-20261220-r11",
        },
        "attempt_log": [{
            "case_id": "U14-03",
            "video_id": "ZYXWVUTSRQP",
            "stage": "browser_stage",
            "acquisition_method": "youtube_transcript_panel",
            "language_code": "en",
            "expected_generated": True,
            "failure_code": "NO_TRANSCRIPT_CONTROL",
        }],
    }
    (tmp_path / "phase14_1_automated_intake_older_build.json").write_text(
        json.dumps(older_build_report),
        encoding="utf-8",
    )

    # Legacy reports with no build identity are ambiguous and must not suppress.
    legacy_report = {
        "attempt_log": [{
            "case_id": "U14-03",
            "video_id": "ABCDEFGHIJK",
            "stage": "browser_stage",
            "acquisition_method": "youtube_transcript_panel",
            "language_code": "en",
            "expected_generated": True,
            "failure_code": "NO_TRANSCRIPT_CONTROL",
        }],
    }
    (tmp_path / "phase14_1_automated_intake_legacy.json").write_text(
        json.dumps(legacy_report),
        encoding="utf-8",
    )

    excluded = intake.load_prior_candidate_exclusions(
        tmp_path,
        language_code="en",
        expected_generated=True,
        acquisition_method="youtube_transcript_panel",
        extension_identity=current_extension_identity,
    )

    assert excluded == {"E4KANa7aIHI"}
    assert "pqrstuvwxyz" not in excluded  # publisher-uploaded is a different track variant
    assert "BCDEFGHIJKL" not in excluded  # legacy r10 panel classification is not trusted
    assert "ZYXWVUTSRQP" not in excluded  # an older extension build is retryable
    assert "ABCDEFGHIJK" not in excluded  # an unversioned legacy report is ambiguous


def test_prior_candidate_exclusions_ignore_malformed_reports_and_retryable_failures(tmp_path):
    (tmp_path / "phase14_1_automated_intake_corrupt.json").write_text(
        "{not-json",
        encoding="utf-8",
    )
    (tmp_path / "phase14_1_automated_intake_transient.json").write_text(
        json.dumps({
            "attempt_log": [{
                "case_id": "U14-03",
                "video_id": "E4KANa7aIHI",
                "stage": "browser_stage",
                "acquisition_method": "youtube_transcript_panel",
                "language_code": "en",
                "expected_generated": True,
                "failure_code": "TRANSCRIPT_PANEL_NOT_OPENED",
            },
            {
                "case_id": "U14-04",
                "video_id": "BCDEFGHIJKL",
                "stage": "browser_stage",
                "acquisition_method": "youtube_transcript_panel",
                "language_code": "en",
                "expected_generated": True,
                "failure_code": "NO_TRANSCRIPT_PANEL",
            }]
        }),
        encoding="utf-8",
    )

    assert intake.load_prior_candidate_exclusions(
        tmp_path,
        language_code="en",
        expected_generated=True,
        acquisition_method="youtube_transcript_panel",
        extension_identity={
            "extension_version": "1.5.7",
            "background_build_id": "phase14-1-transcript-panel-target-activation-20261222-r16",
        },
    ) == set()


def test_browser_capture_failure_code_uses_extension_diagnostic_first():
    diagnostic = {"preparation": {"error_code": "NO_TRANSCRIPT_CONTROL"}}
    assert intake.browser_capture_failure_code(
        "Extension capture preparation failed (OTHER_CODE): message",
        diagnostic,
    ) == "NO_TRANSCRIPT_CONTROL"



def test_required_capture_method_targets_each_unmet_route_then_stops():
    counts = Counter()
    assert intake.required_capture_method("en", counts) == "youtube_player_timedtext"

    counts["en:youtube_player_timedtext"] = 2
    assert intake.required_capture_method("en", counts) == "youtube_transcript_panel"

    counts["en:youtube_transcript_panel"] = 2
    assert intake.required_capture_method("en", counts) is None

    # Route balancing is language-scoped.
    assert intake.required_capture_method("hi", counts) == "youtube_player_timedtext"


@pytest.mark.parametrize(
    ("title", "description", "expected"),
    [
        ("Podcast interview with founder", "", "interviews_podcasts"),
        ("Hindi विज्ञान explainer", "", "science_technology"),
        ("تحليل الاقتصاد والأعمال", "", "business_workplace"),
        ("समाचार और चुनाव विश्लेषण", "", "news_explainers"),
        ("Ancient history and culture", "", "culture_history_arts"),
        ("Python tutorial lesson", "", "education_tutorials"),
        ("A generic video", "", None),
    ],
)
def test_infer_content_domain_uses_player_metadata_clues(title, description, expected):
    assert intake.infer_content_domain(title, description) == expected


def test_infer_speaking_style_has_a_bounded_known_fallback():
    assert intake.infer_speaking_style("", "", "education_tutorials") == "lecture_tutorial"
    assert intake.infer_speaking_style(
        "A podcast interview",
        "",
        "science_technology",
    ) == "interview_podcast"


def test_validate_observed_index_requires_browser_provenance_and_expected_matrix():
    slot = {
        "expected_language_code": "en",
        "expected_generated": True,
        "expected_timeline_class": "medium",
    }
    metadata = {
        "transcript_language_code": "en-US",
        "transcript_generated": True,
        "transcript_source": "youtube_browser_captions",
        "transcript_fingerprint": "a" * 64,
        "transcript_acquisition_method": "youtube_player_timedtext",
        "transcript_timeline_span_seconds": 900,
    }

    passed, detail, method = intake.validate_observed_index(metadata, slot)

    assert passed is True
    assert "900.0s" in detail
    assert method == "youtube_player_timedtext"


def test_validate_observed_index_rejects_api_transcripts():
    slot = {
        "expected_language_code": "en",
        "expected_generated": True,
        "expected_timeline_class": "medium",
    }
    metadata = {
        "transcript_language_code": "en",
        "transcript_generated": True,
        "transcript_source": "youtube_transcript_api",
        "transcript_fingerprint": "a" * 64,
        "transcript_acquisition_method": "youtube_player_timedtext",
        "transcript_timeline_span_seconds": 900,
    }
    passed, detail, method = intake.validate_observed_index(metadata, slot)
    assert passed is False
    assert "browser-captured" in detail
    assert method is None


def test_read_staged_capture_returns_only_safe_metadata(tmp_path, monkeypatch):
    video_id = "YcAYmIFtA0o"
    staged_dir = tmp_path / "data" / "browser_transcripts"
    staged_dir.mkdir(parents=True)
    payload = {
        "video_id": video_id,
        "language": "English",
        "language_code": "en",
        "is_generated": True,
        "acquisition_method": "youtube_transcript_panel",
        "fingerprint": "b" * 64,
        "snippets": [
            {"text": "This transcript text must not be returned.", "start": 0, "duration": 1}
        ],
    }
    (staged_dir / f"{video_id}.json").write_text(
        json.dumps(payload),
        encoding="utf-8",
    )
    monkeypatch.setattr(intake, "PROJECT_ROOT", tmp_path)

    observed = intake.read_staged_capture(video_id)

    assert observed == {
        "language_code": "en",
        "is_generated": True,
        "fingerprint": "b" * 64,
        "acquisition_method": "youtube_transcript_panel",
        "segment_count": 1,
    }
    assert "This transcript text" not in repr(observed)


def test_automated_intake_cli_help_does_not_require_playwright_installation():
    import subprocess
    import sys
    from pathlib import Path

    project_root = Path(__file__).resolve().parents[1]
    script = project_root / "scripts" / "phase14_1_automated_intake.py"
    result = subprocess.run(
        [sys.executable, str(script), "--help"],
        cwd=project_root,
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert "--max-results-per-search" in result.stdout
    assert "--index-timeout-seconds" in result.stdout
    assert "--case-id" in result.stdout
    assert "--max-capture-attempts-per-slot" in result.stdout
    assert "--exclude-video-id" in result.stdout



def test_validate_observed_index_rejects_non_finite_timeline_values():
    slot = {
        "expected_language_code": "en",
        "expected_generated": True,
        "expected_timeline_class": "medium",
    }
    metadata = {
        "transcript_language_code": "en",
        "transcript_generated": True,
        "transcript_source": "youtube_browser_captions",
        "transcript_fingerprint": "c" * 64,
        "transcript_acquisition_method": "youtube_player_timedtext",
        "transcript_timeline_span_seconds": float("nan"),
    }

    passed, detail, method = intake.validate_observed_index(metadata, slot)

    assert passed is False
    assert "valid caption timeline span" in detail
    assert method is None


def test_load_manifest_resumes_template_without_overwriting_candidate_slots(tmp_path):
    manifest_path = tmp_path / "phase14_1_unseen_video_corpus.json"
    template_path = tmp_path / "phase14_1_unseen_video_corpus.template.json"
    template = {
        "dataset_id": "phase14_1_unseen_video_corpus_v1",
        "manifest_status": "candidate_intake_template",
        "cases": [{"case_id": f"U14-{index:02d}"} for index in range(1, 31)],
    }
    template_path.write_text(json.dumps(template), encoding="utf-8")
    manifest_path.write_text(json.dumps(template), encoding="utf-8")

    resumed = intake._load_manifest(template_path, manifest_path)

    assert resumed["manifest_status"] == "automated_intake_in_progress"
    assert [case["case_id"] for case in resumed["cases"]] == [
        f"U14-{index:02d}" for index in range(1, 31)
    ]


def test_load_manifest_refuses_to_replace_unreadable_existing_data(tmp_path):
    manifest_path = tmp_path / "phase14_1_unseen_video_corpus.json"
    template_path = tmp_path / "phase14_1_unseen_video_corpus.template.json"
    template_path.write_text(
        json.dumps({
            "dataset_id": "phase14_1_unseen_video_corpus_v1",
            "manifest_status": "candidate_intake_template",
            "cases": [{"case_id": f"U14-{index:02d}"} for index in range(1, 31)],
        }),
        encoding="utf-8",
    )
    manifest_path.write_text("{not valid json", encoding="utf-8")

    with pytest.raises(RuntimeError, match="will not be overwritten"):
        intake._load_manifest(template_path, manifest_path)

    assert manifest_path.read_text(encoding="utf-8") == "{not valid json"



def test_discover_candidates_scrolls_for_more_results_and_deduplicates():
    class FakeLocator:
        def __init__(self, page):
            self.page = page

        def count(self):
            return len(
                self.page.result_batches[
                    min(self.page.scroll_count, len(self.page.result_batches) - 1)
                ]
            )

        def evaluate_all(self, _script):
            return self.page.result_batches[
                min(self.page.scroll_count, len(self.page.result_batches) - 1)
            ]

    class FakePage:
        def __init__(self):
            self.scroll_count = 0
            self.result_batches = [
                [
                    {
                        "href": "https://www.youtube.com/watch?v=abcdefghijk",
                        "title": "First candidate",
                    },
                    {
                        "href": "https://www.youtube.com/watch?v=lmnopqrstuv",
                        "title": "Second candidate",
                    },
                ],
                [
                    {
                        "href": "https://www.youtube.com/watch?v=lmnopqrstuv",
                        "title": "Duplicate second candidate",
                    },
                    {
                        "href": "https://www.youtube.com/watch?v=wxyzABCDEFG",
                        "title": "Third candidate",
                    },
                ],
            ]

        def goto(self, *_args, **_kwargs):
            return None

        def get_by_role(self, *_args, **_kwargs):
            raise RuntimeError("No consent dialog")

        def wait_for_selector(self, selector, **_kwargs):
            self.wait_selector = selector
            return None

        def wait_for_function(self, expression, *, arg=None, timeout=None):
            # Model Playwright's wait: this fixture already exposes a result
            # batch, so the result-link predicate is satisfied immediately.
            self.wait_function_expression = expression
            self.wait_function_arg = arg
            self.wait_function_timeout = timeout
            return None

        def locator(self, selector):
            self.locator_selector = selector
            return FakeLocator(self)

        def evaluate(self, *_args, **_kwargs):
            self.scroll_count += 1

        def wait_for_timeout(self, _milliseconds):
            return None

    page = FakePage()
    candidates = intake.discover_candidates(page, "English tutorial", 3)

    assert [candidate["video_id"] for candidate in candidates] == [
        "abcdefghijk",
        "lmnopqrstuv",
        "wxyzABCDEFG",
    ]
    assert page.scroll_count == 1
    assert page.wait_function_arg == intake.SEARCH_RESULT_LINK_SELECTOR
    assert page.wait_function_timeout == 25000
    assert "document.querySelector(selector)" in page.wait_function_expression
    assert "no results found" in page.wait_function_expression
    # Both the legacy renderer and 2026 lockup cards must remain discoverable.
    assert "a#video-title[href]" in intake.SEARCH_RESULT_LINK_SELECTOR
    assert "yt-lockup-view-model a[href*='/watch?v=']" in intake.SEARCH_RESULT_LINK_SELECTOR
    assert "a.ytLockupMetadataViewModelTitle[href]" in page.locator_selector
    assert "a[href*='/watch?v=']" in page.locator_selector



def test_automated_intake_supports_single_slot_capture_probes():
    from scripts import phase14_1_automated_intake as intake

    import inspect
    parameters = inspect.signature(intake.run_automated_intake).parameters

    assert "case_ids" in parameters
    assert "max_capture_attempts_per_slot" in parameters


def test_automated_intake_uses_full_reload_for_same_video_track_changes():
    project_root = intake.PROJECT_ROOT
    source = (
        project_root / "scripts" / "phase14_1_automated_intake.py"
    ).read_text(encoding="utf-8")

    assert "if extract_video_id(page.url) == video_id:" in source
    assert "window.history.replaceState({}, '', targetUrl)" in source
    assert "add_query_parameters(" in source
    assert "ytai_capture_inspect" in source
    assert 'page.reload(' in source

def test_read_extension_build_identity_reads_manifest_and_background_build_id(tmp_path):
    extension_path = tmp_path / "chrome-extension"
    extension_path.mkdir()
    (extension_path / "manifest.json").write_text(
        json.dumps({"version": "1.5.0"}),
        encoding="utf-8",
    )
    (extension_path / "background.js").write_text(
        'const EXTENSION_BACKGROUND_BUILD_ID = "phase14-1-innertube-ios-timedtext-20261219-r8";\\n',
        encoding="utf-8",
    )

    assert intake.read_extension_build_identity(extension_path) == {
        "extension_version": "1.5.0",
        "background_build_id": "phase14-1-innertube-ios-timedtext-20261219-r8",
    }


def test_automation_profile_path_isolated_by_extension_build(tmp_path):
    extension_path = tmp_path / "chrome-extension"
    extension_path.mkdir()
    (extension_path / "manifest.json").write_text(
        json.dumps({"version": "1.5.7"}),
        encoding="utf-8",
    )
    background_path = extension_path / "background.js"
    background_path.write_text(
        'const EXTENSION_BACKGROUND_BUILD_ID = "phase14-1-transcript-panel-strict-discovery-20261220-r11";',
        encoding="utf-8",
    )

    old_profile = intake.automation_profile_path(
        extension_path,
        profile_root=tmp_path / "profiles",
    )
    background_path.write_text(
        'const EXTENSION_BACKGROUND_BUILD_ID = "phase14-1-transcript-panel-target-activation-20261222-r16";',
        encoding="utf-8",
    )
    new_profile = intake.automation_profile_path(
        extension_path,
        profile_root=tmp_path / "profiles",
    )

    assert old_profile != new_profile
    assert old_profile.name.endswith("phase14-1-transcript-panel-strict-discovery-20261220-r11")
    assert new_profile.name.endswith("phase14-1-transcript-panel-target-activation-20261222-r16")


def test_verify_extension_service_worker_build_rejects_a_stale_persistent_profile(tmp_path):
    extension_path = tmp_path / "chrome-extension"
    extension_path.mkdir()
    (extension_path / "manifest.json").write_text(
        json.dumps({"version": "1.5.0"}),
        encoding="utf-8",
    )
    (extension_path / "background.js").write_text(
        'const EXTENSION_BACKGROUND_BUILD_ID = "phase14-1-innertube-ios-timedtext-20261219-r8";\\n',
        encoding="utf-8",
    )

    class FakeWorker:
        url = "chrome-extension://test/background.js"

        def evaluate(self, _expression):
            return {
                "extension_version": "1.4.4",
                "background_build_id": "phase14-1-xml-isolated-20261218-r1",
            }

    class FakeContext:
        service_workers = [FakeWorker()]

    with pytest.raises(RuntimeError, match="different YouTube AI extension background worker"):
        intake.verify_extension_service_worker_build(FakeContext(), extension_path)


def test_verify_extension_service_worker_build_accepts_the_current_checkout(tmp_path):
    extension_path = tmp_path / "chrome-extension"
    extension_path.mkdir()
    (extension_path / "manifest.json").write_text(
        json.dumps({"version": "1.5.0"}),
        encoding="utf-8",
    )
    (extension_path / "background.js").write_text(
        'const EXTENSION_BACKGROUND_BUILD_ID = "phase14-1-innertube-ios-timedtext-20261219-r8";\\n',
        encoding="utf-8",
    )

    class FakeWorker:
        url = "chrome-extension://test/background.js"

        def evaluate(self, _expression):
            return {
                "extension_version": "1.5.0",
                "background_build_id": "phase14-1-innertube-ios-timedtext-20261219-r8",
            }

    class FakeContext:
        service_workers = [FakeWorker()]

    assert intake.verify_extension_service_worker_build(
        FakeContext(),
        extension_path,
    ) == {
        "extension_version": "1.5.0",
        "background_build_id": "phase14-1-innertube-ios-timedtext-20261219-r8",
    }


def test_generic_arabic_political_meeting_is_not_misclassified_as_an_interview():
    evidence = intake.infer_content_domain_evidence(
        "أميركا وإسرائيل بعد لقاء مارالاغو.. ما الذي تغير في حسابات المنطقة؟ | #ستوديو_وان_مع_فضيلة",
        "تقرير إخباري عن الرئيس الأميركي وتطورات المنطقة.",
    )

    assert evidence["domain"] == "news_explainers"
    assert evidence["source"] == "description"
    assert evidence["reason"] == "strong_description_match"
    assert not any(
        item["domain"] == "interviews_podcasts" and item["title_clues"]
        for item in evidence["matched_clues"]
    )


def test_specific_arabic_exclusive_meeting_with_guest_remains_interview_evidence():
    evidence = intake.infer_content_domain_evidence(
        "لقاء حصري مع الكاتب والباحث",
        "",
    )

    assert evidence["domain"] == "interviews_podcasts"
    assert evidence["source"] == "title"
    assert evidence["reason"] == "unique_title_match"

def test_arabic_long_history_discovery_adds_specific_full_length_query_phrases():
    queries = intake.build_candidate_search_queries("ar", "culture_history_arts", "long")
    assert "وثائقي عن نشأة بلاد الحجاز" in queries
    assert "فيلم وثائقي عن تاريخ الأندلس كامل" in queries
    assert "وثائقي تاريخي عربي 45 دقيقة" in queries
    assert "وثائقي تاريخي عربي ساعة كاملة" in queries
    assert len(queries) == len(set(queries))


@pytest.mark.parametrize(
    "title",
    [
        "العرب قبل قريش: من حكم الجزيرة العربية؟ | الممالك المنسية من سبأ إلى كندة والحيرة",
        "العرب في الأندلس.. ماذا بقي من حضارتهم في إسبانيا؟",
    ],
)
def test_u14_30_arabic_historical_titles_are_culture_title_evidence(title):
    evidence = intake.infer_content_domain_evidence(title, "علوم واقتصاد ودورة تعليمية في وصف القناة.")
    assert evidence["domain"] == "culture_history_arts"
    assert evidence["source"] == "title"
    assert evidence["reason"] == "unique_title_match"


@pytest.mark.parametrize("kind", ["forced", None])
def test_unknown_or_null_caption_kind_is_not_treated_as_manual(kind):
    track = {"languageCode": "ar", "kind": kind, "vssId": ".ar"}
    assert intake.find_requested_track([track], language="ar", generated=False) is None


def test_requested_track_selection_rejects_multiple_manual_tracks():
    tracks = [
        {"languageCode": "ar", "kind": "", "vssId": ".ar"},
        {"languageCode": "ar", "kind": "", "vssId": ".ar.1"},
    ]
    assert intake.find_requested_track(tracks, language="ar", generated=False) is None


@pytest.mark.parametrize(
    "track",
    [
        {"languageCode": "ar", "kind": ""},
        {"languageCode": "ar", "kind": "", "vssId": ".ar"},
    ],
)
def test_player_route_requires_vssid_and_usable_timedtext_url(track):
    track = {**track, "has_base_url": False}
    assert intake.find_requested_track([track], language="ar", generated=False, require_base_url=True) is None


def test_caption_track_diagnostic_omits_timedtext_urls_and_tokens():
    tracks = [
        {
            "languageCode": "ar", "kind": "", "name": "Arabic", "vssId": ".ar",
            "has_base_url": True, "baseUrl": "https://example.invalid/timedtext?token=secret"
        }
    ]
    diagnostic = intake.summarize_caption_track_inventory(tracks, language="ar", generated=False)
    assert diagnostic["usable_vss_id_count"] == 1
    assert diagnostic["usable_timedtext_url_count"] == 1
    assert ".ar" in json.dumps(diagnostic)
    assert "baseUrl" not in json.dumps(diagnostic)
    assert "secret" not in json.dumps(diagnostic)


def test_route_usable_track_is_filtered_before_exact_language_preference():
    tracks = [
        {"languageCode": "ar", "kind": "", "vssId": ".ar-no-url", "has_base_url": False},
        {"languageCode": "ar-SA", "kind": "", "vssId": ".ar-SA", "has_base_url": True},
    ]
    selected = intake.find_requested_track(
        tracks, language="ar", generated=False, require_base_url=True
    )
    assert selected is not None
    assert selected["languageCode"] == "ar-SA"


def test_track_diagnostic_counts_only_route_usable_candidates_as_preferred():
    tracks = [
        {"languageCode": "ar", "kind": "", "vssId": ".ar-no-url", "has_base_url": False},
        {"languageCode": "ar-SA", "kind": "", "vssId": ".ar-SA", "has_base_url": True},
    ]
    diagnostic = intake.summarize_caption_track_inventory(
        tracks, language="ar", generated=False, require_base_url=True
    )
    assert diagnostic["preferred_track_candidate_count"] == 1
    assert diagnostic["raw_preferred_track_candidate_count"] == 2


def test_arabic_long_history_discovery_queries_all_phrases_round_robin(monkeypatch):
    queries = ["phrase one", "phrase two", "phrase three"]
    pool = {
        "phrase one": [
            {"video_id": "A0000000001", "video_url": "https://www.youtube.com/watch?v=A0000000001"},
            {"video_id": "A0000000002", "video_url": "https://www.youtube.com/watch?v=A0000000002"},
        ],
        "phrase two": [
            {"video_id": "B0000000001", "video_url": "https://www.youtube.com/watch?v=B0000000001"},
            {"video_id": "B0000000002", "video_url": "https://www.youtube.com/watch?v=B0000000002"},
        ],
        "phrase three": [
            {"video_id": "C0000000001", "video_url": "https://www.youtube.com/watch?v=C0000000001"},
            {"video_id": "C0000000002", "video_url": "https://www.youtube.com/watch?v=C0000000002"},
        ],
    }
    calls = []

    def fake_discovery(page, query, limit, timeline_class):
        calls.append((query, limit, timeline_class))
        return pool[query][:limit]

    monkeypatch.setattr(intake, 'discover_candidates_for_timeline', fake_discovery)
    candidates, attempts = intake.discover_candidates_for_queries(
        object(), queries, 5, "long", diversify_queries=True
    )
    assert [call[0] for call in calls] == queries
    assert all(call[1] == 2 and call[2] == 'long' for call in calls)
    assert [item["video_id"] for item in candidates] == [
        "A0000000001", "B0000000001", "C0000000001", "A0000000002", "B0000000002"
    ]
    assert len(attempts) == 3

def test_generic_arabic_kingdoms_word_alone_does_not_force_culture_domain():
    evidence = intake.infer_content_domain_evidence("الممالك العربية اليوم.. ما الذي يحدث؟", "")
    assert evidence["domain"] is None



def test_non_education_queries_use_neutral_timeline_hints():
    cases = [
        ("en", "business_workplace", "long", "30 minutes or longer"),
        ("hi", "interviews_podcasts", "long", "30 मिनट या अधिक"),
        ("ar", "business_workplace", "medium", "10 إلى 30 دقيقة"),
    ]
    for language, domain, timeline_class, expected_hint in cases:
        query = intake.build_candidate_search_query(language, domain, timeline_class)
        assert expected_hint in query
        assert not any(
            clue in query.lower()
            for clue in ("lesson", "tutorial", "lecture")
        )
        assert not any(clue in query for clue in ("درس", "محاضرة", "ट्यूटोरियल"))


def test_domain_specific_query_variants_cover_remaining_manual_slots():
    expected = {
        ("en", "business_workplace", "short"): (
            "English workplace communication at work salary negotiation short format",
        ),
        ("en", "business_workplace", "long"): (
            "English workplace training business management corporate strategy 30 minutes full length",
        ),
        ("hi", "interviews_podcasts", "short"): (
            "Hindi short guest interview बातचीत साक्षात्कार पूरा इंटरव्यू",
        ),
        ("hi", "interviews_podcasts", "long"): (
            "Hindi full episode interview podcast guest बातचीत पूरा इंटरव्यू 30 मिनट",
        ),
        ("hi", "culture_history_arts", "medium"): (
            "Hindi history documentary civilization culture 15 minutes इतिहास सभ्यता",
        ),
        ("ar", "business_workplace", "medium"): (
            "إدارة الأعمال باللغة العربية من 10 إلى 30 دقيقة",
            "سوق العمل والتوظيف ومهارات البيع وإدارة الشركات",
        ),
    }
    for key, phrases in expected.items():
        queries = intake.build_candidate_search_queries(*key)
        for phrase in phrases:
            assert phrase in queries
        assert len(queries) == len(set(queries))


@pytest.mark.parametrize(
    "title",
    [
        "Business English for Starting a New Job | Real Workplace Conversations",
        "Real Business English Conversations in Working Day | Business English Learning",
        "Professional Business Meeting Conversations in 75 Minutes | Business English Learning",
        "How to Talk About Salary at Work in English - Business English Learning",
        "Level Up Your Business English for Management | Sound More Professional at Work | B2-C1 Podcast",
        "How to Speak English in Business Meetings | From Joining the Meeting to Making a Decision",
        "How to Talk to Clients at Work in English | Business English Speaking Practice",
        "كيف تحصل على وظيفة وتتطوّر مهنيًا | بودكاست فنجان",
        "واقع القطاع اللوجستي | بودكاست سقراط",
        "عصر اقتصاد السبوبة مع صلاح ابو المجد مع البودكاسترز",
        "الرحلة لتكون من بين افضل المدراء الماليين في الشرق الأوسط",
        "بودكاست اتجاه الحلقة - 2 | تحديات البحث عن عمل: هل الشهادة تكفي؟",
    ],
)
def test_specific_business_subject_title_outranks_generic_interview_format(title):
    evidence = intake.infer_content_domain_evidence(title, "")
    assert evidence["domain"] == "business_workplace"
    assert evidence["source"] == "title"
    assert evidence["reason"] == "specific_business_title_match"


def test_interview_format_remains_interviews_domain_without_business_subject_evidence():
    evidence = intake.infer_content_domain_evidence(
        "Akhilesh Yadav EXCLUSIVE: interview with a public figure",
        "Full podcast interview and conversation.",
    )
    assert evidence["domain"] == "interviews_podcasts"
    assert evidence["reason"] == "unique_title_match"


def test_player_inspection_failure_cache_skips_only_within_the_current_run():
    current_run_cache = {"abcdefghijk": "Page.wait_for_function: Timeout"}
    assert intake.player_inspection_failure_for_candidate(
        "abcdefghijk", current_run_cache
    ) == "Page.wait_for_function: Timeout"
    # Each new intake process constructs an empty cache, so the same transient
    # candidate is eligible for inspection again on the next run.
    next_run_cache = {}
    assert intake.player_inspection_failure_for_candidate(
        "abcdefghijk", next_run_cache
    ) is None



def test_role_only_guest_titles_do_not_override_interview_domain():
    for title in (
        "Podcast interview with founder",
        "Podcast interview with CEO",
        "Podcast interview with manager",
    ):
        evidence = intake.infer_content_domain_evidence(title, "")
        assert evidence["domain"] == "interviews_podcasts"
        assert evidence["reason"] == "unique_title_match"


def test_founder_interview_with_explicit_business_subject_is_business_domain():
    evidence = intake.infer_content_domain_evidence(
        "Founder podcast discusses business leadership and sales strategy",
        "",
    )
    assert evidence["domain"] == "business_workplace"
    assert evidence["reason"] == "specific_business_title_match"


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        (
            "The Art of Selling | فن البيع مع صلاح أبو المجد",
            "business_workplace",
        ),
        (
            "المبيعات_ Sales Part 2 || أربيا بيزنس للعلوم الادارية || الدكتور إبراهيم أبوالسعود",
            "business_workplace",
        ),
        (
            "المبيعات_ Sales Part 1 || أربيا بيزنس للعلوم الادارية || الدكتور إبراهيم أبوالسعود",
            "business_workplace",
        ),
        (
            "كيف تدرس السوق والمنافسين لتنمية مبيعاتك - مع عمر معتز General Manager For NymCard #145",
            "business_workplace",
        ),
        (
            "هل مدير المبيعات يبيع بنفسه للعملاء المهمين؟ | عيادة الشركات",
            "business_workplace",
        ),
        (
            "مندوب المبيعات مش مجرد بائع | الحلقة الأولى من كورس مندوب المبيعات",
            "business_workplace",
        ),
        (
            "هل انتهى عصر رجل المبيعات؟",
            "business_workplace",
        ),
        (
            "قوة الإدارة بالأهداف: ٧ قواعد لتحقيق نجاح مذهل في عملك ومشروعك - ثابت حجازي",
            "business_workplace",
        ),
        (
            "كيف تبيع أي شيء لأي إنسان: أسرار المبيعات من أعظم بائع في التاريخ",
            "business_workplace",
        ),
    ],
)
def test_arabic_sales_and_administrative_science_titles_are_business_domain(title, expected):
    evidence = intake.infer_content_domain_evidence(title, "")
    assert evidence["domain"] == expected
    assert evidence["source"] == "title"
    assert evidence["reason"] == "specific_business_title_match"


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        ("فن الرسم والتصوير", "culture_history_arts"),
        ("العلوم الطبيعية في العالم", "science_technology"),
        ("تعلم الإكسل من البداية إلى الاحتراف", "education_tutorials"),
    ],
)
def test_arabic_domain_lexicon_keeps_non_business_controls(title, expected):
    evidence = intake.infer_content_domain_evidence(title, "")
    assert evidence["domain"] == expected
    assert evidence["source"] == "title"


def test_arabic_study_verb_does_not_create_education_clue_inside_business_title():
    title = "كيف تدرس السوق والمنافسين لتنمية مبيعاتك"
    evidence = intake.infer_content_domain_evidence(title, "")
    assert evidence["domain"] == "business_workplace"
    education = next(
        (
            item for item in evidence["matched_clues"]
            if item["domain"] == "education_tutorials"
        ),
        None,
    )
    assert education is None or education["title_clues"] == []


def test_sales_and_ai_title_keeps_competing_science_evidence_ambiguous():
    evidence = intake.infer_content_domain_evidence(
        "هل انتهى عصر رجل المبيعات؟ | كيف غير الذكاء الاصطناعي والجيل Z قواعد البيع القديمة",
        "",
    )
    assert evidence["domain"] is None
    assert evidence["reason"] == "ambiguous_title_matches"


def test_manual_caption_search_variants_are_added_only_for_manual_slots():
    hindi_manual = intake.build_candidate_search_queries(
        "hi",
        "interviews_podcasts",
        "short",
        expected_generated=False,
    )
    arabic_manual = intake.build_candidate_search_queries(
        "ar",
        "business_workplace",
        "medium",
        expected_generated=False,
    )
    hindi_generated = intake.build_candidate_search_queries(
        "hi",
        "interviews_podcasts",
        "short",
        expected_generated=True,
    )
    arabic_generated = intake.build_candidate_search_queries(
        "ar",
        "business_workplace",
        "medium",
        expected_generated=True,
    )

    assert "हिंदी साक्षात्कार उपशीर्षक 10 मिनट" in hindi_manual
    assert "हिंदी विशेष बातचीत लघु इंटरव्यू हिंदी captions" in hindi_manual
    assert "إدارة المبيعات والتسويق بالعربية مع ترجمة عربية 10 إلى 30 دقيقة" in arabic_manual
    assert "العلوم الإدارية وإدارة الأعمال باللغة العربية مع ترجمة نصية" in arabic_manual
    assert not any("उपशीर्षक" in query or "captions" in query for query in hindi_generated)
    assert not any("ترجمة" in query or "تسميات توضيحية" in query for query in arabic_generated)


def test_manual_timeline_search_applies_subtitles_cc_filter_to_both_medium_buckets(monkeypatch):
    calls = []

    def fake_discover(
        _page,
        _query,
        _limit,
        *,
        long_only=False,
        medium_only=False,
        subtitles_only=False,
    ):
        calls.append((medium_only, long_only, subtitles_only))
        return []

    monkeypatch.setattr(intake, "discover_candidates", fake_discover)
    intake.discover_candidates_for_timeline(
        object(),
        "Arabic business",
        20,
        "medium",
        subtitles_only=True,
    )
    assert calls == [(True, False, True), (False, True, True)]


def test_manual_query_discovery_forwards_subtitles_filter_only_when_requested(monkeypatch):
    calls = []

    def fake_timeline(_page, query, _limit, timeline_class, *, subtitles_only=False):
        calls.append((query, timeline_class, subtitles_only))
        return [{
            "video_id": "A0000000001",
            "video_url": "https://www.youtube.com/watch?v=A0000000001",
        }]

    monkeypatch.setattr(intake, "discover_candidates_for_timeline", fake_timeline)
    candidates, attempts = intake.discover_candidates_for_queries(
        object(),
        ["Hindi interview"],
        1,
        "short",
        diversify_queries=True,
        subtitles_only=True,
    )

    assert calls == [("Hindi interview", "short", True)]
    assert candidates[0]["video_id"] == "A0000000001"
    assert attempts[0]["subtitles_cc_filter"] is True


def test_arabic_sales_history_subject_is_not_treated_as_a_superlative_modifier():
    evidence = intake.infer_content_domain_evidence(
        "تاريخ المبيعات في الحضارة العربية",
        "",
    )
    assert evidence["domain"] is None
    assert evidence["reason"] == "ambiguous_title_matches"
    assert any(
        item["domain"] == "culture_history_arts" and item["title_clues"]
        for item in evidence["matched_clues"]
    )



@pytest.mark.parametrize(
    ("title", "expected_reason"),
    [
        (
            "The Art of Marketing — for Good | Raja Rajamannar | TED",
            "unique_title_match",
        ),
        (
            "How Great Leaders Inspire Action | Simon Sinek | TED",
            "specific_business_title_match",
        ),
        (
            "TEDxNJIT - Donald Doane - The Science of Sales",
            "specific_business_title_match",
        ),
    ],
)
def test_reported_english_business_talk_titles_resolve_to_business_domain(
    title,
    expected_reason,
):
    evidence = intake.infer_content_domain_evidence(
        title,
        "TED publishes talks across science, culture, education and business.",
    )
    assert evidence["domain"] == "business_workplace"
    assert evidence["source"] == "title"
    assert evidence["reason"] == expected_reason


@pytest.mark.parametrize(
    ("title", "expected_domain"),
    [
        ("The Art of Painting | TED", "culture_history_arts"),
        ("The Science of Climate Change | TED", "science_technology"),
    ],
)
def test_contextual_art_and_science_exceptions_keep_non_business_controls(
    title,
    expected_domain,
):
    evidence = intake.infer_content_domain_evidence(title, "")
    assert evidence["domain"] == expected_domain
    assert evidence["source"] == "title"


def test_arabic_manual_discovery_includes_targeted_medium_business_topics():
    queries = intake.build_candidate_search_queries(
        "ar",
        "business_workplace",
        "medium",
        expected_generated=False,
    )
    generated_queries = intake.build_candidate_search_queries(
        "ar",
        "business_workplace",
        "medium",
        expected_generated=True,
    )

    manual_only_queries = (
        "قوة الإدارة بالأهداف ثابت حجازي بالعربية ترجمة نصية 10 إلى 30 دقيقة",
        "Selling is Serving Faiyaz Ahmed TEDx Arabic subtitles",
        "TEDx Arabic sales leadership business workplace 10 to 30 minutes captions",
    )
    assert all(query in queries for query in manual_only_queries)
    assert not any(query in generated_queries for query in manual_only_queries)
    assert len(queries) == len(set(queries))
