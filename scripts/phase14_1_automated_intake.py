"""Discover and index the Phase 14.1 corpus through an automated browser session.

The script launches Playwright's bundled Chromium with the repository extension,
searches YouTube for candidates, verifies the actual player caption track, lets
the extension submit that exact track, waits for the durable index, and writes
the acceptance manifest from observed player/index metadata.

No transcript text is copied into the manifest or report.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import re
import sys
import tempfile
import time
import uuid
from collections import Counter
from datetime import date, datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import (
    parse_qs,
    parse_qsl,
    urlencode,
    urlparse,
    urlsplit,
    urlunsplit,
)
from urllib.request import Request, urlopen
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

TEMPLATE_PATH = (
    PROJECT_ROOT
    / "evaluation_data"
    / "phase14_1_unseen_video_corpus.template.json"
)
MANIFEST_PATH = (
    PROJECT_ROOT
    / "evaluation_data"
    / "phase14_1_unseen_video_corpus.json"
)
REPORT_DIRECTORY = PROJECT_ROOT / "evaluation_reports"

# YouTube's 2026 search UI can render yt-lockup-view-model cards instead of
# the legacy ytd-video-renderer/#video-title structure. Keep both selectors,
# plus a generic watch-link fallback for thumbnail-only anchors.
SEARCH_RESULT_LINK_SELECTOR = (
    "a#video-title[href], "
    "a#video-title-link[href], "
    "a.ytLockupMetadataViewModelTitle[href], "
    "a.yt-lockup-metadata-view-model__title[href], "
    "a.ytLockupViewModelContentImage[href], "
    "yt-lockup-view-model a[href*='/watch?v='], "
    "ytd-video-renderer a[href*='/watch?v='], "
    "a[href*='/watch?v=']"
)

REQUIRED_NAMESPACE = "phase14-1-unseen-video-corpus-20261216"
EXPECTED_EMBEDDING_MODEL = (
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)
VIDEO_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{11}$")
FINGERPRINT_PATTERN = re.compile(r"^[0-9a-f]{64}$")
LANGUAGE_PRIORITY = ("en", "hi", "ur", "ar")
ACQUISITION_METHODS = (
    "youtube_player_timedtext",
    "youtube_transcript_panel",
)
TIMELINE_LIMITS = {"short_max": 600, "long_min": 1800}
# Player duration is a coarse impossibility bound only. The small tail allowance
# avoids rejecting boundary cases where the last caption extends past runtime.
DURATION_FILTER_TAIL_TOLERANCE_SECONDS = 10
# Current YouTube duration filters (3-20 minutes and over 20 minutes) are
# opaque, unstable search-ranking hints, not acceptance rules. The percent
# escapes are intentionally retained before urlencode(): YouTube expects the
# '=' padding to be double-escaped in the final search URL.
YOUTUBE_MEDIUM_DURATION_FILTER = "EgIYAw%3D%3D"
YOUTUBE_LONG_DURATION_FILTER = "EgIYAg%3D%3D"
# YouTube's Subtitles/CC feature filter. Combined tokens apply both the
# duration bucket and Subtitles/CC in one native search filter.
YOUTUBE_SUBTITLES_FILTER = "EgIoAQ%3D%3D"
YOUTUBE_MEDIUM_SUBTITLES_FILTER = "EgQYAygB%3D%3D"
YOUTUBE_LONG_SUBTITLES_FILTER = "EgQYAigB%3D%3D"
# Only the new r11 code is a stable "no UI" result. The r10
# NO_TRANSCRIPT_PANEL classification was ambiguous because its sole-expanded-
# panel fallback could mistake unrelated panels for the transcript.
NON_RETRYABLE_CAPTURE_FAILURE_CODES = frozenset({
    "NO_TRANSCRIPT_CONTROL",
})

# Search queries deliberately describe both the language and subject format.
# The active player, not the search result, remains authoritative for captions.
SEARCH_QUERIES: dict[tuple[str, str], str] = {
    ("en", "education_tutorials"): "English tutorial lesson teaching how-to",
    ("en", "interviews_podcasts"): "English interview podcast conversation",
    ("en", "science_technology"): "English science technology explainer documentary",
    ("en", "business_workplace"): "English business workplace career discussion",
    ("en", "news_explainers"): "English news explainer analysis report",
    ("en", "culture_history_arts"): "English history culture arts documentary",
    ("hi", "education_tutorials"): "Hindi tutorial course lesson पढ़ाई व्याख्या",
    ("hi", "interviews_podcasts"): "Hindi podcast interview बातचीत साक्षात्कार",
    ("hi", "science_technology"): "Hindi science technology explainer विज्ञान तकनीक",
    ("hi", "business_workplace"): "Hindi business career workplace discussion व्यापार",
    ("hi", "news_explainers"): "Hindi news explainer समाचार विश्लेषण",
    ("hi", "culture_history_arts"): "Hindi history culture arts documentary इतिहास संस्कृति",
    ("ar", "education_tutorials"): "شرح تعليمي درس باللغة العربية",
    ("ar", "interviews_podcasts"): "مقابلة بودكاست حوار عربي",
    ("ar", "science_technology"): "شرح علوم تكنولوجيا علمي باللغة العربية",
    ("ar", "business_workplace"): "إدارة الأعمال الاقتصاد الوظائف سوق العمل التوظيف عربي",
    ("ar", "news_explainers"): "شرح إخباري تحليل أخبار باللغة العربية",
    ("ar", "culture_history_arts"): "تاريخ ثقافة فنون وثائقي عربي",
}

# Domain/timeline-specific overrides avoid misleading generic hints. In
# in particular, lesson terms were a poor fit for Arabic news explainers.
TIMELINE_SEARCH_QUERY_OVERRIDES: dict[tuple[str, str, str], str] = {
    (
        "ar",
        "news_explainers",
        "medium",
    ): "أخبار اليوم تحليل سياسي نشرة إخبارية عربية تغطية الأحداث",
    (
        "ar",
        "news_explainers",
        "long",
    ): "نشرة إخبارية كاملة باللغة العربية تحليل إخباري تغطية إخبارية برنامج إخباري كامل أكثر من 30 دقيقة",
    (
        "ar",
        "culture_history_arts",
        "long",
    ): "وثائقي تاريخي كامل عن الحضارات العربية تاريخ الثقافة والفنون أفلام وثائقية أكثر من 30 دقيقة",
}

SEARCH_QUERY_VARIANTS: dict[tuple[str,str,str],tuple[str,...]] = {
    ("en","business_workplace","short"): (
        "English workplace communication at work salary negotiation short format",
        "English business meetings office communication under ten minutes",
        "English professional communication manager client meetings short video",
    ),
    ("en","business_workplace","long"): (
        "English workplace training business management corporate strategy 30 minutes full length",
        "English business leadership sales management long form 45 minutes",
        "English company management workplace communication full lecture 60 minutes",
    ),
    ("hi","interviews_podcasts","short"): (
        "Hindi short guest interview बातचीत साक्षात्कार पूरा इंटरव्यू",
        "Hindi expert interview short episode podcast बातचीत",
        "हिंदी में विशेष बातचीत साक्षात्कार 10 मिनट",
        "हिंदी लघु साक्षात्कार लेखक कलाकार खिलाड़ी से बातचीत",
        "Hindi short interview with guest Hindi conversation interview clip",
    ),
    ("hi","interviews_podcasts","long"): (
        "Hindi full episode interview podcast guest बातचीत पूरा इंटरव्यू 30 मिनट",
        "Hindi long form podcast full interview 45 minutes",
        "Hindi complete interview episode 60 minutes guest discussion",
    ),
    ("hi","culture_history_arts","medium"): (
        "Hindi history documentary civilization culture 15 minutes इतिहास सभ्यता",
        "Hindi historical documentary 20 minutes Indian history culture",
    ),
    ("ar","business_workplace","medium"): (
        "إدارة الأعمال باللغة العربية من 10 إلى 30 دقيقة",
        "سوق العمل والتوظيف ومهارات البيع وإدارة الشركات",
        "الموارد البشرية والإدارة والاقتصاد وريادة الأعمال",
        "القطاع اللوجستي وسلاسل الإمداد باللغة العربية",
    ),
    ("ar","news_explainers","medium"):(
        "أخبار عربية","نشرة إخبارية عربية","تحليل سياسي عربي","تقرير إخباري عربي"
    ),
    ("ar","culture_history_arts","long"):(
        "وثائقي تاريخي عربي",
        "تاريخ الحضارات العربية",
        "وثائقي عن التاريخ العربي",
        "وثائقي عن نشأة بلاد الحجاز",
        "وثائقي تاريخي عن الممالك العربية القديمة",
        "فيلم وثائقي عن تاريخ الأندلس كامل",
        "سلسلة وثائقية عن التاريخ العربي حلقة كاملة",
        "وثائقي عن تاريخ مصر والعالم العربي",
        "وثائقي تاريخي عربي 45 دقيقة",
        "وثائقي تاريخي عربي ساعة كاملة",
    ),
}

# Publisher-uploaded tracks are required for these Phase 14.1 slot profiles.
# These search phrases are discovery hints only; player track identity is authoritative.
MANUAL_TRACK_SEARCH_QUERY_VARIANTS: dict[tuple[str, str, str], tuple[str, ...]] = {
    ("hi", "interviews_podcasts", "short"): (
        "हिंदी साक्षात्कार उपशीर्षक 10 मिनट",
        "हिंदी विशेष बातचीत लघु इंटरव्यू हिंदी captions",
        "लेखक कलाकार खिलाड़ी से छोटी हिंदी बातचीत साक्षात्कार",
    ),
    ("ar", "business_workplace", "medium"): (
        "إدارة المبيعات والتسويق بالعربية مع ترجمة عربية 10 إلى 30 دقيقة",
        "الموارد البشرية وإدارة الشركات بالعربية تسميات توضيحية",
        "العلوم الإدارية وإدارة الأعمال باللغة العربية مع ترجمة نصية",
        "قوة الإدارة بالأهداف ثابت حجازي بالعربية ترجمة نصية 10 إلى 30 دقيقة",
        "Selling is Serving Faiyaz Ahmed TEDx Arabic subtitles",
        "TEDx Arabic sales leadership business workplace 10 to 30 minutes captions",
    ),
}



# Non-education slots should not inherit lesson/tutorial vocabulary from the
# educational search strategy. These terms only shape discovery ranking; actual
# player metadata and caption timestamps remain the admission authority.
GENERAL_TIMELINE_SEARCH_HINTS: dict[str, dict[str, str]] = {
    "short": {
        "en": "under 10 minutes",
        "hi": "10 मिनट से कम",
        "ar": "أقل من 10 دقائق",
    },
    "medium": {
        "en": "10 to 30 minutes",
        "hi": "10 से 30 मिनट",
        "ar": "10 إلى 30 دقيقة",
    },
    "long": {
        "en": "30 minutes or longer full-length",
        "hi": "30 मिनट या अधिक पूरा",
        "ar": "30 دقيقة فأكثر كامل",
    },
}


TIMELINE_SEARCH_HINTS: dict[str, dict[str, str]] = {
    "short": {
        "en": "quick short tutorial under 10 minutes",
        "hi": "छोटा त्वरित ट्यूटोरियल 10 मिनट",
        "ar": "شرح تعليمي قصير أقل من 10 دقائق",
    },
    "medium": {
        "en": "10 to 30 minute lesson",
        "hi": "10 से 30 मिनट का पाठ",
        "ar": "درس من 10 إلى 30 دقيقة",
    },
    "long": {
        "en": "long-form full-length lesson lecture",
        "hi": "लंबा पूर्ण पाठ व्याख्यान",
        "ar": "درس طويل كامل ومحاضرة كاملة",
    },
}


def build_candidate_search_query(
    language: str,
    domain: str,
    timeline_class: str,
) -> str:
    """Bias candidate discovery toward a slot's timeline class.

    These terms only shape YouTube search ranking. The indexed caption
    timestamps remain the sole source of timeline classification and admission.
    """
    base_query = SEARCH_QUERIES.get((language, domain))
    if not base_query:
        raise ValueError(
            f"No discovery query for language/domain {(language, domain)!r}."
        )
    hint_catalog = (
        TIMELINE_SEARCH_HINTS
        if domain == "education_tutorials"
        else GENERAL_TIMELINE_SEARCH_HINTS
    )
    timeline_hints = hint_catalog.get(timeline_class)
    hint = timeline_hints.get(language) if timeline_hints else None
    if not hint:
        raise ValueError(
            f"No {language!r} search hint for timeline class {timeline_class!r}."
        )
    override = TIMELINE_SEARCH_QUERY_OVERRIDES.get(
        (language, domain, timeline_class)
    )
    return override if override else f"{base_query} {hint}"



def build_candidate_search_queries(
    language: str,
    domain: str,
    timeline_class: str,
    *,
    expected_generated: bool | None = None,
) -> list[str]:
    """Return independent discovery phrases; none of them define admission."""
    primary=build_candidate_search_query(language,domain,timeline_class)
    variants=SEARCH_QUERY_VARIANTS.get((language,domain,timeline_class),())
    manual_variants=(
        MANUAL_TRACK_SEARCH_QUERY_VARIANTS.get((language,domain,timeline_class),())
        if expected_generated is False else ()
    )
    base=SEARCH_QUERIES.get((language,domain),"")
    result=[]
    for query in (primary,*variants,*manual_variants,base):
        cleaned=re.sub(r"\s+"," ",str(query or "")).strip()
        if cleaned and cleaned not in result: result.append(cleaned)
    return result


def build_youtube_search_url(
    query: str,
    *,
    long_only: bool = False,
    medium_only: bool = False,
    subtitles_only: bool = False,
) -> str:
    """Build a YouTube search URL with optional duration and caption filters.

    Manual-track discovery uses YouTube's Subtitles/CC feature filter. For
    medium corpus slots it is combined with each native duration bucket; the
    active player still decides exact language and manual/generated kind, and
    caption timestamps remain authoritative for timeline acceptance.
    """
    if long_only and medium_only:
        raise ValueError("A YouTube search cannot request two duration filters at once.")
    parameters = {"search_query": query, "hl": "en"}
    if subtitles_only:
        if long_only:
            parameters["sp"] = YOUTUBE_LONG_SUBTITLES_FILTER
        elif medium_only:
            parameters["sp"] = YOUTUBE_MEDIUM_SUBTITLES_FILTER
        else:
            parameters["sp"] = YOUTUBE_SUBTITLES_FILTER
    elif long_only:
        parameters["sp"] = YOUTUBE_LONG_DURATION_FILTER
    elif medium_only:
        parameters["sp"] = YOUTUBE_MEDIUM_DURATION_FILTER
    return "https://www.youtube.com/results?" + urlencode(parameters)


DOMAIN_STYLE_DEFAULTS = {
    "education_tutorials": "lecture_tutorial",
    "interviews_podcasts": "interview_podcast",
    "science_technology": "one_person_explainer",
    "business_workplace": "panel_discussion",
    "news_explainers": "news_presentation",
    "culture_history_arts": "documentary_narration",
}

# Arabic word boundaries must not use bare substring alternatives: for
# example, "مال" (money) is a substring of "شمال" (north). These patterns
# isolate whole Arabic lexical tokens while allowing selected inflection forms.
# Boundaries track Arabic letters, not all code points in the Arabic block;
# this keeps punctuation such as the Arabic question mark from joining a token.
ARABIC_LETTER_CLASS = r"\u0621-\u064A\u066E-\u06D3\u06FA-\u06FC"
ARABIC_WORD_BOUNDARY_LEFT = rf"(?<![{ARABIC_LETTER_CLASS}])"
ARABIC_WORD_BOUNDARY_RIGHT = rf"(?![{ARABIC_LETTER_CLASS}])"

DOMAIN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "interviews_podcasts",
        re.compile(
            r"podcast|interview|conversation|fireside|"
            r"साक्षात्कार|बातचीत|पॉडकास्ट|"
            r"مقابلة|بودكاست|حوار|"
            + ARABIC_WORD_BOUNDARY_LEFT
            + r"لقاء\s+(?:خاص|حصري)\s+مع"
            + ARABIC_WORD_BOUNDARY_RIGHT,
            re.IGNORECASE,
        ),
    ),
    (
        "news_explainers",
        re.compile(
            r"\bnews\b|headlines|bulletin|breaking|current affairs|"
            r"समाचार|खबर|ख़बर|ख़बर|न्यूज़|चुनाव|राजनीति|"
            + ARABIC_WORD_BOUNDARY_LEFT
            + r"(?:(?:هروب|فرار).{0,80}(?:الأسد|الرئيس|رئيس|القصر|الطائرة)|(?:الأسد|الرئيس|رئيس|القصر|الطائرة).{0,80}(?:هروب|فرار)|أخبار|الأخبار|عاجل|نشرة|انتخابات|سياسة|إخباري|إخبارية|تحذير|انقلاب|الانقلاب|إعدام|الإعدام|معتقل|المعتقلات|سجون|السجون|تعذيب|مجزرة|مجازر|احتجاجات|مظاهرات|قصف|هجوم|حرب|حكومة|رئيس|رئاسة|وزير|الأسبوع\s+وما\s+بعد|صباح\s+العربية|الصحف|الصحيفة|عناوين\s+الصحف)"
            + ARABIC_WORD_BOUNDARY_RIGHT,
            re.IGNORECASE,
        ),
    ),
    (
        "science_technology",
        re.compile(
            r"science(?!\s+of\s+sales\b)|technology|\btech\b|artificial intelligence|\bAI\b|"
            r"physics|chemistry|biology|space|computer|programming|"
            r"विज्ञान|तकनीक|टेक्नोलॉजी|कंप्यूटर|अंतरिक्ष|"
            r"تكنولوجيا|تقنية|ذكاء اصطناعي|الذكاء الاصطناعي|فيزياء|كيمياء|"
            + ARABIC_WORD_BOUNDARY_LEFT
            + r"(?:و|ب|ل|ك)?(?:ال)?علوم(?!\s+(?:الإدارية|الادارية|إدارية|ادارية|الإدارة|الادارة))"
            + ARABIC_WORD_BOUNDARY_RIGHT,
            re.IGNORECASE,
        ),
    ),
    (
        "business_workplace",
        re.compile(
            r"business|workplace|career|economy|finance|entrepreneur|startup|market|sales|selling|"
            r"व्यापार|व्यवसाय|करियर|अर्थव्यवस्था|वित्त|नौकरी|स्टार्टअप|"
            r"الأعمال|اقتصاد|وظائف|ريادة|سوق|شركة|المبيعات|مبيعات|البيع|"
            + ARABIC_WORD_BOUNDARY_LEFT
            + r"(?:المال|أموال|مالية|مال(?:ية|يات|ه|ها|هم)?)"
            + ARABIC_WORD_BOUNDARY_RIGHT,
            re.IGNORECASE,
        ),
    ),
    (
        "culture_history_arts",
        re.compile(
            r"\bhistory\b|\bhistorical\b|\bculture\b|\bart\b(?!\s+of\s+(?:selling|sales|marketing)\b)|\barts\b|"
            r"\bmusic\b|\bliterature\b|\bfilm\b|\bcinema\b|"
            r"\bdocumentary\b|\bcivilization\b|\bancient\b|\bbiography\b|"
            r"इतिहास|संस्कृति|कला|संगीत|साहित्य|फिल्म|सभ्यता|"
            + ARABIC_WORD_BOUNDARY_LEFT
            + r"(?:تاريخ|تاريخي|تاريخية|التاريخ|التاريخي|التاريخية|ثقافة|ثقافي|ثقافية|الثقافة|الثقافي|الثقافية|فنون|الفنون|(?:ال)?فن(?!\s+البيع)|موسيقى|الموسيقى|أدب|الأدب|سينما|السينما|حضارات|حضارة|الحضارات|الحضارة|وثائقي|وثائقية|الوثائقي|الوثائقية|الأندلس|الاندلس|أندلس|اندلس|الممالك\s+(?:المنسية|القديمة)|ممالك\s+(?:العرب|العربية القديمة)|سبأ|كندة|الحيرة|بلاد\s+الحجاز|تاريخ\s+الحجاز|حضارتهم|حضارتنا|حضارتها)"
            + ARABIC_WORD_BOUNDARY_RIGHT,
            re.IGNORECASE,
        ),
    ),
    (
        "education_tutorials",
        re.compile(
            r"tutorial|course|lesson|lecture|class|learn|how to|explained|"
            r"शिक्षा|पाठ|सीखें|ट्यूटोरियल|कोर्स|कक्षा|"
            + ARABIC_WORD_BOUNDARY_LEFT
            + r"(?:و|ب|ل|ك)?(?:ال)?(?:تعليم|درس|دروس|تعلم|تتعلم|يتعلم|نتعلم|دورة|دورات|شرح|محاضرة|محاضرات)"
            + ARABIC_WORD_BOUNDARY_RIGHT,
            re.IGNORECASE,
        ),
    ),
)

# A small set of high-specificity current-affairs markers can resolve
# generic channel-description boilerplate (for example "news", "breaking",
# "documentary", or "science") without allowing the expected slot to decide
# the answer. Generic words remain ordinary evidence, not tie-breakers.
STRONG_DOMAIN_DESCRIPTION_PATTERNS: dict[str, re.Pattern[str]] = {
    "news_explainers": re.compile(
        r"\b(?:election results?|parliamentary vote|government formation|"
        r"presidential election|political crisis|coup attempt|ceasefire agreement|"
        r"breaking news alert)\b|"
        + ARABIC_WORD_BOUNDARY_LEFT
        + r"(?:عاجل|نشرة|انتخابات|سياسة|إخباري|إخبارية|تحذير|انقلاب|الانقلاب|إعدام|الإعدام|معتقل|المعتقلات|سجون|السجون|تعذيب|مجزرة|مجازر|احتجاجات|مظاهرات|قصف|هجوم|حرب|حكومة|رئيس|رئاسة|وزير)"
        + ARABIC_WORD_BOUNDARY_RIGHT,
        re.IGNORECASE,
    ),
}


# High-specificity workplace/business subject terms can disambiguate a video's
# subject from a presentation format such as "podcast" or "conversation".
# This is title-only evidence and is intentionally narrower than the general
# business-domain lexicon.
SPECIFIC_BUSINESS_TITLE_PATTERN = re.compile(
    r"\b(?:business\s+english|workplace|working\s+day|at\s+work|"
    r"business\s+meetings?|salary|salaries|management|"
    r"clients?\s+at\s+work|new\s+job|job\s+skills?|"
    r"employment|corporate(?:\s+communication)?|office\s+communication|"
    r"professional\s+communication|sales\s+negotiation|sales|selling|"
    r"human\s+resources|business\s+leadership|great\s+leaders?\s+inspire\s+action)\b|"
    r"कार्यस्थल|नौकरी|रोजगार|वेतन|प्रबंधन|व्यवसाय|व्यापार|कार्यालय|"
    r"कॉर्पोरेट|बिक्री|कर्मचारी|"
    + ARABIC_WORD_BOUNDARY_LEFT
    + r"(?:فن\s+البيع|المبيعات|مبيعات(?:ك|ه|ها|هم)?|مدير\s+المبيعات|مندوب\s+المبيعات|رجل\s+المبيعات|"
    r"إدارة\s+المبيعات|ادارة\s+المبيعات|تنمية\s+المبيعات|زيادة\s+المبيعات|مهارات\s+البيع|"
    r"إدارة\s+بالأهداف|الإدارة\s+بالأهداف|"
    r"للعلوم\s+(?:الإدارية|الادارية)|(?:ال)?علوم\s+(?:الإدارية|الادارية)|"
    r"سوق\s+العمل|البحث\s+عن\s+عمل|إدارة\s+(?:الأعمال|الشركات)|"
    r"ريادة\s+الأعمال|الموارد\s+البشرية|"
    r"سلاسل\s+الإمداد|(?:القطاع\s+)?اللوجستي(?:ة)?|"
    r"وظيفة|وظائف|التوظيف|المدراء\s+الماليين|مدير\s+مالي|مديرة\s+مالية|"
    r"المال|اقتصاد(?:ي|ية)?|بزنس|الأعمال)"
    + ARABIC_WORD_BOUNDARY_RIGHT,
    re.IGNORECASE,
)


# In "greatest seller in history", history is a superlative modifier,
# not the video's subject. This narrow context lets specific business-title
# evidence win without suppressing genuine history content.
GENERIC_HISTORY_SUPERLATIVE_CONTEXT_PATTERN = re.compile(
    r"\b(?:greatest|best|biggest|largest|most successful|most famous|top)\b.{0,60}\b(?:in|of)\s+history\b|"
    + ARABIC_WORD_BOUNDARY_LEFT
    + r"(?:أعظم|أفضل|أكبر|أقوى|أنجح|أشهر).{0,60}في\s+التاريخ"
    + ARABIC_WORD_BOUNDARY_RIGHT,
    re.IGNORECASE,
)



STYLE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "interview_podcast",
        re.compile(
            r"podcast|interview|conversation|fireside|साक्षात्कार|बातचीत|पॉडकास्ट|مقابلة|بودكاست|حوار",
            re.IGNORECASE,
        ),
    ),
    (
        "panel_discussion",
        re.compile(
            r"panel|debate|roundtable|discussion|बहस|चर्चा|परिचर्चा|مناظرة|نقاش",
            re.IGNORECASE,
        ),
    ),
    (
        "news_presentation",
        re.compile(
            r"news|bulletin|headlines|समाचार|खबर|न्यूज़|أخبار|نشرة|إخباري",
            re.IGNORECASE,
        ),
    ),
    (
        "documentary_narration",
        re.compile(
            r"documentary|history|historical|biography|इतिहास|वृत्तचित्र|تاريخ|وثائقي",
            re.IGNORECASE,
        ),
    ),
    (
        "demonstration_walkthrough",
        re.compile(
            r"demo|demonstration|walkthrough|step.by.step|tutorial|प्रयोग|ट्यूटोरियल|شرح عملي|خطوة بخطوة",
            re.IGNORECASE,
        ),
    ),
    (
        "lecture_tutorial",
        re.compile(
            r"lecture|lesson|class|course|व्यास|कक्षा|पाठ|محاضرة|درس|دورة",
            re.IGNORECASE,
        ),
    ),
)



def read_extension_build_identity(extension_path: Path) -> dict[str, str]:
    """Read the manifest version and immutable background build ID from disk."""
    manifest_path = extension_path / "manifest.json"
    background_path = extension_path / "background.js"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        background = background_path.read_text(encoding="utf-8")
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(
            f"Could not read the extension build identity from {extension_path}: {error}"
        ) from error

    match = re.search(
        r'^const EXTENSION_BACKGROUND_BUILD_ID = ("[^"]+")\s*;',
        background,
        flags=re.MULTILINE,
    )
    if not match:
        raise RuntimeError(
            "The checked-out extension background.js does not declare "
            "EXTENSION_BACKGROUND_BUILD_ID."
        )

    version = manifest.get("version")
    if not isinstance(version, str) or not version.strip():
        raise RuntimeError("The extension manifest does not contain a valid version.")

    return {
        "extension_version": version,
        "background_build_id": json.loads(match.group(1)),
    }


def automation_profile_path(
    extension_path: Path,
    profile_root: Path | None = None,
) -> Path:
    """Use an isolated persistent Chromium profile for each immutable extension build.

    Reusing one profile across unpacked-extension upgrades can leave Chromium
    running a cached service worker from an older build. A build-scoped profile
    makes extension upgrades self-healing without deleting previous profiles.
    """
    identity = read_extension_build_identity(extension_path)
    safe_version = re.sub(r"[^A-Za-z0-9._-]+", "-", identity["extension_version"])
    safe_build_id = re.sub(
        r"[^A-Za-z0-9._-]+",
        "-",
        identity["background_build_id"],
    ).strip(".-_")
    if not safe_build_id:
        raise RuntimeError("The extension background build ID cannot form a profile name.")

    root = profile_root if profile_root is not None else Path(tempfile.gettempdir())
    return root / (
        f"youtube-chat-phase14-1-automation-profile-{safe_version}-{safe_build_id}"
    )


def verify_extension_service_worker_build(
    context: Any,
    extension_path: Path,
) -> dict[str, str]:
    """Fail before candidate discovery unless Chromium runs the checked-out worker."""
    expected = read_extension_build_identity(extension_path)
    workers = list(getattr(context, "service_workers", []) or [])
    worker = next(
        (candidate for candidate in workers if str(candidate.url).endswith("/background.js")),
        None,
    )
    if worker is None:
        raise RuntimeError(
            "The automation Chromium context has no YouTube AI background.js service worker."
        )

    try:
        loaded = worker.evaluate(
            """() => ({
                extension_version: chrome.runtime.getManifest().version,
                background_build_id: globalThis.__YTAI_BACKGROUND_BUILD_ID || null
            })"""
        )
    except Exception as error:
        raise RuntimeError(
            "Could not inspect the YouTube AI background service-worker build identity."
        ) from error

    if not isinstance(loaded, dict):
        raise RuntimeError(
            "The YouTube AI background service worker returned an invalid build identity."
        )

    if (
        loaded.get("extension_version") != expected["extension_version"]
        or loaded.get("background_build_id") != expected["background_build_id"]
    ):
        raise RuntimeError(
            "The automation Chromium profile is running a different YouTube AI extension "
            "background worker than the current checkout. "
            f"Expected {expected}; loaded {loaded}. "
            "Close Chromium instances using the Phase 14.1 automation profile, rename "
            "the profile directory, and rerun the single-slot probe. "
            "No candidate intake should proceed until this identity check passes."
        )

    return expected


def add_query_parameters(url: str, parameters: dict[str, str]) -> str:
    """Merge query parameters without corrupting an existing YouTube watch URL."""
    parsed = urlsplit(url)
    query = dict(parse_qsl(parsed.query, keep_blank_values=True))
    query.update({str(key): str(value) for key, value in parameters.items()})
    return urlunsplit(
        (
            parsed.scheme,
            parsed.netloc,
            parsed.path,
            urlencode(query),
            parsed.fragment,
        )
    )


def extract_video_id(value: str) -> str | None:
    """Extract an 11-character ID from a YouTube watch/share URL."""
    try:
        parsed = urlparse(value)
        host = (parsed.hostname or "").lower()
        if host in {"youtu.be", "www.youtu.be"}:
            candidate = parsed.path.strip("/").split("/", 1)[0]
        elif host in {"youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com"}:
            query_id = parse_qs(parsed.query).get("v", [None])[0]
            if query_id:
                candidate = query_id
            else:
                match = re.match(
                    r"^/(?:shorts|embed|live)/([A-Za-z0-9_-]{11})",
                    parsed.path,
                )
                candidate = match.group(1) if match else None
        else:
            candidate = None
    except (TypeError, ValueError):
        return None
    return candidate if candidate and VIDEO_ID_PATTERN.fullmatch(candidate) else None


def language_base(language_code: Any) -> str:
    return str(language_code or "").strip().lower().split("-", 1)[0]


def caption_track_label(track: dict[str, Any]) -> str:
    name = track.get("name")
    if isinstance(name, str):
        return name.strip()
    if isinstance(name, dict):
        if isinstance(name.get("simpleText"), str):
            return name["simpleText"].strip()
        runs = name.get("runs")
        if isinstance(runs, list):
            return "".join(
                str(run.get("text") or "")
                for run in runs
                if isinstance(run, dict)
            ).strip()
    return str(track.get("languageCode") or "Unknown")


def caption_track_matches_variant(
    track: dict[str, Any],
    *,
    generated: bool,
) -> bool:
    """Match the explicit YouTube generated marker or absent/empty manual kind."""
    kind = track.get("kind", "")
    if not isinstance(kind, str):
        return False
    kind = kind.strip().lower()
    return kind == ("asr" if generated else "")


def find_requested_track_candidates(
    tracks: list[dict[str, Any]],
    *,
    language: str,
    generated: bool,
    require_base_url: bool = False,
) -> list[dict[str, Any]]:
    """Filter by route-usable identity before preferring exact language-code matches."""
    matches = [
        track for track in tracks
        if isinstance(track, dict)
        and language_base(track.get("languageCode")) == language
        and caption_track_matches_variant(track, generated=generated)
        and str(track.get("vssId") or "").strip()
        and (not require_base_url or track.get("has_base_url") is True)
    ]
    exact_matches = [
        track for track in matches
        if str(track.get("languageCode") or "").strip().lower() == language
    ]
    return exact_matches or matches


def find_requested_track(
    tracks: list[dict[str, Any]],
    *,
    language: str,
    generated: bool,
    require_base_url: bool = False,
) -> dict[str, Any] | None:
    """Return one unambiguous track with a VSS ID and, when needed, timed-text URL."""
    candidates = find_requested_track_candidates(
        tracks,
        language=language,
        generated=generated,
        require_base_url=require_base_url,
    )
    return candidates[0] if len(candidates) == 1 else None


def summarize_caption_track_inventory(
    tracks: list[dict[str, Any]],
    *,
    language: str,
    generated: bool,
    require_base_url: bool = False,
) -> dict[str, Any]:
    """Return safe player track facts without caption URLs, PO tokens or transcript text."""
    valid_tracks = [track for track in tracks if isinstance(track, dict)]
    language_tracks = [
        track for track in valid_tracks
        if language_base(track.get("languageCode")) == language
    ]
    variant_tracks = [
        track for track in language_tracks
        if caption_track_matches_variant(track, generated=generated)
    ]
    exact_identity_tracks = [
        track for track in variant_tracks
        if str(track.get("vssId") or "").strip()
    ]
    exact_timedtext_tracks = [
        track for track in exact_identity_tracks
        if track.get("has_base_url") is True
    ]
    route_usable_tracks = exact_timedtext_tracks if require_base_url else exact_identity_tracks
    exact_language_usable_tracks = [
        track for track in route_usable_tracks
        if str(track.get("languageCode") or "").strip().lower() == language
    ]
    preferred = exact_language_usable_tracks or route_usable_tracks
    return {
        "available_track_count": len(valid_tracks),
        "available_track_language_counts": dict(sorted(Counter(
            language_base(track.get("languageCode")) or "unknown"
            for track in valid_tracks
        ).items())),
        "requested_language_track_count": len(language_tracks),
        "requested_variant_track_count": len(variant_tracks),
        "exact_language_variant_track_count": sum(
            str(track.get("languageCode") or "").strip().lower() == language
            for track in variant_tracks
        ),
        "raw_preferred_track_candidate_count": len(variant_tracks),
        "preferred_track_candidate_count": len(preferred),
        "usable_vss_id_count": len(exact_identity_tracks),
        "usable_timedtext_url_count": len(exact_timedtext_tracks),
        "requested_language_tracks": [
            {
                "language_code": track.get("languageCode") or None,
                "kind": track.get("kind") if "kind" in track else "",
                "vss_id": track.get("vssId") or None,
                "label": caption_track_label(track)[:100],
                "has_base_url": track.get("has_base_url") is True,
            }
            for track in language_tracks[:12]
        ],
    }


def classify_timeline(span_seconds: float) -> str:
    if span_seconds <= TIMELINE_LIMITS["short_max"]:
        return "short"
    if span_seconds >= TIMELINE_LIMITS["long_min"]:
        return "long"
    return "medium"


def candidate_duration_filter_reason(
    length_seconds: Any,
    timeline_class: str,
) -> str | None:
    """Reject only candidates whose player runtime cannot reach a slot's span.

    The transcript timestamp span remains the acceptance authority. Player
    duration is used only as a conservative pre-capture impossibility bound.
    """
    if timeline_class not in {"short", "medium", "long"}:
        raise ValueError(f"Unknown timeline class: {timeline_class!r}")

    try:
        duration = float(length_seconds)
    except (TypeError, ValueError, OverflowError):
        duration = 0.0

    if not math.isfinite(duration) or duration <= 0:
        return "The player did not expose a finite positive video duration."

    maximum_caption_end = (
        duration + DURATION_FILTER_TAIL_TOLERANCE_SECONDS
    )
    if (
        timeline_class == "medium"
        and maximum_caption_end <= TIMELINE_LIMITS["short_max"]
    ):
        return (
            f"Player duration {duration:.1f}s cannot reach the medium "
            f"caption-span requirement above {TIMELINE_LIMITS['short_max']}s, "
            f"even with a {DURATION_FILTER_TAIL_TOLERANCE_SECONDS}s caption-tail allowance."
        )
    if (
        timeline_class == "long"
        and maximum_caption_end < TIMELINE_LIMITS["long_min"]
    ):
        return (
            f"Player duration {duration:.1f}s cannot reach the long "
            f"caption-span requirement of {TIMELINE_LIMITS['long_min']}s, "
            f"even with a {DURATION_FILTER_TAIL_TOLERANCE_SECONDS}s caption-tail allowance."
        )
    return None


def is_youtube_shorts_url(value: str) -> bool:
    """Identify a final YouTube Shorts URL without relying on search-card URLs."""
    try:
        parsed = urlparse(str(value or ""))
    except (TypeError, ValueError):
        return False
    hostname = (parsed.hostname or "").lower()
    return (
        (hostname == "youtube.com" or hostname.endswith(".youtube.com"))
        and bool(re.match(r"^/shorts(?:/|$)", parsed.path, flags=re.IGNORECASE))
    )


def candidate_capture_prefilter(
    info: dict[str, Any],
    timeline_class: str,
    acquisition_method: str | None,
) -> tuple[str, str] | None:
    """Apply safe player-metadata filters before spending a browser capture attempt."""
    duration_reason = candidate_duration_filter_reason(
        info.get("length_seconds"),
        timeline_class,
    )
    if duration_reason:
        return "duration_filter", duration_reason

    page_url = str(info.get("page_url") or "")
    if (
        acquisition_method == "youtube_transcript_panel"
        and is_youtube_shorts_url(page_url)
    ):
        return (
            "route_filter",
            "YouTube resolved this candidate to a Shorts page, which does not expose "
            "the standard watch-page transcript panel required by this acquisition route.",
        )
    return None


def player_inspection_failure_for_candidate(
    video_id: str,
    failure_cache: dict[str, str],
) -> str | None:
    """Return a same-run inspection failure; a fresh process starts with no cache."""
    failure = failure_cache.get(video_id)
    return str(failure)[:300] if failure else None


def required_capture_method(
    language: str,
    route_counts: Counter[str],
) -> str | None:
    """Choose a real browser route that is still below its per-language minimum."""
    for method in ACQUISITION_METHODS:
        if route_counts[f"{language}:{method}"] < 2:
            return method
    return None



def load_prior_candidate_exclusions(
    report_directory: Path,
    *,
    language_code: str,
    expected_generated: bool,
    acquisition_method: str | None,
    extension_identity: dict[str, str],
) -> set[str]:
    """Return permanent failures from the exact same track, route and extension build.

    Historical reports without extension identity are deliberately ignored:
    their failure cannot be attributed safely to the current capture code.
    Timeouts and incomplete panel loads remain retryable because they may be transient.
    """
    if not acquisition_method or not report_directory.is_dir():
        return set()

    current_extension_identity = {
        "extension_version": extension_identity.get("extension_version"),
        "background_build_id": extension_identity.get("background_build_id"),
    }
    if any(
        not isinstance(value, str) or not value.strip()
        for value in current_extension_identity.values()
    ):
        raise ValueError(
            "Prior candidate exclusions require a valid extension version and background build ID."
        )

    excluded: set[str] = set()
    for report_path in sorted(
        report_directory.glob("phase14_1_automated_intake_*.json")
    ):
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(report, dict):
            continue
        report_extension_identity = report.get("extension_identity")
        if (
            not isinstance(report_extension_identity, dict)
            or report_extension_identity.get("extension_version")
                != current_extension_identity["extension_version"]
            or report_extension_identity.get("background_build_id")
                != current_extension_identity["background_build_id"]
        ):
            # Missing/older-build reports do not suppress this build's candidates.
            continue
        attempts = report.get("attempt_log", [])
        if not isinstance(attempts, list):
            continue
        for attempt in attempts:
            if not isinstance(attempt, dict):
                continue
            diagnostic = attempt.get("diagnostic")
            attempt_language = attempt.get("language_code")
            attempt_generated = attempt.get("expected_generated")
            if isinstance(diagnostic, dict):
                attempt_language = attempt_language or diagnostic.get("capture_language")
                if attempt_generated is None:
                    raw_generated = diagnostic.get("capture_generated")
                    if isinstance(raw_generated, str):
                        attempt_generated = raw_generated.lower() == "true"
            if (
                attempt.get("stage") != "browser_stage"
                or attempt.get("acquisition_method") != acquisition_method
                or attempt_language != language_code
                or attempt_generated is not expected_generated
            ):
                continue
            failure_code = attempt.get("failure_code")
            if not failure_code:
                diagnostic = attempt.get("diagnostic")
                preparation = (
                    diagnostic.get("preparation")
                    if isinstance(diagnostic, dict) else None
                )
                if isinstance(preparation, dict):
                    failure_code = preparation.get("error_code")
            if not failure_code:
                match = re.search(
                    r"\(([A-Z][A-Z0-9_]+)\)",
                    str(attempt.get("error") or ""),
                )
                failure_code = match.group(1) if match else None
            video_id = attempt.get("video_id")
            if (
                failure_code in NON_RETRYABLE_CAPTURE_FAILURE_CODES
                and isinstance(video_id, str)
                and VIDEO_ID_PATTERN.fullmatch(video_id)
            ):
                excluded.add(video_id)
    return excluded


def browser_capture_failure_code(
    failure: str | None,
    diagnostic: dict[str, Any],
) -> str | None:
    """Extract the extension's stable error code without storing transcript data."""
    preparation = diagnostic.get("preparation")
    if isinstance(preparation, dict) and preparation.get("error_code"):
        return str(preparation["error_code"])
    match = re.search(r"\(([A-Z][A-Z0-9_]+)\)", str(failure or ""))
    return match.group(1) if match else None



def infer_content_domain_evidence(
    title: str,
    description: str,
) -> dict[str, Any]:
    """Classify a candidate using source-ranked title/description evidence.

    A unique title match takes precedence over incidental words in a long
    description. Ambiguous title matches fail closed; description-only
    classification is allowed only when exactly one domain is supported.
    """
    title_text = str(title or "")
    description_text = str(description or "")[:12000]
    evidence: list[dict[str, Any]] = []

    for domain, pattern in DOMAIN_PATTERNS:
        title_clues = list(dict.fromkeys(
            match.group(0).strip()
            for match in pattern.finditer(title_text)
            if match.group(0).strip()
        ))[:6]
        description_clues = list(dict.fromkeys(
            match.group(0).strip()
            for match in pattern.finditer(description_text)
            if match.group(0).strip()
        ))[:6]
        strong_pattern = STRONG_DOMAIN_DESCRIPTION_PATTERNS.get(domain)
        strong_description_clues = (
            list(dict.fromkeys(
                match.group(0).strip()
                for match in strong_pattern.finditer(description_text)
                if match.group(0).strip()
            ))[:6]
            if strong_pattern else []
        )
        if title_clues or description_clues:
            evidence.append({
                "domain": domain,
                "title_clues": title_clues,
                "description_clues": description_clues,
                "strong_description_clues": strong_description_clues,
            })

    title_matches = [item for item in evidence if item["title_clues"]]
    if GENERIC_HISTORY_SUPERLATIVE_CONTEXT_PATTERN.search(title_text):
        title_matches = [
            item for item in title_matches
            if not (
                item["domain"] == "culture_history_arts"
                and item["title_clues"]
                and all(
                    clue.casefold() in {"history", "historical", "التاريخ"}
                    for clue in item["title_clues"]
                )
            )
        ]
    description_matches = [item for item in evidence if item["description_clues"]]
    strong_description_matches = [
        item for item in evidence if item["strong_description_clues"]
    ]
    title_domains = {item["domain"] for item in title_matches}
    specific_business_title = bool(
        SPECIFIC_BUSINESS_TITLE_PATTERN.search(title_text)
    )
    business_title_is_resolvable = (
        specific_business_title
        and title_domains.issubset({
            "business_workplace",
            "interviews_podcasts",
            "education_tutorials",
        })
    )

    # Topic-specific workplace/business title evidence outranks generic
    # interview/podcast/education format terms. It cannot override competing
    # explicit news, science, or culture/history title evidence.
    if business_title_is_resolvable:
        selected = "business_workplace"
        source = "title"
        reason = "specific_business_title_match"
    elif len(title_matches) == 1:
        selected = title_matches[0]["domain"]
        source = "title"
        reason = "unique_title_match"
    elif len(title_matches) > 1:
        selected = None
        source = "title"
        reason = "ambiguous_title_matches"
    elif len(strong_description_matches) == 1:
        selected = strong_description_matches[0]["domain"]
        source = "description"
        reason = "strong_description_match"
    elif len(strong_description_matches) > 1:
        selected = None
        source = "description"
        reason = "ambiguous_strong_description_matches"
    elif len(description_matches) == 1:
        selected = description_matches[0]["domain"]
        source = "description"
        reason = "unique_description_match"
    elif len(description_matches) > 1:
        selected = None
        source = "description"
        reason = "ambiguous_description_matches"
    else:
        selected = None
        source = None
        reason = "no_domain_clue"

    return {
        "domain": selected,
        "source": source,
        "reason": reason,
        "matched_clues": evidence,
    }


def infer_content_domain(title: str, description: str) -> str | None:
    """Return the uniquely supported player-metadata domain, if any."""
    return infer_content_domain_evidence(title, description)["domain"]


def infer_speaking_style(title: str, description: str, domain: str) -> str:
    """Infer style from metadata clues, falling back to the domain's search intent."""
    searchable = f"{title}\n{description[:8000]}"
    for style, pattern in STYLE_PATTERNS:
        if pattern.search(searchable):
            return style
    return DOMAIN_STYLE_DEFAULTS[domain]


def _dismiss_consent(page: Any) -> None:
    """Prefer rejecting optional cookies; do not accept all by default."""
    try:
        page.get_by_role(
            "button",
            name=re.compile(r"reject all|reject optional cookies", re.IGNORECASE),
        ).first.click(timeout=1200)
        page.wait_for_timeout(500)
    except Exception:
        pass


def _search_page_diagnostic(page: Any) -> dict[str, Any]:
    """Capture bounded, non-transcript diagnostics when search results do not render."""
    try:
        diagnostic = page.evaluate(
            """() => {
                const body = String(document.body?.innerText || "").replace(/\\s+/g, " ");
                const lower = body.toLowerCase();
                const count = selector => {
                    try { return document.querySelectorAll(selector).length; }
                    catch (_) { return 0; }
                };
                return {
                    url: location.href,
                    title: document.title || "",
                    legacy_result_count: count("a#video-title[href]"),
                    modern_title_count: count("a.ytLockupMetadataViewModelTitle[href], a.yt-lockup-metadata-view-model__title[href]"),
                    modern_card_count: count("yt-lockup-view-model"),
                    watch_link_count: count("a[href*='/watch?v=']"),
                    consent_prompt: /before you continue|consent/i.test(lower),
                    bot_challenge: /unusual traffic|not a robot|automated quer|captcha/i.test(lower),
                    no_results: /no results found|no results/i.test(lower),
                    body_excerpt: body.slice(0, 500)
                };
            }"""
        )
        return diagnostic if isinstance(diagnostic, dict) else {"diagnostic": "invalid page diagnostic"}
    except Exception as error:
        return {"diagnostic_error": str(error)[:300]}


def discover_candidates(
    page: Any,
    query: str,
    limit: int,
    *,
    long_only: bool = False,
    medium_only: bool = False,
    subtitles_only: bool = False,
) -> list[dict[str, str]]:
    search_url = build_youtube_search_url(
        query,
        long_only=long_only,
        medium_only=medium_only,
        subtitles_only=subtitles_only,
    )
    page.goto(search_url, wait_until="domcontentloaded", timeout=45000)
    _dismiss_consent(page)
    try:
        page.wait_for_function(
            """selector => Boolean(document.querySelector(selector)) ||
                /no results found|no results/i.test(String(document.body?.innerText || ""))""",
            arg=SEARCH_RESULT_LINK_SELECTOR,
            timeout=25000,
        )
    except Exception as error:
        diagnostic=_search_page_diagnostic(page)
        if diagnostic.get("no_results"): return []
        raise RuntimeError(
            "YouTube search results did not expose a candidate link or an explicit empty state. "
            + json.dumps(diagnostic,ensure_ascii=False,sort_keys=True)
            + "; original wait error: "+str(error)[:300]
        ) from error
    locator=page.locator(SEARCH_RESULT_LINK_SELECTOR)
    if locator.count()==0:
        diagnostic=_search_page_diagnostic(page)
        if diagnostic.get("no_results"): return []
        raise RuntimeError(
            "YouTube reported neither recognized links nor an explicit empty state. "
            +json.dumps(diagnostic,ensure_ascii=False,sort_keys=True)
        )
    candidates: list[dict[str, str]] = []
    seen: set[str] = set()
    stagnant_rounds = 0
    for _ in range(12):
        rows = locator.evaluate_all(
            """elements => elements.map(element => {
                const card = element.closest(
                    "yt-lockup-view-model, ytd-video-renderer, " +
                    "ytd-rich-item-renderer, ytd-grid-video-renderer"
                );
                const titleElement = card?.querySelector(
                    "a.ytLockupMetadataViewModelTitle, " +
                    "a.yt-lockup-metadata-view-model__title, " +
                    "a#video-title, a#video-title-link, h3 a[href*='/watch'], h3"
                );
                const title = titleElement?.getAttribute("title") ||
                    titleElement?.textContent ||
                    element.getAttribute("title") ||
                    element.textContent ||
                    "";
                return { href: element.href || "", title };
            })"""
        )
        previous_count = len(candidates)
        for row in rows:
            href = str(row.get("href") or "")
            video_id = extract_video_id(href)
            if not video_id or video_id in seen:
                continue
            seen.add(video_id)
            candidates.append(
                {
                    "video_id": video_id,
                    "video_url": f"https://www.youtube.com/watch?v={video_id}",
                    "search_title": re.sub(r"\s+", " ", row.get("title", "")).strip(),
                }
            )
            if len(candidates) >= limit:
                return candidates
        if len(candidates) == previous_count:
            stagnant_rounds += 1
        else:
            stagnant_rounds = 0
        if stagnant_rounds >= 2:
            break
        page.evaluate("window.scrollTo(0, document.documentElement.scrollHeight)")
        page.wait_for_timeout(750)
    return candidates


def discover_candidates_for_timeline(
    page: Any,
    query: str,
    limit: int,
    timeline_class: str,
    *,
    subtitles_only: bool = False,
) -> list[dict[str, str]]:
    """Merge native duration buckets that can contain a timeline slot.

    YouTube's native buckets are 3-20 minutes and over 20 minutes. Medium
    acceptance spans 10-30 minutes, so both buckets are searched and the
    player's duration prefilter enforces the exact 10-30-minute feasibility
    window. Long slots use over-20 results and retain the exact 30-minute gate.
    """
    if timeline_class == "medium":
        modes = ("medium", "long")
    elif timeline_class == "long":
        modes = ("long",)
    elif timeline_class == "short":
        modes = ("none",)
    else:
        raise ValueError(f"Unknown timeline class: {timeline_class!r}")

    candidates: list[dict[str, str]] = []
    seen: set[str] = set()
    bucket_errors: list[str] = []
    for mode in modes:
        mode_label = {
            "medium": "3_to_20_minutes",
            "long": "over_20_minutes",
            "none": "unfiltered",
        }[mode]
        try:
            rows = discover_candidates(
                page,
                query,
                limit,
                medium_only=(mode == "medium"),
                long_only=(mode == "long"),
                subtitles_only=subtitles_only,
            )
        except Exception as error:
            # A no-results page for one bucket must not suppress the other
            # bucket. In particular, medium corpus slots span both filters.
            bucket_errors.append(f"{mode_label}: {str(error)[:300]}")
            continue
        for candidate in rows:
            video_id = candidate["video_id"]
            if video_id in seen:
                continue
            seen.add(video_id)
            candidates.append(candidate)

    if not candidates and bucket_errors:
        raise RuntimeError(
            "YouTube candidate discovery produced no candidates; "
            + " | ".join(bucket_errors)
        )
    return candidates



def discover_candidates_for_queries(
    page: Any,
    queries: list[str],
    limit: int,
    timeline_class: str,
    *,
    diversify_queries: bool = False,
    subtitles_only: bool = False,
) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
    """Continue independent searches; optionally round-robin their unique results."""
    if not queries: raise ValueError("At least one candidate discovery query is required.")
    per_query_limit = (
        max(1, math.ceil(limit / len(queries)))
        if diversify_queries
        else max(10, math.ceil(limit / len(queries)))
    )
    candidates: list[dict[str, str]] = []
    candidate_buckets: list[list[dict[str, str]]] = []
    seen: set[str] = set()
    attempts: list[dict[str, Any]] = []
    for query in queries:
        if not diversify_queries and len(candidates) >= limit:
            break
        try:
            if subtitles_only:
                rows = discover_candidates_for_timeline(
                    page, query, per_query_limit, timeline_class, subtitles_only=True
                )
            else:
                rows = discover_candidates_for_timeline(
                    page, query, per_query_limit, timeline_class
                )
        except Exception as error:
            attempts.append({
                "query": query,
                "candidate_count": 0,
                "status": "error",
                "error": str(error)[:500],
            })
            if diversify_queries:
                candidate_buckets.append([])
            continue
        bucket: list[dict[str, str]] = []
        for candidate in rows:
            video_id = candidate["video_id"]
            if video_id in seen:
                continue
            seen.add(video_id)
            candidate["discovery_query"] = query
            bucket.append(candidate)
            if not diversify_queries and len(candidates) + len(bucket) >= limit:
                break
        added = len(bucket)
        if diversify_queries:
            candidate_buckets.append(bucket)
        else:
            candidates.extend(bucket)
        attempts.append({
            "query": query,
            "candidate_count": len(rows),
            "unique_candidates_added": added,
            "subtitles_cc_filter": subtitles_only,
            "status": "results" if rows else "empty",
        })
    if diversify_queries:
        max_rank = max((len(bucket) for bucket in candidate_buckets), default=0)
        for rank in range(max_rank):
            for bucket in candidate_buckets:
                if rank < len(bucket):
                    candidates.append(bucket[rank])
                    if len(candidates) >= limit:
                        return candidates, attempts
    return candidates[:limit], attempts


def read_player_info(page: Any, expected_video_id: str) -> dict[str, Any]:
    page.wait_for_function(
        """expectedId => {
            let playerResponse = null;
            try {
                playerResponse = document.getElementById("movie_player")
                    ?.getPlayerResponse?.();
            } catch (_) {}
            playerResponse = playerResponse || window.ytInitialPlayerResponse;
            const details = playerResponse?.videoDetails;
            const tracks = playerResponse?.captions
                ?.playerCaptionsTracklistRenderer?.captionTracks;
            return (
                details?.videoId === expectedId &&
                Array.isArray(tracks) &&
                tracks.length > 0
            );
        }""",
        arg=expected_video_id,
        timeout=15000,
    )
    info = page.evaluate(
        """() => {
            let playerResponse = null;
            try {
                playerResponse = document.getElementById("movie_player")
                    ?.getPlayerResponse?.();
            } catch (_) {}
            playerResponse = playerResponse || window.ytInitialPlayerResponse;
            const details = playerResponse?.videoDetails || {};
            const micro = playerResponse?.microformat
                ?.playerMicroformatRenderer || {};
            const tracks = playerResponse?.captions
                ?.playerCaptionsTracklistRenderer?.captionTracks || [];
            const text = value => {
                if (typeof value === "string") return value;
                if (value?.simpleText) return value.simpleText;
                if (Array.isArray(value?.runs)) {
                    return value.runs.map(run => run?.text || "").join("");
                }
                return "";
            };
            return {
                page_url: location.href,
                video_id: details.videoId || "",
                title: details.title || "",
                channel_name: details.author || "",
                channel_id: details.channelId || micro.externalChannelId || "",
                description: details.shortDescription || "",
                length_seconds: Number(details.lengthSeconds || 0),
                is_live: Boolean(
                    details.isLiveContent ||
                    micro.liveBroadcastDetails?.isLiveNow
                ),
                category: micro.category || "",
                caption_tracks: tracks.map(track => ({
                    languageCode: track.languageCode || "",
                    kind: track.kind === undefined ? "" : track.kind,
                    name: text(track.name),
                    vssId: track.vssId || "",
                    has_base_url: Boolean(track.baseUrl)
                }))
            };
        }"""
    )
    if info.get("video_id") != expected_video_id:
        raise RuntimeError("YouTube player metadata did not match the requested video.")
    return info


def request_json(url: str, timeout_seconds: float = 10.0) -> dict[str, Any] | None:
    request = Request(
        url,
        headers={"Accept": "application/json", "User-Agent": "Phase14.1-Corpus-Intake/1.0"},
    )
    try:
        with urlopen(request, timeout=timeout_seconds) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        try:
            body = error.read().decode("utf-8", errors="replace")
            parsed = json.loads(body)
            return parsed if isinstance(parsed, dict) else None
        except (OSError, json.JSONDecodeError):
            return None
    except (URLError, TimeoutError, OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def read_staged_capture(video_id: str) -> dict[str, Any] | None:
    staged_path = (
        PROJECT_ROOT
        / "data"
        / "browser_transcripts"
        / f"{video_id}.json"
    )
    try:
        payload = json.loads(staged_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict) or payload.get("video_id") != video_id:
        return None
    fingerprint = payload.get("fingerprint")
    if not isinstance(fingerprint, str) or not FINGERPRINT_PATTERN.fullmatch(fingerprint):
        return None
    if language_base(payload.get("language_code")) not in {"en", "hi", "ar"}:
        return None
    if type(payload.get("is_generated")) is not bool:
        return None
    if payload.get("acquisition_method") not in ACQUISITION_METHODS:
        return None
    return {
        "language_code": language_base(payload.get("language_code")),
        "is_generated": payload["is_generated"],
        "fingerprint": fingerprint,
        "acquisition_method": payload["acquisition_method"],
        "segment_count": len(payload.get("snippets") or []),
    }


def read_page_capture_diagnostic(page: Any) -> dict[str, Any]:
    """Read only safe URL/extension state needed to diagnose a missing browser capture."""
    try:
        value = page.evaluate(
            """() => {
                const url = new URL(window.location.href);
                const readJsonAttribute = (name) => {
                    const raw = document.documentElement?.getAttribute(name);
                    if (!raw) return null;
                    try { return JSON.parse(raw); } catch (_) { return raw; }
                };
                return {
                    video_id: url.searchParams.get("v") || "",
                    capture_language: url.searchParams.get("ytai_capture_language"),
                    capture_generated: url.searchParams.get("ytai_capture_generated"),
                    capture_method: url.searchParams.get("ytai_capture_method"),
                    content_script_version: document.documentElement?.getAttribute(
                        "data-youtube-ai-chat-content-version"
                    ),
                    preparation: readJsonAttribute(
                        "data-youtube-ai-chat-capture-preparation"
                    )
                };
            }"""
        )
    except Exception as error:
        return {"diagnostic_read_error": str(error)[:500]}
    return value if isinstance(value, dict) else {"diagnostic_read_error": "Invalid diagnostic response."}


def required_capture_start_timeout_seconds(
    configured_timeout_seconds: float,
    acquisition_method: str | None,
    video_length_seconds: float,
) -> float:
    """Cover the transcript-panel scroll budget plus a small staging margin.

    The extension uses min(240s, max(20s, 15s + duration * 60ms)) for
    rendered transcript-panel collection. Timed-text capture keeps the
    configured timeout because it does not perform the panel scroll.
    """
    configured = float(configured_timeout_seconds)
    if acquisition_method != "youtube_transcript_panel":
        return configured
    try:
        duration = float(video_length_seconds)
    except (TypeError, ValueError):
        return configured
    if not math.isfinite(duration) or duration <= 0:
        return configured
    panel_budget_seconds = min(240.0, max(20.0, 15.0 + duration * 0.06))
    return max(configured, float(math.ceil(panel_budget_seconds + 30.0)))


def wait_for_staged_capture(
    video_id: str,
    *,
    expected_language: str,
    expected_generated: bool,
    timeout_seconds: float,
    expected_acquisition_method: str | None = None,
    page: Any | None = None,
    poll_interval_seconds: float = 0.5,
) -> tuple[dict[str, Any] | None, str | None]:
    started = time.monotonic()
    while time.monotonic() - started < timeout_seconds:
        staged = read_staged_capture(video_id)
        if (
            staged
            and staged["language_code"] == expected_language
            and staged["is_generated"] is expected_generated
            and staged["segment_count"] > 0
            and (
                expected_acquisition_method is None
                or staged["acquisition_method"] == expected_acquisition_method
            )
        ):
            return staged, None
        if page is not None:
            diagnostic = read_page_capture_diagnostic(page)
            preparation = diagnostic.get("preparation")
            if isinstance(preparation, dict) and preparation.get("status") in {
                "failed",
                "runtime_error",
            }:
                error_code = str(preparation.get("error_code") or "BROWSER_CAPTURE_FAILED")
                error_message = re.sub(
                    r"\s+",
                    " ",
                    str(
                        preparation.get("error") or preparation.get("runtime_error") or
                        "The extension reported that browser caption preparation failed."
                    ),
                ).strip()[:500]
                return None, f"Extension capture preparation failed ({error_code}): {error_message}"
        time.sleep(poll_interval_seconds)
    return None, (
        "The extension did not stage the requested browser caption track "
        f"({expected_language}, generated={expected_generated}) within "
        f"{timeout_seconds:.0f} seconds."
    )


def wait_for_index(
    base_url: str,
    video_id: str,
    *,
    expected_fingerprint: str,
    vector_store_root: Path,
    total_timeout_seconds: float,
    capture_start_timeout_seconds: float,
    poll_interval_seconds: float,
) -> tuple[dict[str, Any] | None, str | None]:
    started = time.monotonic()
    endpoint = f"{base_url.rstrip('/')}/index/{video_id}"
    observed_job = False

    while time.monotonic() - started < total_timeout_seconds:
        payload = request_json(endpoint)
        if payload:
            state = payload.get("state")
            if state in {"queued", "building"}:
                observed_job = True
            if state == "ready" and payload.get("ready") is True:
                metadata = read_index_metadata(video_id, vector_store_root) or {}
                if metadata.get("transcript_fingerprint") == expected_fingerprint:
                    return payload, None
                observed_job = True
            if state == "failed":
                return None, (
                    str(payload.get("error_message") or payload.get("error_code") or "Index job failed.")
                )
        elapsed = time.monotonic() - started
        if not observed_job and elapsed >= capture_start_timeout_seconds:
            return None, "The extension did not submit a browser-caption index job."
        time.sleep(poll_interval_seconds)

    return None, (
        f"Index did not become ready with the staged transcript fingerprint "
        f"within {total_timeout_seconds:.0f} seconds."
    )


def read_index_metadata(video_id: str, vector_store_root: Path) -> dict[str, Any] | None:
    metadata_path = vector_store_root / video_id / "metadata.json"
    try:
        payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def validate_observed_index(
    metadata: dict[str, Any],
    slot: dict[str, Any],
) -> tuple[bool, str, str | None]:
    actual_language = language_base(metadata.get("transcript_language_code"))
    if actual_language != slot["expected_language_code"]:
        return False, f"Indexed language was {actual_language!r}.", None
    actual_generated = metadata.get("transcript_generated")
    if actual_generated is not slot["expected_generated"]:
        return False, "Indexed generated/manual caption type did not match the slot.", None
    if metadata.get("transcript_source") != "youtube_browser_captions":
        return False, "The ready index was not built from browser-captured captions.", None

    fingerprint = metadata.get("transcript_fingerprint")
    if not isinstance(fingerprint, str) or not FINGERPRINT_PATTERN.fullmatch(fingerprint):
        return False, "The ready index does not contain a valid transcript fingerprint.", None

    method = metadata.get("transcript_acquisition_method")
    if method not in ACQUISITION_METHODS:
        return False, f"Unknown browser capture method: {method!r}.", None

    span = metadata.get("transcript_timeline_span_seconds")
    if (
        not isinstance(span, (int, float))
        or isinstance(span, bool)
        or not math.isfinite(float(span))
        or span <= 0
    ):
        return False, "The ready index does not contain a valid caption timeline span.", None

    observed_timeline = classify_timeline(float(span))
    if observed_timeline != slot["expected_timeline_class"]:
        return (
            False,
            f"Caption timeline was {observed_timeline} ({float(span):.1f}s), "
            f"not {slot['expected_timeline_class']}.",
            method,
        )
    return True, f"Browser index verified; timeline span {float(span):.1f}s.", method


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
        stream.flush()
    temporary.replace(path)


def _load_manifest(template_path: Path, manifest_path: Path) -> dict[str, Any]:
    if manifest_path.is_file():
        try:
            current = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise RuntimeError(
                f"Existing manifest is unreadable; it will not be overwritten: {error}"
            ) from error

        if not isinstance(current, dict) or current.get("dataset_id") != (
            "phase14_1_unseen_video_corpus_v1"
        ):
            raise RuntimeError(
                "Existing manifest does not match the Phase 14.1 dataset; "
                "it will not be overwritten."
            )
        if not isinstance(current.get("cases"), list) or len(current["cases"]) != 30:
            raise RuntimeError(
                "Existing manifest does not contain the 30 Phase 14.1 slots; "
                "it will not be overwritten."
            )
        if current.get("manifest_status") not in {
            "candidate_intake_template",
            "automated_intake_in_progress",
            "ready_for_acceptance",
        }:
            raise RuntimeError(
                "Existing manifest has an unexpected status; it will not be overwritten."
            )
        current["manifest_status"] = "automated_intake_in_progress"
        current["description"] = (
            "Automatically discovered and player-verified candidate corpus. "
            "Acceptance readiness is set only after all 30 cases and coverage checks pass."
        )
        return current

    template = json.loads(template_path.read_text(encoding="utf-8"))
    manifest = copy.deepcopy(template)
    manifest["manifest_status"] = "automated_intake_in_progress"
    manifest["description"] = (
        "Automatically discovered and player-verified candidate corpus. "
        "Acceptance readiness is set only after all 30 cases and coverage checks pass."
    )
    return manifest


def _style_for_case(info: dict[str, Any], domain: str) -> str:
    return infer_speaking_style(
        str(info.get("title") or ""),
        str(info.get("description") or ""),
        domain,
    )


def _case_from_observation(
    slot: dict[str, Any],
    info: dict[str, Any],
    track: dict[str, Any],
    metadata: dict[str, Any],
    method: str,
) -> dict[str, Any]:
    style = _style_for_case(info, slot["content_domain"])
    span = float(metadata["transcript_timeline_span_seconds"])
    title = re.sub(r"\s+", " ", str(info.get("title") or "")).strip()
    channel_name = re.sub(r"\s+", " ", str(info.get("channel_name") or "")).strip()
    channel_id = str(info.get("channel_id") or "").strip()
    label = caption_track_label(track)
    return {
        **slot,
        "candidate_status": "accepted",
        "caption_verified_in_player": True,
        "video_id": info["video_id"],
        "video_url": f"https://www.youtube.com/watch?v={info['video_id']}",
        "video_title": title[:1000],
        "channel_name": channel_name[:300],
        "channel_id": channel_id,
        "speaking_style": style,
        "accent_or_variety": "not_assessed",
        "caption_track_label": label[:300],
        "verification_date": date.today().isoformat(),
        "verification_notes": (
            "Automated YouTube player verification confirmed the selected "
            f"{slot['expected_language_code']} caption track "
            f"({'auto-generated' if slot['expected_generated'] else 'publisher-uploaded'}); "
            f"the ready index independently confirmed browser source, {method}, "
            f"and a {span:.1f}s caption timeline. Content domain follows a "
            "multilingual player title/description classifier. Speaking style is "
            "inferred from title/description clues and may use the domain fallback; "
            "accent/variety was not assessed."
        ),
    }


def _existing_accepted_state(
    manifest: dict[str, Any],
    vector_store_root: Path,
) -> tuple[set[str], Counter[str], Counter[str], Counter[str], Counter[str]]:
    used_video_ids: set[str] = set()
    channel_counts: Counter[str] = Counter()
    route_counts: Counter[str] = Counter()
    route_counts_by_language: Counter[str] = Counter()
    style_counts_by_language: Counter[str] = Counter()

    for case in manifest.get("cases", []):
        if not isinstance(case, dict) or case.get("candidate_status") != "accepted":
            continue
        video_id = case.get("video_id")
        if not isinstance(video_id, str):
            continue
        used_video_ids.add(video_id)
        channel_id = case.get("channel_id")
        if isinstance(channel_id, str) and channel_id:
            channel_counts[channel_id] += 1
        metadata = read_index_metadata(video_id, vector_store_root) or {}
        method = metadata.get("transcript_acquisition_method")
        language = language_base(metadata.get("transcript_language_code"))
        if method in ACQUISITION_METHODS and language:
            route_counts[f"{language}:{method}"] += 1
        style = case.get("speaking_style")
        if style:
            style_counts_by_language[f"{case.get('expected_language_code')}:{style}"] += 1
    return (
        used_video_ids,
        channel_counts,
        route_counts,
        route_counts_by_language,
        style_counts_by_language,
    )


def run_automated_intake(
    *,
    template_path: Path,
    manifest_path: Path,
    base_url: str,
    max_results_per_search: int,
    index_timeout_seconds: float,
    capture_start_timeout_seconds: float,
    case_ids: set[str] | None = None,
    max_capture_attempts_per_slot: int | None = None,
    exclude_video_ids: set[str] | None = None,
) -> dict[str, Any]:
    from Backend.rag_system.config import (
        EMBEDDING_MODEL,
        RAG_INDEX_NAMESPACE,
        VECTOR_STORE_ROOT,
    )
    from scripts.phase14_1_unseen_video_corpus import (
        _protected_video_ids,
        validate_manifest,
    )

    if RAG_INDEX_NAMESPACE != REQUIRED_NAMESPACE:
        raise RuntimeError(
            f"Set RAG_INDEX_NAMESPACE={REQUIRED_NAMESPACE!r} before running this script; "
            f"observed {RAG_INDEX_NAMESPACE!r}."
        )
    if EMBEDDING_MODEL != EXPECTED_EMBEDDING_MODEL:
        raise RuntimeError(
            f"Expected embedding model {EXPECTED_EMBEDDING_MODEL!r}; "
            f"observed {EMBEDDING_MODEL!r}."
        )

    health = request_json(f"{base_url.rstrip('/')}/openapi.json")
    if not health:
        raise RuntimeError(
            f"Backend is not reachable at {base_url}. Start the Phase 14.1 backend first."
        )

    manifest = _load_manifest(template_path, manifest_path)
    cases = manifest.get("cases")
    if not isinstance(cases, list) or len(cases) != 30:
        raise RuntimeError("The Phase 14.1 template must contain exactly 30 target slots.")

    known_case_ids = {
        case.get("case_id") for case in cases if isinstance(case, dict)
    }
    selected_case_ids = set(case_ids) if case_ids else known_case_ids
    explicit_excluded_video_ids = set(exclude_video_ids or set())
    invalid_excluded_ids = sorted(
        video_id for video_id in explicit_excluded_video_ids
        if not isinstance(video_id, str) or not VIDEO_ID_PATTERN.fullmatch(video_id)
    )
    if invalid_excluded_ids:
        raise RuntimeError(
            "Invalid --exclude-video-id value(s): " + ", ".join(map(str, invalid_excluded_ids))
        )
    unknown_case_ids = selected_case_ids - known_case_ids
    if unknown_case_ids:
        raise RuntimeError(
            "Unknown Phase 14.1 case IDs: " + ", ".join(sorted(unknown_case_ids))
        )
    if max_capture_attempts_per_slot is not None and max_capture_attempts_per_slot < 1:
        raise RuntimeError("max_capture_attempts_per_slot must be positive.")

    processing_cases = [
        case for case in cases
        if isinstance(case, dict) and case.get("case_id") in selected_case_ids
    ]
    protected_ids = _protected_video_ids()
    (
        used_video_ids,
        channel_counts,
        route_counts,
        _route_counts_by_language,
        style_counts_by_language,
    ) = _existing_accepted_state(manifest, VECTOR_STORE_ROOT)

    # Resume accepted slots without changing their identity.
    accepted_case_ids = {
        case.get("case_id")
        for case in cases
        if isinstance(case, dict) and case.get("candidate_status") == "accepted"
    }
    candidate_cache: dict[tuple[str, str, str, bool], list[dict[str, str]]] = {}
    candidate_discovery_attempts: dict[tuple[str, str, str, bool], list[dict[str, Any]]] = {}
    info_cache: dict[str, dict[str, Any]] = {}
    # Run-scoped negative cache: failed player inspections are retried in the
    # next process, but not repeated for a shared candidate pool in this run.
    player_inspection_failure_cache: dict[str, str] = {}
    attempt_log: list[dict[str, Any]] = []
    slot_failures: list[str] = []
    prior_exclusions_by_case: dict[str, set[str]] = {}

    try:
        from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
        from playwright.sync_api import sync_playwright
    except ImportError as error:
        raise RuntimeError(
            "Playwright is not installed. Run: "
            "python -m pip install -r requirements-phase14-automation.txt"
        ) from error

    extension_path = PROJECT_ROOT / "chrome-extension"
    profile_path = automation_profile_path(extension_path)
    profile_path.mkdir(parents=True, exist_ok=True)
    print(f"[chromium-profile] using build-isolated profile: {profile_path}")

    with sync_playwright() as playwright:
        context = playwright.chromium.launch_persistent_context(
            str(profile_path),
            channel="chromium",
            headless=False,
            viewport={"width": 1440, "height": 1000},
            args=[
                f"--disable-extensions-except={extension_path}",
                f"--load-extension={extension_path}",
                "--no-first-run",
                "--no-default-browser-check",
            ],
        )
        try:
            if not context.service_workers:
                try:
                    context.wait_for_event("serviceworker", timeout=20000)
                except PlaywrightTimeoutError as error:
                    raise RuntimeError(
                        "The YouTube AI extension service worker did not start in Chromium."
                    ) from error
            if not context.service_workers:
                raise RuntimeError("The YouTube AI extension was not loaded.")

            extension_identity = verify_extension_service_worker_build(
                context,
                extension_path,
            )
            print(
                "[extension-preflight] verified extension version "
                f"{extension_identity['extension_version']} "
                f"with background build {extension_identity['background_build_id']}"
            )

            page = context.pages[0] if context.pages else context.new_page()

            for slot in processing_cases:
                if slot.get("case_id") in accepted_case_ids:
                    continue

                language = slot["expected_language_code"]
                domain = slot["content_domain"]
                timeline_class = str(slot["expected_timeline_class"])
                expected_generated = slot["expected_generated"] is True
                query_key = (language, domain, timeline_class, expected_generated)
                slot_capture_method = required_capture_method(language, route_counts)
                prior_excluded_ids = load_prior_candidate_exclusions(
                    REPORT_DIRECTORY,
                    language_code=language,
                    expected_generated=slot["expected_generated"],
                    acquisition_method=slot_capture_method,
                    extension_identity=extension_identity,
                )
                prior_exclusions_by_case[str(slot["case_id"])] = prior_excluded_ids
                slot_excluded_ids = explicit_excluded_video_ids | prior_excluded_ids
                if query_key not in candidate_cache:
                    try:
                        queries=build_candidate_search_queries(
                            language,
                            domain,
                            timeline_class,
                            expected_generated=expected_generated,
                        )
                    except ValueError as error:
                        slot_failures.append(f"{slot['case_id']}: {error}")
                        continue
                    candidate_cache[query_key], candidate_discovery_attempts[query_key] = (
                        discover_candidates_for_queries(
                            page,
                            queries,
                            max_results_per_search,
                            timeline_class,
                            diversify_queries=not expected_generated,
                            subtitles_only=not expected_generated,
                        )
                    )
                    if not candidate_cache[query_key]:
                        attempt_log.append({
                            "case_id":slot["case_id"],"stage":"discovery","query_plan":queries,
                            "duration_filters_applied":(
                                ["3_to_20_minutes","over_20_minutes"] if timeline_class=="medium"
                                else ["over_20_minutes"] if timeline_class=="long" else []
                            ),
                            "query_attempts":candidate_discovery_attempts[query_key],
                            "reason":"No candidates returned across the complete query plan."
                        })

                accepted = False
                capture_attempts_for_slot = 0
                for candidate in candidate_cache[query_key]:
                    video_id = candidate["video_id"]
                    if video_id in protected_ids or video_id in used_video_ids:
                        continue
                    if video_id in slot_excluded_ids:
                        attempt_log.append(
                            {
                                "case_id": slot["case_id"],
                                "video_id": video_id,
                                "stage": "candidate_excluded",
                                "acquisition_method": slot_capture_method,
                                "reason": (
                                    "Explicit exclusion or a prior non-retryable "
                                    "same-track, same-route transcript UI failure."
                                ),
                            }
                        )
                        continue

                    if video_id not in info_cache:
                        cached_inspection_failure = player_inspection_failure_for_candidate(
                            video_id,
                            player_inspection_failure_cache,
                        )
                        if cached_inspection_failure is not None:
                            attempt_log.append(
                                {
                                    "case_id": slot["case_id"],
                                    "video_id": video_id,
                                    "stage": "player_inspection_cached_skip",
                                    "prior_error": cached_inspection_failure,
                                    "reason": (
                                        "Skipped a duplicate player inspection after a "
                                        "failure earlier in this intake run. The candidate "
                                        "remains eligible in a later run."
                                    ),
                                }
                            )
                            continue
                        # Inspect metadata first without allowing the extension
                        # to create an index for a candidate that may fail the
                        # domain, caption-track or basic-video filters.
                        inspection_url = add_query_parameters(
                            candidate["video_url"],
                            {"ytai_capture_inspect": "1"},
                        )
                        try:
                            page.goto(
                                inspection_url,
                                wait_until="domcontentloaded",
                                timeout=45000,
                            )
                            _dismiss_consent(page)
                            page.wait_for_selector(
                                "#youtube-ai-chat-launcher",
                                timeout=20000,
                            )
                            info_cache[video_id] = read_player_info(page, video_id)
                        except Exception as error:
                            error_text = str(error)[:1000]
                            player_inspection_failure_cache[video_id] = error_text[:300]
                            attempt_log.append(
                                {
                                    "case_id": slot["case_id"],
                                    "video_id": video_id,
                                    "stage": "player",
                                    "error": error_text,
                                    "retryable": True,
                                    "retry_scope": "next_intake_run",
                                }
                            )
                            continue

                    info = info_cache[video_id]
                    if info.get("is_live"):
                        continue

                    requested_method = required_capture_method(language, route_counts)
                    prefilter = candidate_capture_prefilter(
                        info,
                        timeline_class,
                        requested_method,
                    )
                    if prefilter:
                        filter_stage, filter_reason = prefilter
                        attempt_log.append(
                            {
                                "case_id": slot["case_id"],
                                "video_id": video_id,
                                "stage": filter_stage,
                                "acquisition_method": requested_method,
                                "expected_timeline_class": timeline_class,
                                "candidate_duration_seconds": info.get("length_seconds"),
                                "candidate_url": info.get("page_url") or candidate.get("video_url"),
                                "reason": filter_reason,
                            }
                        )
                        continue

                    if not info.get("title") or not info.get("channel_name") or not info.get("channel_id"):
                        continue

                    domain_evidence = infer_content_domain_evidence(
                        str(info.get("title") or ""),
                        str(info.get("description") or ""),
                    )
                    observed_domain = domain_evidence["domain"]
                    if observed_domain != domain:
                        attempt_log.append(
                            {
                                "case_id": slot["case_id"],
                                "video_id": video_id,
                                "stage": "domain_filter",
                                "candidate_title": str(info.get("title") or "")[:300],
                                "candidate_channel_name": str(info.get("channel_name") or "")[:160],
                                "expected_domain": domain,
                                "observed_domain": observed_domain,
                                "domain_evidence": domain_evidence,
                                "reason": (
                                    f"Player metadata mapped to {observed_domain!r}, "
                                    f"not requested domain {domain!r}; "
                                    f"classification={domain_evidence['reason']}."
                                ),
                            }
                        )
                        continue

                    caption_tracks = info.get("caption_tracks", [])
                    track_diagnostic = summarize_caption_track_inventory(
                        caption_tracks,
                        language=language,
                        generated=slot["expected_generated"],
                        require_base_url=requested_method == "youtube_player_timedtext",
                    )
                    track = find_requested_track(
                        caption_tracks,
                        language=language,
                        generated=slot["expected_generated"],
                        require_base_url=requested_method == "youtube_player_timedtext",
                    )
                    if track is None:
                        if track_diagnostic["requested_language_track_count"] == 0:
                            rejection_reason = f"The active player did not expose the requested language {language!r}."
                        elif track_diagnostic["requested_variant_track_count"] == 0:
                            rejection_reason = "The player exposed the language but not the requested generated/manual variant."
                        elif track_diagnostic["preferred_track_candidate_count"] > 1:
                            rejection_reason = "Multiple tracks matched the requested language/variant; refusing arbitrary selection."
                        elif track_diagnostic["usable_vss_id_count"] == 0:
                            rejection_reason = "The matching track lacked an exact VSS ID required for track verification."
                        elif requested_method == "youtube_player_timedtext" and track_diagnostic["usable_timedtext_url_count"] == 0:
                            rejection_reason = "The matching track lacked a usable timed-text URL for the requested player route."
                        else:
                            rejection_reason = "The requested caption track could not be selected unambiguously."
                        attempt_log.append({
                            "case_id": slot["case_id"],
                            "video_id": video_id,
                            "stage": "caption_filter",
                            "requested_language": language,
                            "expected_generated": slot["expected_generated"],
                            "caption_track_inventory": track_diagnostic,
                            "reason": rejection_reason,
                        })
                        continue
                    expected_generated_value = (
                        "true" if slot["expected_generated"] else "false"
                    )
                    if (
                        max_capture_attempts_per_slot is not None
                        and capture_attempts_for_slot >= max_capture_attempts_per_slot
                    ):
                        attempt_log.append(
                            {
                                "case_id": slot["case_id"],
                                "video_id": video_id,
                                "stage": "capture_probe_limit",
                                "reason": (
                                    "Reached max_capture_attempts_per_slot="
                                    f"{max_capture_attempts_per_slot}."
                                ),
                            }
                        )
                        break
                    capture_attempts_for_slot += 1
                    candidate_capture_timeout_seconds = required_capture_start_timeout_seconds(
                        capture_start_timeout_seconds,
                        requested_method,
                        info.get("length_seconds") or 0,
                    )
                    current_query = parse_qs(urlparse(page.url).query)
                    page_matches_request = (
                        extract_video_id(page.url) == video_id
                        and current_query.get("ytai_capture_language", [None])[0] == language
                        and current_query.get("ytai_capture_generated", [None])[0]
                            == expected_generated_value
                        and current_query.get("ytai_capture_method", [None])[0]
                            == requested_method
                    )
                    if not page_matches_request:
                        capture_parameters = {
                            "ytai_capture_language": language,
                            "ytai_capture_generated": expected_generated_value,
                        }
                        if requested_method:
                            capture_parameters["ytai_capture_method"] = requested_method
                        capture_url = add_query_parameters(
                            candidate["video_url"],
                            capture_parameters,
                        )
                        if extract_video_id(page.url) == video_id:
                            # YouTube may treat a same-video query change as SPA
                            # navigation and keep the old content-script state.
                            # Change the URL without firing SPA events, then
                            # reload so the document initializer captures the
                            # requested language/variant exactly once.
                            page.evaluate(
                                "(targetUrl) => window.history.replaceState({}, '', targetUrl)",
                                capture_url,
                            )
                            page.reload(
                                wait_until="domcontentloaded",
                                timeout=45000,
                            )
                        else:
                            page.goto(
                                capture_url,
                                wait_until="domcontentloaded",
                                timeout=45000,
                            )
                    else:
                        # A previous visit to this exact URL may already have
                        # completed or failed while the SPA content script still
                        # remembers that video as ready. Reload to create a fresh
                        # document and guarantee another exact-track request.
                        page.reload(
                            wait_until="domcontentloaded",
                            timeout=45000,
                        )
                    page.wait_for_selector(
                        "#youtube-ai-chat-launcher",
                        timeout=20000,
                    )

                    staged, failure = wait_for_staged_capture(
                        video_id,
                        expected_language=language,
                        expected_generated=slot["expected_generated"],
                        timeout_seconds=candidate_capture_timeout_seconds,
                        expected_acquisition_method=requested_method,
                        page=page,
                    )
                    if failure or staged is None:
                        diagnostic = read_page_capture_diagnostic(page)
                        failure_code = browser_capture_failure_code(failure, diagnostic)
                        attempt_log.append(
                            {
                                "case_id": slot["case_id"],
                                "video_id": video_id,
                                "stage": "browser_stage",
                                "acquisition_method": requested_method,
                                "language_code": language,
                                "expected_generated": slot["expected_generated"],
                                "failure_code": failure_code,
                                "retryable": (
                                    failure_code not in NON_RETRYABLE_CAPTURE_FAILURE_CODES
                                ),
                                "error": failure or "No valid staged browser caption capture.",
                                "diagnostic": diagnostic,
                            }
                        )
                        print(
                            f"[browser-stage-failed] {video_id}: "
                            f"request={diagnostic.get('preparation')!r} "
                            f"url_track=({diagnostic.get('capture_language')}, "
                            f"{diagnostic.get('capture_generated')}, "
                            f"{diagnostic.get('capture_method')})"
                        )
                        continue

                    status, failure = wait_for_index(
                        base_url,
                        video_id,
                        expected_fingerprint=staged["fingerprint"],
                        vector_store_root=VECTOR_STORE_ROOT,
                        total_timeout_seconds=index_timeout_seconds,
                        capture_start_timeout_seconds=candidate_capture_timeout_seconds,
                        poll_interval_seconds=2.0,
                    )
                    if failure:
                        attempt_log.append(
                            {
                                "case_id": slot["case_id"],
                                "video_id": video_id,
                                "stage": "index",
                                "error": failure,
                            }
                        )
                        continue
                    metadata = read_index_metadata(video_id, VECTOR_STORE_ROOT)
                    if metadata is None:
                        attempt_log.append(
                            {
                                "case_id": slot["case_id"],
                                "video_id": video_id,
                                "stage": "metadata",
                                "error": "The ready index did not contain metadata.json.",
                            }
                        )
                        continue

                    if (
                        metadata.get("transcript_fingerprint") != staged["fingerprint"]
                        or metadata.get("transcript_acquisition_method")
                            != staged["acquisition_method"]
                    ):
                        attempt_log.append(
                            {
                                "case_id": slot["case_id"],
                                "video_id": video_id,
                                "stage": "provenance_match",
                                "reason": "The ready index fingerprint or capture method differs from the staged browser transcript.",
                            }
                        )
                        continue

                    valid, detail, method = validate_observed_index(metadata, slot)
                    if not valid:
                        attempt_log.append(
                            {
                                "case_id": slot["case_id"],
                                "video_id": video_id,
                                "stage": "index_validation",
                                "reason": detail,
                            }
                        )
                        continue

                    # Do not fill all slots with one capture route. Ensure both
                    # routes are represented at least twice for each language.
                    route_key = f"{language}:{method}"
                    other_method = next(
                        item for item in ACQUISITION_METHODS if item != method
                    )
                    other_route_key = f"{language}:{other_method}"
                    if (
                        route_counts[route_key] >= 2
                        and route_counts[other_route_key] < 2
                    ):
                        attempt_log.append(
                            {
                                "case_id": slot["case_id"],
                                "video_id": video_id,
                                "stage": "capture_route_balance",
                                "reason": (
                                    f"{method} already has two accepted {language} cases; "
                                    f"still need {other_method}."
                                ),
                            }
                        )
                        continue

                    channel_id = str(info["channel_id"])
                    if channel_counts[channel_id] >= 2:
                        continue

                    speaking_style = _style_for_case(info, domain)
                    language_styles = {
                        key.split(":", 1)[1]
                        for key, count in style_counts_by_language.items()
                        if count > 0 and key.startswith(f"{language}:")
                    }
                    all_styles = {
                        key.split(":", 1)[1]
                        for key, count in style_counts_by_language.items()
                        if count > 0
                    }
                    if (
                        (len(language_styles) < 2 and speaking_style in language_styles)
                        or (len(all_styles) < 4 and speaking_style in all_styles)
                    ):
                        attempt_log.append(
                            {
                                "case_id": slot["case_id"],
                                "video_id": video_id,
                                "stage": "speaking_style_balance",
                                "reason": (
                                    f"Player metadata inferred {speaking_style}; "
                                    "a new style is needed to satisfy the per-language "
                                    "and overall style-diversity requirements."
                                ),
                            }
                        )
                        continue

                    case = _case_from_observation(
                        slot,
                        info,
                        track,
                        metadata,
                        method or "",
                    )
                    for index, existing in enumerate(cases):
                        if existing.get("case_id") == slot["case_id"]:
                            cases[index] = case
                            break

                    used_video_ids.add(video_id)
                    channel_counts[channel_id] += 1
                    route_counts[route_key] += 1
                    style_counts_by_language[
                        f"{language}:{speaking_style}"
                    ] += 1
                    accepted_case_ids.add(slot["case_id"])
                    accepted = True
                    _write_json_atomic(manifest_path, manifest)
                    print(
                        f"[accepted {len(accepted_case_ids)}/30] "
                        f"{slot['case_id']} {language} {domain} "
                        f"{video_id} {method} "
                        f"{metadata.get('transcript_timeline_span_seconds')}s"
                    )
                    break

                if not accepted:
                    message = (
                        f"{slot['case_id']}: no candidate passed player, track, "
                        "timeline, route and channel checks."
                    )
                    slot_failures.append(message)
                    print("[pending] " + message)

            # Evaluate all accepted cases and mark ready only after the complete
            # manifest matrix and observed browser-route coverage both pass.
            accepted_cases = [
                case for case in cases
                if isinstance(case, dict) and case.get("candidate_status") == "accepted"
            ]
            all_route_coverage = True
            for language in ("en", "hi", "ar"):
                for method in ACQUISITION_METHODS:
                    if route_counts[f"{language}:{method}"] < 2:
                        all_route_coverage = False
            if len(accepted_cases) == 30 and all_route_coverage:
                manifest["manifest_status"] = "ready_for_acceptance"
                try:
                    validate_manifest(manifest)
                except ValueError as error:
                    manifest["manifest_status"] = "automated_intake_in_progress"
                    slot_failures.append(f"Manifest validation failed: {error}")
            else:
                manifest["manifest_status"] = "automated_intake_in_progress"

            _write_json_atomic(manifest_path, manifest)
            report = {
                "report_schema_version": "1.0.0",
                "report_id": "phase14_1_automated_intake_v1",
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "manifest_path": str(manifest_path),
                "manifest_status": manifest["manifest_status"],
                "extension_identity": extension_identity,
                "processed_case_ids": sorted(selected_case_ids),
                "explicit_excluded_video_ids": sorted(explicit_excluded_video_ids),
                "prior_non_retryable_exclusions_by_case": {
                    case_id: sorted(video_ids)
                    for case_id, video_ids in sorted(prior_exclusions_by_case.items())
                },
                "accepted_case_count": len(accepted_cases),
                "target_case_count": 30,
                "unique_channel_count": len(
                    {
                        case.get("channel_id")
                        for case in accepted_cases
                        if case.get("channel_id")
                    }
                ),
                "route_counts_by_language": {
                    language: {
                        method: route_counts[f"{language}:{method}"]
                        for method in ACQUISITION_METHODS
                    }
                    for language in ("en", "hi", "ar")
                },
                "slot_failures": slot_failures,
                "player_inspection_policy": {
                    "failure_cache_scope": "current_intake_run_only",
                    "failures_remain_retryable_on_next_run": True,
                },
                "player_inspection_cached_skip_count": sum(
                    attempt.get("stage") == "player_inspection_cached_skip"
                    for attempt in attempt_log
                ),
                "candidate_discovery": [
                    {"language":key[0],"content_domain":key[1],"timeline_class":key[2],
                     "caption_track_variant":"generated" if key[3] else "manual",
                     "subtitles_cc_filter":not key[3],
                     "query_attempts":value,"unique_candidate_count":len(candidate_cache.get(key,[]))}
                    for key,value in sorted(candidate_discovery_attempts.items())
                ],
                "attempt_log": attempt_log,
                "acceptance_manifest_ready": (
                    manifest["manifest_status"] == "ready_for_acceptance"
                ),
            }
            REPORT_DIRECTORY.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
            report_id = uuid.uuid4().hex[:8]
            report_path = REPORT_DIRECTORY / (
                f"phase14_1_automated_intake_{stamp}-{report_id}.json"
            )
            report["report_path"] = str(report_path)
            _write_json_atomic(report_path, report)
            return report
        finally:
            # Chromium can terminate independently (for example, after a
            # Windows browser crash). Do not let a close error replace the
            # actual intake exception or completed report.
            try:
                context.close()
            except Exception as close_error:
                print(
                    "[cleanup warning] Chromium context was already closed: "
                    + str(close_error),
                    file=sys.stderr,
                )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Automatically discover, browser-verify and index the Phase 14.1 corpus."
        )
    )
    parser.add_argument("--template", type=Path, default=TEMPLATE_PATH)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--max-results-per-search", type=int, default=50)
    parser.add_argument("--index-timeout-seconds", type=float, default=600.0)
    parser.add_argument("--capture-start-timeout-seconds", type=float, default=90.0)
    parser.add_argument(
        "--case-id",
        action="append",
        dest="case_ids",
        help="Process only this case ID; repeat the flag to select multiple slots.",
    )
    parser.add_argument(
        "--max-capture-attempts-per-slot",
        type=int,
        default=None,
        help="Stop each selected slot after this many exact browser capture attempts.",
    )
    parser.add_argument(
        "--exclude-video-id",
        action="append",
        dest="exclude_video_ids",
        default=[],
        help="Skip this candidate video ID; repeat the flag to exclude multiple known failures.",
    )
    args = parser.parse_args()

    if args.max_results_per_search < 1:
        parser.error("--max-results-per-search must be positive.")
    if args.index_timeout_seconds <= 0 or args.capture_start_timeout_seconds <= 0:
        parser.error("Timeout values must be greater than zero.")
    if args.max_capture_attempts_per_slot is not None and args.max_capture_attempts_per_slot < 1:
        parser.error("--max-capture-attempts-per-slot must be positive.")

    try:
        report = run_automated_intake(
            template_path=args.template,
            manifest_path=args.manifest,
            base_url=args.base_url,
            max_results_per_search=args.max_results_per_search,
            index_timeout_seconds=args.index_timeout_seconds,
            capture_start_timeout_seconds=args.capture_start_timeout_seconds,
            case_ids=set(args.case_ids) if args.case_ids else None,
            max_capture_attempts_per_slot=args.max_capture_attempts_per_slot,
            exclude_video_ids=set(args.exclude_video_ids),
        )
    except Exception as error:
        print(f"Automated intake failed: {error}", file=sys.stderr)
        return 2

    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["acceptance_manifest_ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
