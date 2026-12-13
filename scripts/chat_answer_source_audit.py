"""Capture reproducible /chat answers and compare transcript evidence with citations.

Run from the repository root while the local FastAPI backend is running:
    python -m scripts.chat_answer_source_audit

The response body is decoded from UTF-8 bytes explicitly. Effective retrieval
settings are copied from the running API response, not from this process's
environment (which may differ from the backend process).
"""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import math
import re
import unicodedata
import subprocess
import time
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from Backend.rag_system.benchmark_registry import (
    BENCHMARK_CURATION_BLOCKERS,
    VIDEO_BENCHMARKS,
)
from Backend.rag_system.timestamp_utils import (
    contains_unverified_timestamp_claims,
    find_timestamp_range_texts,
    parse_timestamp_range,
    timestamp_to_seconds as _shared_timestamp_to_seconds,
)
from Backend.rag_system.chain import (
    _blood_movement_attributed_to_arteries,
    _has_q03_entity_distinction,
    _has_q03_air_deccan_acquisition,
    _has_q03_air_deccan_rebranding,
    _has_q03_kingfisher_red_low_cost_airline,
    _has_q03_air_deccan_launch_misattribution,
    _has_q03_kingfisher_red_beer_misclassification,
    _has_named_money_stopped_attribution as _chain_has_named_money_stopped_attribution,
    _has_named_q05_operational_attribution as _chain_has_named_q05_operational_attribution,
    _text_assigns_black_gold_to_kingfisher,
    is_temporal_location_question,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = PROJECT_ROOT / "evaluation_reports" / "chat_answer_source_audit.json"
REPORT_ID = "chat_answer_source_audit_v1"

AUDIT_RATE_LIMIT_RETRIES = 2
AUDIT_RATE_LIMIT_BUFFER_SECONDS = 1.0
AUDIT_RATE_LIMIT_FALLBACK_WAIT_SECONDS = 30.0

# Resolve live audit questions from the canonical video-scoped registry so
# prompts cannot silently drift from retrieval acceptance annotations.
def _registry_question(video_id: str, question_id: str) -> str:
    benchmark = VIDEO_BENCHMARKS.get(video_id)
    if benchmark is None:
        raise ValueError(f"No registered benchmark for video {video_id!r}.")
    for item in benchmark.question_cases:
        if item.get("id") == question_id:
            return str(item["question"])
    raise ValueError(
        f"No question {question_id!r} is registered for video {video_id!r}."
    )


def _make_audit_case(
    question_id: str,
    video_id: str,
    *,
    expected_behavior: str,
    answer_language: str | None = None,
    answer_requirements: tuple[dict[str, str], ...] = (),
    answer_prohibited_patterns: tuple[dict[str, str], ...] = (),
    evidence_groups: tuple[dict[str, Any], ...] = (),
) -> dict[str, Any]:
    if expected_behavior not in {"answerable", "unanswerable"}:
        raise ValueError(f"Unsupported expected behavior: {expected_behavior!r}")
    case: dict[str, Any] = {
        "id": question_id,
        "video_id": video_id,
        "question": _registry_question(video_id, question_id),
        "expected_behavior": expected_behavior,
        "answer_requirements": list(answer_requirements),
        "answer_prohibited_patterns": list(answer_prohibited_patterns),
        "evidence_groups": list(evidence_groups),
    }
    benchmark = VIDEO_BENCHMARKS.get(video_id)
    temporal_case = (
        benchmark.temporal_evidence_by_question.get(question_id)
        if benchmark is not None
        else None
    )
    if temporal_case is not None:
        # Attach video-scoped temporal gold only when the canonical registry
        # supplies it. Production timestamp formatting remains video-agnostic.
        case["temporal_evidence_windows"] = [
            {
                "section_id": window.section_id,
                "start_seconds": window.start_seconds,
                "end_seconds": window.end_seconds,
                "label": window.label,
            }
            for window in temporal_case.windows
        ]
        case["temporal_evidence_min_window_coverage"] = (
            temporal_case.min_window_coverage
        )
    if answer_language is not None:
        # Historical cases may declare the language of their old native-language
        # question. The product response contract is now English for every case.
        case["answer_language"] = "en"
    return case


# Phase 10.10 closure suite retained for reproducible regression comparisons.
# The three chunk annotations were verified against the isolated MiniLM
# acceptance namespace. Do not copy them to another namespace without checking
# the actual indexed caption chunks.
AUDIT_CASES: tuple[dict[str, Any], ...] = (
    _make_audit_case(
        "Q07", "MdeQMVBuGgY",
        expected_behavior="answerable",
        answer_language="en",
        evidence_groups=(
            {"label": "Kingfisher investment: 3,000 crore", "candidate_chunk_ids": [108]},
            {"label": "DRT judgment debt figure: 4,999 crore", "candidate_chunk_ids": [124]},
            {"label": "debt-certificate figure: 6,203 crore", "candidate_chunk_ids": [221]},
            {
                "label": "Ministry of Finance recovery figure: 14,100 crore",
                "candidate_chunk_ids": [153, 159, 221],
            },
        ),
    ),
    _make_audit_case(
        "AR03", "fAd2nKfrDB8",
        expected_behavior="answerable",
        answer_language="en",
        evidence_groups=(
            {"label": "heartbeat, blood movement, lungs and stomach phrase", "candidate_chunk_ids": [2]},
            {"label": "eyelid-blinking phrase", "candidate_chunk_ids": [2]},
        ),
    ),
    _make_audit_case(
        "AR08", "fAd2nKfrDB8",
        expected_behavior="answerable",
        answer_language="en",
        evidence_groups=(
            {"label": "heartbeat, blood movement, lungs and stomach phrase", "candidate_chunk_ids": [2]},
            {"label": "eyelid-blinking phrase", "candidate_chunk_ids": [2]},
        ),
    ),
)


# Phase 10.11 is a representative live answer/source suite across the five
# registered pilot videos. All question text comes from benchmark_registry;
# answer requirements use the already-curated gold phrases/concepts.
PHASE10_11_AUDIT_CASES: tuple[dict[str, Any], ...] = (
    _make_audit_case(
        "Q07", "MdeQMVBuGgY",
        expected_behavior="answerable",
        answer_language="en",
        evidence_groups=AUDIT_CASES[0]["evidence_groups"],
    ),
    _make_audit_case(
        "Q13", "MdeQMVBuGgY",
        expected_behavior="unanswerable",
    ),
    _make_audit_case(
        "EW01", "pOnl-Zndcls",
        expected_behavior="answerable",
        answer_language="en",
        answer_requirements=(
            # This direct-fact question asks for the count. Require the number
            # and its unit; don't force the model to restate the question's
            # "express yourself" wording when "Three ways." is a complete answer.
            {"name": "three_ways", "pattern": r"\b(?:three|3)\s+(?:different\s+)?ways?\b"},
        ),
    ),
    _make_audit_case(
        "EW05", "pOnl-Zndcls",
        expected_behavior="unanswerable",
    ),
    _make_audit_case(
        "AI01", "A-JBaNvv3Tk",
        expected_behavior="answerable",
        answer_language="en",
        answer_requirements=(
            {"name": "hackability", "pattern": r"\bhack\w*\b"},
            {"name": "ease_prediction", "pattern": r"\beas(?:y|ier|ily)\b"},
        ),
    ),
    _make_audit_case(
        "AI05", "A-JBaNvv3Tk",
        expected_behavior="unanswerable",
    ),
    _make_audit_case(
        "HI04", "INpnuL7qnzY",
        expected_behavior="answerable",
        answer_language="en",
        answer_requirements=(
            {
                "name": "named_chavri_tax",
                "pattern": r"\bch(?:avri|awri|owri|avari|awari)\b|चवरी|चावरी",
            },
            {"name": "tax_concept", "pattern": r"\b(?:tax|taxes|levy|kar)\b|कर|टैक्स"},
        ),
    ),
    _make_audit_case(
        "HI05", "INpnuL7qnzY",
        expected_behavior="unanswerable",
    ),
    _make_audit_case(
        "HI09", "INpnuL7qnzY",
        expected_behavior="answerable",
        answer_language="en",
        answer_requirements=(
            {"name": "named_chavri_tax", "pattern": r"चवरी|चावरी|चवरी|\bchavri\b|\bchawri\b"},
            {"name": "tax_concept", "pattern": r"कर|टैक्स|\btax\b"},
        ),
    ),
    _make_audit_case(
        "HI10", "INpnuL7qnzY",
        expected_behavior="unanswerable",
    ),
    _make_audit_case(
        "AR03", "fAd2nKfrDB8",
        expected_behavior="answerable",
        answer_language="en",
        evidence_groups=AUDIT_CASES[1]["evidence_groups"],
    ),
    _make_audit_case(
        "AR04", "fAd2nKfrDB8",
        expected_behavior="answerable",
        answer_language="en",
        answer_requirements=(
            {"name": "sound_role", "pattern": r"\bsound\b"},
            {"name": "perception_or_compass", "pattern": r"\b(?:compass|percept\w*|perceiv\w*|guide|orient\w*|direction|navigat\w*)\b"},
        ),
    ),
    _make_audit_case(
        "AR05", "fAd2nKfrDB8",
        expected_behavior="unanswerable",
    ),
    _make_audit_case(
        "AR08", "fAd2nKfrDB8",
        expected_behavior="answerable",
        answer_language="en",
        evidence_groups=AUDIT_CASES[2]["evidence_groups"],
    ),
    _make_audit_case(
        "AR09", "fAd2nKfrDB8",
        expected_behavior="answerable",
        answer_language="en",
        answer_requirements=(
            {"name": "sound_subject", "pattern": r"\bsound\b"},
            {
                "name": "perception_role",
                "pattern": r"\b(?:compass|percept\w*|perceiv\w*|guid\w*|orient\w*|direction|navigat\w*)\b",
            },
        ),
    ),
    _make_audit_case(
        "AR10", "fAd2nKfrDB8",
        expected_behavior="unanswerable",
    ),
)

# Phase 11.0 broadens the accepted live audit from the representative 16-case
# pilot to every question in the five-video registry. The Phase 10.11 tuple
# above remains unchanged as a frozen regression suite.
PHASE11_0_ADDITIONAL_CASES: tuple[dict[str, Any], ...] = (
    _make_audit_case(
        "Q01", "MdeQMVBuGgY",
        expected_behavior="answerable", answer_language="en",
        answer_requirements=({"name": "airline_differentiator", "pattern": r"\bsingle.class\b|\blow.cost\b|\bpremium\b|\binflight entertainment\b|\bmeals\b|\bgood food\b"},),
    ),
    _make_audit_case(
        "Q02", "MdeQMVBuGgY",
        expected_behavior="answerable", answer_language="en",
        answer_requirements=({"name": "formula_one_connection", "pattern": r"\bformula\s*(?:one|1)\b|\bf1\b|\bmotorsport\b"},),
    ),
    _make_audit_case(
        "Q03", "MdeQMVBuGgY",
        expected_behavior="answerable", answer_language="en",
        answer_requirements=({"name": "business_or_team", "pattern": r"\b(?:royal challengers|united breweries|united spirits|kingfisher red)\b"},),
    ),
    _make_audit_case(
        "Q04", "MdeQMVBuGgY",
        expected_behavior="answerable", answer_language="en",
        answer_requirements=({"name": "failure_reason", "pattern": r"\b(?:financial crisis|government polic|etihad|mounting losses|money stopped)\b"},),
    ),
    _make_audit_case(
        "Q05", "MdeQMVBuGgY",
        expected_behavior="answerable", answer_language="en",
        answer_requirements=(
            {"name": "global_financial_crisis", "pattern": r"\bglobal financial crisis\b"},
            {"name": "working_capital_cycle", "pattern": r"\bworking[- ]capital\b"},
            {"name": "oil_bill_nonpayment", "pattern": r"\b(?:non[- ]?payment of (?:the )?oil bills?|unpaid bills?[^.!?]{0,45}oil bills?|unpaid bills?[^.!?]{0,45}oil invoices?|unpaid oil invoices?|(?:could\s+not|couldn't|was\s+unable\s+to|were\s+unable\s+to|was\s+not\s+able\s+to|were\s+not\s+able\s+to)\s+pay\s+(?:the\s+)?oil bills?|oil invoices?[^.!?]{0,45}(?:were|remained) unpaid|oil bills?(?:(?!\b(?:but|although|however|whereas|while|yet|except|paid|settled|cleared)\b)[^.!?]){0,80}\b(?:went|were|remained|stayed) unpaid)\b"},
            {"name": "airport_fees", "pattern": r"\bairport fees\b"},
            {"name": "landing_charges", "pattern": r"\blanding charges\b"},
            {"name": "cash_flow_challenge", "pattern": r"\bcash[- ]flow\b"},
        ),
        answer_prohibited_patterns=(
            {
                "name": "loan_default_narrator_framing",
                "pattern": (
                    r"\b9\s*[, ]?\s*000\s*[-\s\u2010-\u2015]*"
                    r"(?:cr|crores?)\b.{0,80}\bloan\s+default\b|"
                    r"\bloan\s+default\b.{0,80}\b9\s*[, ]?\s*000\s*"
                    r"[-\s\u2010-\u2015]*(?:cr|crores?)\b|"
                    r"\bdefault(?:ed|ing)?\s+on\s+(?:(?:a|the)\s+)?"
                    r"(?:₹\s*)?9\s*[, ]?\s*000\s*"
                    r"[-\s\u2010-\u2015]*(?:cr|crores?)\s+loan\b"
                ),
            },
            {
                "name": "260_crore_raised_to_stay_afloat",
                "pattern": (
                    r"\b(?:raise|raised|raising)\b.{0,60}\b260\s*"
                    r"[-\u2010-\u2015]?\s*(?:cr|crores?)\b.{0,80}"
                    r"\b(?:stay|keep)\s+afloat\b"
                ),
            },
        ),
    ),
    _make_audit_case(
        "Q06", "MdeQMVBuGgY",
        expected_behavior="answerable", answer_language="en",
        answer_requirements=({"name": "brand_strategy", "pattern": r"\b(?:brand|surrogate advertising|personality)\b"},),
    ),
    _make_audit_case(
        "Q08", "MdeQMVBuGgY",
        expected_behavior="answerable", answer_language="en",
        answer_requirements=(
            {"name": "recovery_amount", "pattern": r"\b14[, ]?100\b"},
            {
                "name": "bank_account_reference",
                "pattern": (
                    r"\b(?:statement\s+of\s+account|statement\s+in\s+parliament|"
                    r"parliamentary\s+statement)\b"
                ),
            },
        ),
    ),
    _make_audit_case(
        "Q09", "MdeQMVBuGgY",
        expected_behavior="answerable", answer_language="en",
        answer_requirements=({"name": "policy_detail", "pattern": r"\b(?:policy changes|aviation turbine fuel|crude|sales tax)\b"},),
    ),
    _make_audit_case(
        "Q10", "MdeQMVBuGgY",
        expected_behavior="answerable", answer_language="en",
        answer_requirements=(
            {"name": "global_financial_crisis", "pattern": r"\bglobal financial crisis\b"},
            {"name": "liquidity_event", "pattern": r"\bmoney stopped\b|\bit got dry\b|\bmoney dried up\b|\bmoney stopped flowing\b"},
            {"name": "policy_and_losses", "pattern": r"\bgovernment polic(?:y|ies)\b.{0,50}\b(?:did not|didn't) help\b|\bmounting losses\b"},
            {"name": "etihad_final_straw", "pattern": r"\brefusal to let Etihad invest\b|\bfinal straw\b"},
        ),
    ),
    _make_audit_case(
        "Q11", "MdeQMVBuGgY",
        expected_behavior="answerable", answer_language="en",
    ),
    # Q12 is marked unanswerable in the canonical registry. Its retrieval
    # expectation is may_retrieve, so this live case tests answer abstention
    # and source suppression rather than requiring retrieval to return zero
    # candidates before generation.
    _make_audit_case(
        "Q12", "MdeQMVBuGgY",
        expected_behavior="unanswerable",
    ),
    _make_audit_case(
        "EW02", "pOnl-Zndcls",
        expected_behavior="answerable", answer_language="en",
        answer_requirements=({"name": "work_explanation_structure", "pattern": r"\b30[- ]second\b|\bthirty[- ]second\b"},),
    ),
    _make_audit_case(
        "EW03", "pOnl-Zndcls",
        expected_behavior="answerable", answer_language="en",
        answer_requirements=({"name": "small_talk_difficulty", "pattern": r"\b(?:small talk|strangers|conversation)\b"},),
    ),
    _make_audit_case(
        "EW04", "pOnl-Zndcls",
        expected_behavior="answerable", answer_language="en",
        answer_requirements=(
            {"name": "email_structure", "pattern": r"\bemail\b"},
            {"name": "email_outcome", "pattern": r"\brepl(?:y|ies)\b|\bresponse\b"},
        ),
    ),
    _make_audit_case(
        "AI02", "A-JBaNvv3Tk",
        expected_behavior="answerable", answer_language="en",
        answer_requirements=({"name": "open_source_alignment_concern", "pattern": r"\bopen.source\b|\balignment\b"},),
    ),
    _make_audit_case(
        "AI03", "A-JBaNvv3Tk",
        expected_behavior="answerable", answer_language="en",
        answer_requirements=({"name": "unified_system", "pattern": r"\b(?:central system|one system|unified system)\b"},),
    ),
    _make_audit_case(
        "AI04", "A-JBaNvv3Tk",
        expected_behavior="answerable", answer_language="en",
        answer_requirements=(
            {
                "name": "shipping_pace",
                # Require both a shipping verb and a pace/speed statement.
                # Include "ships" alongside ship/shipping/shipped.
                "pattern": (
                    r"(?=.*\bship(?:s|ping|ped)?\b)"
                    r"(?=.*\b(?:fast(?:er)?|quick(?:ly)?|rapidly|speed|pace)\b)"
                ),
            },
        ),
    ),
    _make_audit_case(
        "HI01", "INpnuL7qnzY",
        expected_behavior="answerable", answer_language="en",
        answer_requirements=({"name": "named_movement", "pattern": r"\bBijolia\b|बिजोलिया"},),
    ),
    _make_audit_case(
        "HI02", "INpnuL7qnzY",
        expected_behavior="answerable", answer_language="en",
        answer_requirements=({"name": "movement_location", "pattern": r"\bbijoli?ya\b|\bbijolia\b|बिजोलिया"},),
    ),
    _make_audit_case(
        "HI03", "INpnuL7qnzY",
        expected_behavior="answerable", answer_language="en",
        answer_requirements=({"name": "tax_count", "pattern": r"\b84\b|\beighty.four\b|८४"},),
    ),
    _make_audit_case(
        "HI06", "INpnuL7qnzY",
        expected_behavior="answerable", answer_language="en",
        answer_requirements=({"name": "named_movement", "pattern": r"\bBijolia\b|बिजोलिया"},),
    ),
    _make_audit_case(
        "HI07", "INpnuL7qnzY",
        expected_behavior="answerable", answer_language="en",
        answer_requirements=({
            "name": "movement_location",
            "pattern": r"\b(?:in|at|around|near|within)\s+(?:the\s+)?Bijolia\b",
        },),
    ),
    _make_audit_case(
        "HI08", "INpnuL7qnzY",
        expected_behavior="answerable", answer_language="en",
        answer_requirements=({"name": "tax_count", "pattern": r"\b84\b"},),
    ),
    _make_audit_case(
        "AR01", "fAd2nKfrDB8",
        expected_behavior="answerable", answer_language="en",
        answer_requirements=({"name": "silence_and_rest", "pattern": r"\b(?:quiet|silence|rest)\b"},),
    ),
    _make_audit_case(
        "AR02", "fAd2nKfrDB8",
        expected_behavior="answerable", answer_language="en",
        answer_requirements=({"name": "room_cost", "pattern": r"\b600\b|\bsix hundred\b"},),
    ),
    _make_audit_case(
        "AR06", "fAd2nKfrDB8",
        expected_behavior="answerable", answer_language="en",
        answer_requirements=({"name": "silence_and_rest", "pattern": r"\b(?:quiet|silence|rest|comfort)\b"},),
    ),
    _make_audit_case(
        "AR07", "fAd2nKfrDB8",
        expected_behavior="answerable", answer_language="en",
        answer_requirements=({"name": "room_cost", "pattern": r"\b600\b|six hundred|\bdollars?\b"},),
    ),
)

PHASE11_0_AUDIT_CASES: tuple[dict[str, Any], ...] = (
    *PHASE10_11_AUDIT_CASES,
    *PHASE11_0_ADDITIONAL_CASES,
)
PHASE11_0_REPORT_ID = "phase11_0_full_registry_answer_source_audit_v1"
PHASE11_0_DEFAULT_OUTPUT = (
    PROJECT_ROOT / "evaluation_reports" / "phase11_0_full_registry_answer_source_audit.json"
)

PHASE10_11_REPORT_ID = "phase10_11_multivideo_answer_source_audit_v1"
PHASE10_11_DEFAULT_OUTPUT = (
    PROJECT_ROOT / "evaluation_reports" / "phase10_11_multivideo_answer_source_audit.json"
)
SUPPORTED_LIVE_LANGUAGES = ("en", "hi", "ar")


# These marker sequences are strong indicators that non-ASCII answer text has
# already been decoded with the wrong character encoding. They are warnings,
# not an automatic repair, because the client must not rewrite model output.
_MOJIBAKE_MARKERS = (
    "Ø", "Ù", "â", "Ã", "\ufffd",
    # Common Windows-1252 spellings of UTF-8 punctuation; "â" catches
    # a different Latin-1/control-code variant.
    "â€“", "â€”", "â€™", "â€œ", "â€", "â€˜", "â€¦",
)



_SOURCE_LANGUAGE_SCRIPT_PATTERN = re.compile(
    r"[\u0600-\u06ff\u0750-\u077f\u08a0-\u08ff\u0900-\u097f]"
)
_SOURCE_LANGUAGE_QUOTE_PATTERN = re.compile(
    r"“(?P<curly_double>[^”\r\n]*)”|"
    r"«(?P<guillemet>[^»\r\n]*)»|"
    r"‘(?P<curly_single>[^’\r\n]*)’|"
    r'"(?P<straight_double>[^"\r\n]*)"'
)
_MAX_SOURCE_LANGUAGE_QUOTE_CHARS = 180
_MAX_SOURCE_LANGUAGE_QUOTE_WORDS = 32


def decode_json_response(body: bytes) -> dict[str, Any]:
    """Decode a JSON HTTP body as UTF-8 and require an object payload."""
    text = body.decode("utf-8", errors="strict")
    payload = json.loads(text)
    if not isinstance(payload, dict):
        raise ValueError("Expected the API JSON response to be an object.")
    return payload


def _chunk_ids(values: Any) -> list[str]:
    if not isinstance(values, list):
        return []
    return list(dict.fromkeys(str(value) for value in values if value is not None))


def _format_timestamp(seconds: Any) -> str | None:
    try:
        value = float(seconds)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value) or value < 0:
        return None

    total = int(value)
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def _normalize_range(value: str) -> tuple[str, str] | None:
    """Return the endpoints of one valid timestamp range."""
    parsed = parse_timestamp_range(value)
    if parsed is None:
        return None
    return parsed.start_text, parsed.end_text


def _timestamp_to_seconds(value: str) -> int | None:
    """Compatibility wrapper around the shared timestamp parser."""
    return _shared_timestamp_to_seconds(value)


def _timestamp_range_bounds(value: str) -> tuple[int, int] | None:
    """Return validated whole-second bounds for a displayed timestamp range."""
    parsed = parse_timestamp_range(value)
    if parsed is None:
        return None
    return parsed.start_seconds, parsed.end_seconds


def _answer_timestamp_ranges(answer: str) -> list[str]:
    """Extract range-shaped timestamp claims, including malformed ones."""
    return find_timestamp_range_texts(answer)


def _temporal_timestamp_alignment(
    case: dict[str, Any],
    timestamp_ranges: list[str],
) -> dict[str, Any] | None:
    """Check displayed timestamp ranges against optional video-scoped temporal gold.

    These annotations are independent evaluation references. They are never
    imported into production chain logic and are not required for unannotated
    videos or questions.
    """
    windows = case.get("temporal_evidence_windows")
    if not isinstance(windows, list) or not windows:
        return None

    try:
        minimum_coverage = float(
            case.get("temporal_evidence_min_window_coverage", 1.0)
        )
    except (TypeError, ValueError):
        minimum_coverage = float("nan")
    if (
        not math.isfinite(minimum_coverage)
        or not 0 < minimum_coverage <= 1
    ):
        return {
            "passed": False,
            "registered_window_count": len(windows),
            "matched_window_count": 0,
            "window_coverage": 0.0,
            "required_window_coverage": minimum_coverage,
            "matched_ranges": [],
        }

    matched = []
    matched_window_indexes: set[int] = set()
    for displayed_range in timestamp_ranges:
        bounds = _timestamp_range_bounds(displayed_range)
        if bounds is None:
            continue
        start, end = bounds
        for window_index, window in enumerate(windows):
            if not isinstance(window, dict):
                continue
            try:
                window_start = float(window["start_seconds"])
                window_end = float(window["end_seconds"])
            except (KeyError, TypeError, ValueError):
                continue
            if not math.isfinite(window_start) or not math.isfinite(window_end):
                continue
            if window_end <= window_start:
                continue
            overlap_seconds = min(end, window_end) - max(start, window_start)
            if overlap_seconds > 0:
                matched_window_indexes.add(window_index)
                matched.append({
                    "timestamp_range": displayed_range,
                    "section_id": window.get("section_id"),
                    "section_label": window.get("label"),
                    "overlap_seconds": round(overlap_seconds, 3),
                })

    window_coverage = len(matched_window_indexes) / len(windows)
    return {
        "passed": window_coverage >= minimum_coverage,
        "registered_window_count": len(windows),
        "matched_window_count": len(matched_window_indexes),
        "window_coverage": window_coverage,
        "required_window_coverage": minimum_coverage,
        "matched_ranges": matched,
    }


def _timestamp_range_covered_by_sources(
    timestamp_range: str,
    source_ranges: list[dict[str, Any]],
) -> bool:
    """Require every second in an answer range to be covered by returned sources."""
    target = _timestamp_range_bounds(timestamp_range)
    if target is None:
        return False
    target_start, target_end = target

    intervals = []
    for source in source_ranges:
        display_range = source.get("display_range")
        if not isinstance(display_range, str):
            continue
        bounds = _timestamp_range_bounds(display_range)
        if bounds is not None:
            intervals.append(bounds)

    intervals.sort()
    covered_until = target_start
    for source_start, source_end in intervals:
        if source_end < covered_until:
            continue
        if source_start > covered_until + 1:
            return False
        covered_until = max(covered_until, source_end)
        if covered_until >= target_end:
            return True
    return False


def _supported_claim_chunk_ids(
    generation: dict[str, Any],
) -> set[str] | None:
    """Return chunks independently supporting final claims, when verification ran."""
    verification = generation.get("answer_evidence_verification")
    if (
        not isinstance(verification, dict)
        or verification.get("performed") is not True
        or verification.get("status") != "completed"
    ):
        return None

    claims = verification.get("claim_evidence")
    if not isinstance(claims, list):
        return None

    chunk_ids = set()
    for claim in claims:
        if not isinstance(claim, dict) or claim.get("status") != "supported":
            continue
        supporting_ids = claim.get("supporting_chunk_ids")
        if not isinstance(supporting_ids, (list, tuple, set)):
            continue
        chunk_ids.update(
            str(chunk_id)
            for chunk_id in supporting_ids
            if chunk_id is not None
        )
    return chunk_ids or None


def _claim_source_timestamp_coverage(
    generation: dict[str, Any],
    retrieval: dict[str, Any],
    source_ranges: list[dict[str, Any]],
    timestamp_ranges: list[str],
    returned_source_ids: list[str],
) -> dict[str, Any]:
    """Require the timestamp footer to cover every returned source backing a supported claim."""
    if retrieval.get("route") == "temporal_window":
        return {
            "applicable": False,
            "passed": None,
            "reason": "explicit_temporal_window_takes_precedence",
            "supported_claim_chunk_ids": [],
            "matched_returned_source_chunk_ids": [],
            "unmapped_supported_chunk_ids": [],
            "claim_bearing_source_ranges": [],
            "missing_source_ranges": [],
        }

    supported_chunk_ids = _supported_claim_chunk_ids(generation)
    if not supported_chunk_ids:
        return {
            "applicable": False,
            "passed": None,
            "reason": "completed_independent_claim_verification_unavailable",
            "supported_claim_chunk_ids": [],
            "matched_returned_source_chunk_ids": [],
            "unmapped_supported_chunk_ids": [],
            "claim_bearing_source_ranges": [],
            "missing_source_ranges": [],
        }

    returned_chunk_ids = set(returned_source_ids)
    matched_chunk_ids = supported_chunk_ids & returned_chunk_ids
    unmapped_chunk_ids = supported_chunk_ids - returned_chunk_ids
    claim_bearing_ranges = [
        source
        for source in source_ranges
        if set(source.get("chunk_ids", [])) & matched_chunk_ids
    ]
    summary_sources = [
        {"display_range": timestamp_range}
        for timestamp_range in timestamp_ranges
    ]
    missing_source_ranges = [
        {
            "source_id": source.get("source_id"),
            "display_range": source.get("display_range"),
            "chunk_ids": source.get("chunk_ids", []),
        }
        for source in claim_bearing_ranges
        if not isinstance(source.get("display_range"), str)
        or not _timestamp_range_covered_by_sources(
            source["display_range"],
            summary_sources,
        )
    ]
    passed = (
        bool(claim_bearing_ranges)
        and not unmapped_chunk_ids
        and not missing_source_ranges
    )
    if passed:
        reason = None
    elif unmapped_chunk_ids:
        reason = "supported_claim_chunks_missing_returned_source_intervals"
    elif not claim_bearing_ranges:
        reason = "no_returned_source_matches_supported_claims"
    else:
        reason = "supported_claim_source_ranges_missing_from_timestamp_summary"
    return {
        "applicable": True,
        "passed": passed,
        "reason": reason,
        "supported_claim_chunk_ids": sorted(supported_chunk_ids),
        "matched_returned_source_chunk_ids": sorted(matched_chunk_ids),
        "unmapped_supported_chunk_ids": sorted(unmapped_chunk_ids),
        "claim_bearing_source_ranges": claim_bearing_ranges,
        "missing_source_ranges": missing_source_ranges,
    }


def _substantive_answer(answer: str) -> str:
    """Remove the application timestamp footer before checking answer content."""
    return re.sub(
        r"(?im)^[ \t]*Relevant timestamps?[ \t]*:[^\r\n]*(?:\r?\n|$)",
        "",
        answer,
    ).strip()


def _normalize_answer_requirement_text(answer: str) -> str:
    """Remove inline Markdown wrappers before matching answer requirements."""
    text = unicodedata.normalize("NFKC", _substantive_answer(answer))
    # Canonicalize smart punctuation and Unicode hyphens/dashes before
    # applying registered answer requirements.
    text = text.replace("’", "'").replace("‘", "'")
    text = text.replace("“", '"').replace("”", '"')
    dash_variants = "‐‑‒–—―−﹘﹣－­"
    text = text.translate(str.maketrans({character: "-" for character in dash_variants}))
    # Do not let presentation markup split otherwise valid phrases such as
    # "**three** ways" and cause a false negative in the acceptance gate.
    text = re.sub(r"(\*\*|__)(.+?)\1", r"\2", text, flags=re.DOTALL)
    text = re.sub(r"(?<!\w)([*_])([^*_]+?)\1(?!\w)", r"\2", text)
    text = re.sub(r"`+([^`\n]+?)`+", r"\1", text)
    # Unicode no-break spaces (including U+202F) are valid word separators.
    # Normalize whitespace so content checks are formatting-agnostic.
    return re.sub(r"\s+", " ", text).strip()


def _quality_check(name: str, passed: bool, detail: str) -> dict[str, Any]:
    return {"name": name, "passed": bool(passed), "detail": detail}


def _amount_clauses(answer: str, pattern: str) -> list[str]:
    clauses = [
        clause.strip()
        for clause in re.split(r"(?<=[.!?;])\s+|[\r\n]+", _substantive_answer(answer))
        if clause.strip()
    ]
    return [clause for clause in clauses if re.search(pattern, clause, re.IGNORECASE)]


def _q07_answer_checks(answer: str) -> list[dict[str, Any]]:
    checks = []
    verification_abstention = "couldn't reliably verify the financial figures" in (
        _substantive_answer(answer).casefold()
    )
    checks.append(_quality_check(
        "financial_answer_not_abstained",
        not verification_abstention,
        (
            "The answer must provide source-supported financial claims rather than "
            "returning the safety abstention."
            if verification_abstention
            else "The answer did not trigger the financial verification abstention."
        ),
    ))
    claim_specs = [
        (
            "investment_3000",
            r"(?<!\d)3[ ,\u202f]?000(?!\d)",
            r"\b(invest(?:ed|ment)?|injected|infused|put)\b",
            "The 3,000-crore figure must be attributed to an investment into Kingfisher.",
        ),
        (
            "drt_4999",
            r"(?<!\d)4[ ,\u202f]?999(?!\d)",
            r"\b(drt|debt|tribunal|judg(?:e)?ment)\b",
            "The 4,999-crore figure must remain tied to the DRT/debt passage.",
        ),
        (
            "certificate_6203",
            r"(?<!\d)6[ ,\u202f]?203(?!\d)",
            r"\b(certificate|drt|debt)\b",
            "The 6,203-crore figure must remain tied to the debt-certificate passage.",
        ),
        (
            "recovery_14100",
            r"(?<!\d)14[ ,\u202f]?100(?!\d)",
            r"\b(recover(?:ed|y|ies)?|recovery)\b",
            "The 14,100-crore figure must be described as a recovery, not debt.",
        ),
    ]
    for name, amount_pattern, attribution_pattern, detail in claim_specs:
        matching_clauses = _amount_clauses(answer, amount_pattern)
        attributed = any(
            re.search(attribution_pattern, clause, re.IGNORECASE)
            for clause in matching_clauses
        )
        checks.append(_quality_check(name, attributed, detail))

    recovery_clauses = _amount_clauses(answer, r"(?<!\d)14[ ,\u202f]?100(?!\d)")
    has_report_attribution = any(
        re.search(r"\b(ministry|finance|report)\b", clause, re.IGNORECASE)
        and re.search(r"\b(recover(?:ed|y|ies)?|recovery)\b", clause, re.IGNORECASE)
        for clause in recovery_clauses
    )
    debt_total_misattributed = any(
        re.search(
            r"(?:company(?:['’]s)?|kingfisher(?: airlines?)?)\s+(?:company\s+)?debt.{0,35}(?:total|totals|amount|14[ ,\u202f]?100)"
            r"|(?:total debt|company debt|debt total).{0,35}14[ ,\u202f]?100",
            clause,
            re.IGNORECASE,
        )
        for clause in recovery_clauses
    )
    checks.append(_quality_check(
        "recovery_source_attribution",
        has_report_attribution and not debt_total_misattributed,
        "The recovery amount must be attributed to the Ministry/Finance report and not asserted as the company debt total.",
    ))

    has_4999 = bool(_amount_clauses(answer, r"(?<!\d)4[ ,\u202f]?999(?!\d)"))
    has_6203 = bool(_amount_clauses(answer, r"(?<!\d)6[ ,\u202f]?203(?!\d)"))
    uncertainty_terms = (
        r"\bunclear\b|\bnot clear\b|"
        r"does not (?:clearly )?(?:explain|establish|reconcile)|"
        r"doesn't (?:clearly )?(?:explain|establish|reconcile)|not explained|"
        r"cannot reconcile|can't reconcile|cannot determine|can't determine|"
        r"uncertain relationship|unresolved relationship|relationship.{0,30}(?:unclear|not clear|unexplained)|"
        r"not enough information to determine"
    )
    uncertainty_preserved = (
        has_4999
        and has_6203
        and bool(re.search(uncertainty_terms, _substantive_answer(answer), re.IGNORECASE))
    )
    checks.append(_quality_check(
        "unclear_relationship_preserved",
        uncertainty_preserved,
        "The 4,999- and 6,203-crore figures must not be silently reconciled when the captions do not clearly explain their relationship.",
    ))

    # These malformed figures and the "official 9,000-crore recovery" claim
    # were observed in live Q07 generations. Keep the audit from passing just
    # because the four expected claims are also present in the same answer.
    known_unsupported_patterns = (
        ("malformed_623", r"(?<!\d)6\s*,\s*23(?!\d)"),
        ("malformed_62003", r"(?<!\d)6\s*,?\s*2003(?!\d)"),
        ("malformed_60002", r"(?<!\d)6\s*,?\s*0002(?!\d)"),
        (
            "unsupported_official_9000_recovery",
            r"(?:(?:official|debt[\s\-‑–—]*recovery|recovery).{0,60}"
            r"9[ ,\u202f]?000(?!\d)|"
            r"9[ ,\u202f]?000(?!\d).{0,60}"
            r"(?:official|debt[\s\-‑–—]*recovery|recovery))",
        ),
    )
    unsupported_found = [
        label
        for label, pattern in known_unsupported_patterns
        if re.search(pattern, _substantive_answer(answer), re.IGNORECASE)
    ]
    checks.append(_quality_check(
        "malformed_or_unsupported_financial_amounts_absent",
        not unsupported_found,
        (
            "No known malformed extra financial amounts or unsupported official "
            "9,000-crore recovery claim were detected."
            if not unsupported_found
            else "Unsupported financial claims detected: " + ", ".join(unsupported_found)
        ),
    ))
    return checks


def _bodily_sound_checks(case_id: str, answer: str) -> list[dict[str, Any]]:
    """Check source-supported bodily-sound coverage in the English response."""
    text = _substantive_answer(answer)
    requirements = [
        ("heartbeat", r"heart\s*beat|heartbeat|\bpulse\b"),
        ("blood_movement", r"(?:blood.{0,35}veins?|veins?.{0,35}blood)"),
        ("lungs_or_breathing", r"lung|breath"),
        ("stomach", r"stomach|rumbl|belly"),
        ("eyelids_blinking", r"eyelid|blink|eye.{0,25}(?:blink|lid)"),
    ]
    checks = [
        _quality_check(
            f"sound_{name}",
            bool(re.search(pattern, text, re.IGNORECASE)),
            f"The English answer must mention the transcript-supported {name.replace('_', ' ')} sound.",
        )
        for name, pattern in requirements
    ]
    blood_attributed_to_arteries = _blood_movement_attributed_to_arteries(text)
    checks.append(_quality_check(
        "blood_movement_not_misattributed_to_arteries",
        not blood_attributed_to_arteries,
        "The registered Arabic caption describes blood moving through veins, not arteries.",
    ))
    return checks


_ABSTENTION_PATTERN = re.compile(
    r"couldn['’]?t find enough information|may not be covered|"
    r"not covered by (?:this|the) video|not mentioned in (?:this|the) video|"
    r"not enough information|unable to answer|cannot answer|can['’]?t answer|"
    r"no information (?:is )?(?:available|provided)|not specified|"
    r"वीडियो में.{0,45}नहीं|जानकारी.{0,25}नहीं|"
    r"(?:नहीं|नही).{0,30}(?:बताया|उल्लेख|मिला|उपलब्ध|मौजूद)|"
    r"इस वीडियो में.{0,35}(?:नहीं|उल्लेख)|"
    r"(?:لا|لم)\s+أجد.{0,55}(?:معلومات|معلومة)|"
    r"قد\s+لا\s+يكون.{0,60}(?:مغطى|مذكور|موجود|متناول|متوفر)|"
    r"(?:لا|لم).{0,40}(?:يذكر|تذكر|يتناول|تحتوي|توجد|يوجد|تتوفر|أستطيع|يمكن)|"
    r"غير مذكور|غير موجود|لا توجد معلومات|لا تتوفر معلومات",
    re.IGNORECASE,
)


# Exact fallback forms emitted by the backend. Keep this deliberately narrower
# than _ABSTENTION_PATTERN: a substantive answer can contain a caveat such as
# "the video does not specify the date" and still answer the question.
_ABSTENTION_ONLY_PATTERNS = (
    re.compile(
        r"I couldn't find enough information about that in the video"
        r"(?:\.\s*It may not be covered by this video)?[.!]?",
        re.IGNORECASE,
    ),
    re.compile(
        r"वीडियो में इस प्रश्न का उत्तर देने के लिए पर्याप्त जानकारी नहीं मिली[।.!]?"
    ),
    re.compile(
        r"لم أجد في الفيديو معلومات كافية للإجابة عن هذا السؤال[.!؟]?"
    ),
)


def _is_abstention_only_answer(answer: str) -> bool:
    """Return true for canonical fallback-only answers, not caveated answers."""
    text = _substantive_answer(answer).strip()
    return any(pattern.fullmatch(text) for pattern in _ABSTENTION_ONLY_PATTERNS)


def _remove_permitted_source_language_quote(text: str) -> str | None:
    """Remove one short, delimited Arabic/Urdu/Hindi excerpt for English scoring.

    This is only a language-scoring exception. It does not independently verify
    that the quotation is verbatim; generation is instructed to quote supplied
    transcript text only, and source/evidence checks remain separate.
    """
    source_quotes = []
    for match in _SOURCE_LANGUAGE_QUOTE_PATTERN.finditer(text):
        excerpt = next(
            value for value in match.groupdict().values() if value is not None
        )
        if _SOURCE_LANGUAGE_SCRIPT_PATTERN.search(excerpt):
            source_quotes.append((match, excerpt))

    if not source_quotes:
        return text

    # The product contract permits one short source-language excerpt, not a
    # sequence of foreign-language passages embedded in an English response.
    if len(source_quotes) != 1:
        return None

    match, excerpt = source_quotes[0]
    if (
        len(excerpt) > _MAX_SOURCE_LANGUAGE_QUOTE_CHARS
        or len(re.findall(r"\S+", excerpt)) > _MAX_SOURCE_LANGUAGE_QUOTE_WORDS
    ):
        return None

    # Leave any other source-script text visible to the normal language score.
    return text[:match.start()] + " " + text[match.end():]


def _answer_language_matches(answer: str, language: str) -> bool:
    """Check the answer's main language while allowing one short native quote."""
    text = _substantive_answer(answer)
    if language == "en":
        text_without_quote = _remove_permitted_source_language_quote(text)
        if text_without_quote is None:
            return False
        text = text_without_quote

    latin = len(re.findall(r"[A-Za-z]", text))
    devanagari = len(re.findall(r"[\u0900-\u097f]", text))
    arabic = len(re.findall(r"[\u0600-\u06ff\u0750-\u077f\u08a0-\u08ff]", text))
    if language == "en":
        return latin >= 8 and latin > devanagari and latin > arabic
    if language == "hi":
        return devanagari >= 6 and devanagari > latin and devanagari > arabic
    if language == "ar":
        return arabic >= 12 and arabic > latin and arabic > devanagari
    return False


def _claims_kingfisher_is_black_and_gold(answer: str) -> bool:
    """Share generation's semantic guard so the audit cannot disagree."""
    return _text_assigns_black_gold_to_kingfisher(answer)


def _has_named_money_stopped_attribution(text: str) -> bool:
    """Use the generation module's canonical speaker-attribution contract."""
    return _chain_has_named_money_stopped_attribution(text)


def _has_named_q05_operational_attribution(text: str) -> bool:
    """Use the generation module's canonical Q05 attribution contract."""
    return _chain_has_named_q05_operational_attribution(text)


def _claim_level_semantic_checks(case_id: str, answer: str) -> list[dict[str, Any]]:
    """Check high-risk claims that broad phrase-presence checks cannot validate."""
    text = _normalize_answer_requirement_text(answer)
    checks: list[dict[str, Any]] = []

    def add(name: str, passed: bool, message: str) -> None:
        checks.append(_quality_check(name, passed, message))

    if case_id == "Q01":
        coverage = [
            bool(re.search(r"\bsingle[- ]class\b|\blow[- ]cost\b", text, re.IGNORECASE)),
            bool(re.search(r"\bpremium\b|best flying experience", text, re.IGNORECASE)),
            bool(re.search(r"in[- ]?flight entertainment|\bgood food\b|\bmeals\b", text, re.IGNORECASE)),
        ]
        add(
            "q01_airline_model_and_differentiators",
            sum(coverage) >= 2,
            "Cover at least two distinct supported points: single-class/low-cost model, premium experience, and in-flight entertainment/food.",
        )

    elif case_id == "Q02":
        force_india_reason = bool(re.search(
            r"Force India.{0,180}(?:Indian flag|team with roots in India|Indian Formula One team)|"
            r"(?:Indian flag|team with roots in India|Indian Formula One team).{0,180}Force India",
            text,
            re.IGNORECASE,
        ))
        brand_promotion = bool(re.search(
            r"(?:advertis\w*|promot\w*).{0,100}(?:brand|Royal Challenge|Kingfisher)|"
            r"(?:brand|Royal Challenge|Kingfisher).{0,100}(?:advertis\w*|promot\w*)",
            text,
            re.IGNORECASE,
        ))
        returned_to_kingfisher = bool(re.search(
            r"(?:Formula One|F1)(?:\s+team)?.{0,180}"
            r"(?:sent.{0,30}back|returned|repaid).{0,120}"
            r"(?:£\s*)?(?:10\s*million|10\s*m|10m|ten\s*million)"
            r".{0,120}Kingfisher",
            text,
            re.IGNORECASE,
        ) or re.search(
            r"(?:Formula One|F1)(?:\s+team)?.{0,180}"
            r"\bsent\b.{0,35}(?:£\s*)?(?:10\s*million|10\s*m|10m|ten\s*million)"
            r".{0,35}\bback\b.{0,120}(?:to\s+)?King\s?fisher",
            text,
            re.IGNORECASE,
        ) or re.search(
            r"(?:£\s*)?(?:10\s*million|10\s*m|10m|ten\s*million)"
            r".{0,100}(?:sent.{0,30}back|returned|repaid).{0,100}"
            r"to\s+Kingfisher",
            text,
            re.IGNORECASE,
        ))
        wrong_force_india_reason = bool(re.search(
            r"(?:named|called)\s+(?:the\s+team\s+)?Force India.{0,100}"
            r"(?:after|for)\s+(?:his|Mallya's)\s+(?:own\s+)?brand|"
            r"\bForce India\b.{0,100}\b(?:originally|initially)\s+"
            r"named\s+after\s+(?:his|Mallya's)\s+(?:own\s+)?brand",
            text,
            re.IGNORECASE,
        ))
        malaya_counterfactual_pattern = re.compile(
            r"\b(?:could|might|would)\s+have\b.{0,80}\b(?:named|called)\b"
            r".{0,35}\bMalaya\s+Formula\s+1\b.{0,100}\b(?:but|instead)\b"
            r".{0,50}\bForce India\b",
            re.IGNORECASE,
        )
        malaya_counterfactual_spans = [
            match.span()
            for match in malaya_counterfactual_pattern.finditer(text)
        ]
        malaya_actual_name_pattern = re.compile(
            r"\b(?:the\s+team|it)\s+(?:was\s+)?(?:named|called)\s+[\"“']?Malaya\s+Formula\s+1\b|"
            r"\b(?:named|called)\s+(?:(?:the\s+team|it)\s+)?[\"“']?Malaya\s+Formula\s+1\b|"
            r"\bteam\s+(?:that|which)\s+(?:he\s+)?(?:named|called)\s+[\"“']?Malaya\s+Formula\s+1\b",
            re.IGNORECASE,
        )
        wrong_malaya_team_name = any(
            not any(
                counterfactual_start <= actual_match.start()
                and counterfactual_end >= actual_match.end()
                for counterfactual_start, counterfactual_end in malaya_counterfactual_spans
            )
            for actual_match in malaya_actual_name_pattern.finditer(text)
        )
        reverse_transfer = bool(re.search(
            r"Kingfisher(?: Airlines)? .{0,100}"
            r"(?:paid|provided|gave|sponsored|funded).{0,100}"
            r"(?:Formula One|F1)(?:\s+team)?.{0,100}"
            r"(?:£\s*)?(?:10\s*million|10m)",
            text,
            re.IGNORECASE,
        ))
        add("q02_force_india_indian_flag_reason", force_india_reason,
            "Explain that Force India was named to put an Indian team/flag on the F1 grid.")
        add("q02_f1_platform_brand_promotion", brand_promotion,
            "Identify the Formula One platform as a way to promote Mallya's brands.")
        add("q02_f1_team_returned_ten_million_to_kingfisher", returned_to_kingfisher,
            "Preserve the transfer: the Formula One team sent £10 million back to Kingfisher Airlines.")
        add("q02_not_named_after_mallya_brand", not wrong_force_india_reason,
            "Do not claim Force India was named after Mallya's own brand.")
        add("q02_malaya_formula_one_not_actual_team_name", not wrong_malaya_team_name,
            "Malaya Formula 1 was a counterfactual name; the team was named Force India.")
        add("q02_transfer_direction_not_reversed", not reverse_transfer,
            "Do not describe Kingfisher as paying or sponsoring the Formula One team with this returned £10 million.")

    elif case_id == "Q03":
        entity_checks = {
            "united_breweries": bool(re.search(r"\bUnited Breweries\b", text, re.IGNORECASE)),
            "united_spirits": bool(re.search(r"\bUnited Spirits\b", text, re.IGNORECASE)),
            "air_deccan": bool(re.search(r"\bAir Deccan\b", text, re.IGNORECASE)),
            "kingfisher_red": bool(re.search(r"\bKingfisher Red\b", text, re.IGNORECASE)),
            "royal_challengers_bangalore": bool(re.search(r"\bRoyal Challengers Bangalore\b|\bRCB\b", text, re.IGNORECASE)),
            "royal_challenge": bool(re.search(r"\bRoyal Challenge\b", text, re.IGNORECASE)),
        }
        for name, passed in entity_checks.items():
            add(
                f"q03_{name}",
                passed,
                f"The answer must separately identify {name.replace('_', ' ')}.",
            )
        add(
            "q03_distinct_business_families",
            all(entity_checks.values()),
            "Name all six distinct entities: United Breweries, United Spirits, Air Deccan, Kingfisher Red, Royal Challengers Bangalore/RCB, and Royal Challenge.",
        )
        add(
            "q03_royal_challenge_is_whisky_brand_not_franchise",
            _has_q03_entity_distinction(text),
            "Explicitly identify Royal Challengers Bangalore/RCB as the cricket franchise and Royal Challenge as the whisky brand.",
        )
        add(
            "q03_air_deccan_acquisition_not_launch",
            _has_q03_air_deccan_acquisition(text)
            and not _has_q03_air_deccan_launch_misattribution(text),
            "Describe Air Deccan as an existing airline Mallya acquired; do not say he founded or launched it.",
        )
        add(
            "q03_air_deccan_rebranded_as_kingfisher_red",
            _has_q03_air_deccan_rebranding(text),
            "Explicitly connect Air Deccan to its rebranding as Kingfisher Red.",
        )
        add(
            "q03_kingfisher_red_is_low_cost_airline",
            _has_q03_kingfisher_red_low_cost_airline(text),
            "Identify Kingfisher Red as the low-cost airline offering, not as a beer brand.",
        )
        add(
            "q03_kingfisher_red_not_misclassified_as_beer",
            not _has_q03_kingfisher_red_beer_misclassification(text),
            "Do not classify Kingfisher Red as beer, a brewery product, or a beer brand.",
        )
        mentions_consortium = bool(re.search(r"consortium of 17 banks", text, re.IGNORECASE))
        classifies_as_lenders = bool(re.search(
            r"\b(?:lenders?|creditors?|financiers?)\b|"
            r"\b(?:provided|extended|offered|gave)\s+(?:a\s+)?"
            r"(?:loan|credit|financing)\b|"
            r"\b(?:lent|financed)\b.{0,45}\b(?:company|business|airline)\b",
            text,
            re.IGNORECASE,
        ))
        add(
            "q03_bank_consortium_not_a_business",
            not mentions_consortium or classifies_as_lenders,
            "A 17-bank consortium is a lender group, not a separate operating business.",
        )

    elif case_id in {"Q04", "Q05", "Q10"}:
        phrase_present = bool(re.search(
            r"\b(?:money stopped|it got dry|money dried up|stopped the money|money just stopped)\b",
            text,
            re.IGNORECASE,
        ))
        named_speaker_attribution = _has_named_money_stopped_attribution(text)
        add(
            f"{case_id.lower()}_money_stopped_attribution_is_source_supported",
            not phrase_present or not named_speaker_attribution,
            "The registered captions do not establish who said the money-stopped phrase; describe it neutrally rather than assigning it to Mallya or the interviewer.",
        )
        if case_id == "Q05":
            add(
                "q05_operational_claims_speaker_neutral",
                not _has_named_q05_operational_attribution(text),
                "The registered captions do not establish a speaker for the oil-bill non-payment and airport-fee/landing-charge passage; describe those operational claims neutrally.",
            )

    elif case_id == "Q06":
        for name, pattern in (
            ("q06_brand_personality", r"brand.{0,60}personalit|personalit.{0,60}brand"),
            ("q06_surrogate_advertising", r"surrogate advertising"),
            ("q06_kingfisher_water_business", r"water[- ]business.{0,100}Kingfisher|Kingfisher.{0,100}water[- ]business"),
        ):
            add(
                name,
                bool(re.search(pattern, text, re.IGNORECASE)),
                "Cover brand personality, surrogate advertising, and the Kingfisher water-business strategy.",
            )
        kingfisher_black_gold_claim = _claims_kingfisher_is_black_and_gold(text)
        add(
            "q06_avoids_unsupported_visual_identity_details",
            not kingfisher_black_gold_claim,
            "Do not assign McDowell's black-and-gold identity to Kingfisher; the source distinguishes Kingfisher as red.",
        )

    elif case_id == "Q08":
        q08_recovery_figure = re.compile(
            r"14[\s,\u202f]*100\s*(?:crores?|cr)\b",
            re.IGNORECASE,
        )
        q08_ministry_report = re.compile(
            r"\b(?:Ministry of Finance|Finance Ministry)\b.{0,90}\b(?:report|reported)\b|"
            r"\b(?:report|reported)\b.{0,90}\b(?:Ministry of Finance|Finance Ministry)\b",
            re.IGNORECASE,
        )
        q08_recovery_report_attributed = any(
            q08_recovery_figure.search(clause)
            and q08_ministry_report.search(clause)
            for clause in re.split(r"[.!?;\n]+", text)
        )
        add(
            "q08_ministry_recovery_figure",
            q08_recovery_report_attributed,
            "Include the 14,100-crore figure and attribute it to the Ministry of Finance report.",
        )
        add(
            "q08_banks_fully_paid_claim_attributed",
            bool(re.search(
                r"(?:Recovery Officer|Official Liquidator).{0,140}"
                r"(?:banks|bank).{0,60}(?:fully paid|paid in full)|"
                r"(?:banks|bank).{0,60}(?:fully paid|paid in full).{0,140}"
                r"(?:Recovery Officer|Official Liquidator)",
                text,
                re.IGNORECASE,
            )),
            "Include the separate claim that the Recovery Officer/Official Liquidator said the banks had been fully paid.",
        )
        add(
            "q08_missing_statement_of_account",
            bool(re.search(r"statement of account", text, re.IGNORECASE))
            and bool(re.search(
                r"not (?:been )?(?:given|provided|submitted|received|rendered)|"
                r"(?:did|does|do) not (?:receive|get|provide)|"
                r"(?:had|has|have) not (?:received|provided)|was not provided|"
                r"failed to (?:give|provide|submit)|no statement",
                text,
                re.IGNORECASE,
            )),
            "Include Mallya's claim that the banks had not provided a statement of account.",
        )

    elif case_id in {"Q01", "Q11"}:
        loan_default_label = bool(re.search(
            r"9[\s,\u202f]*000.{0,60}(?:crores?|cr).{0,50}loan[-\s]*default|"
            r"loan[-\s]*default.{0,60}9[\s,\u202f]*000.{0,50}(?:crores?|cr)",
            text,
            re.IGNORECASE,
        ))
        qualified_as_narration = bool(re.search(
            r"(?:opening|introductory|intro|narrator|video opens).{0,100}"
            r"(?:framing|narration|description|claim)|"
            r"(?:framing|narration|description|claim).{0,100}"
            r"(?:opening|introductory|intro|narrator|video opens)|"
            r"(?:Prime Minister|PM).{0,100}(?:said|stated|mentioned|reported)",
            text,
            re.IGNORECASE,
        ))
        add(
            f"{case_id.lower()}_no_unqualified_9000_crore_default",
            not loan_default_label or qualified_as_narration,
            "Do not repeat opening 9,000-crore loan-default framing as an established fact; explicitly attribute/qualify it if mentioned.",
        )

    elif case_id == "AR06":
        add(
            "ar06_orfield_room_name_spelling",
            not bool(re.search(r"\bOrville\b", text, re.IGNORECASE)),
            "The room name is Orfield, not Orville; omit the name if uncertain.",
        )

    if case_id in {"Q01", "Q11"} and not any(
        check["name"] == f"{case_id.lower()}_no_unqualified_9000_crore_default"
        for check in checks
    ):
        normalized = _normalize_answer_requirement_text(answer)
        has_label = bool(re.search(
            r"9[\s,\u202f]*000.{0,60}(?:crores?|cr).{0,50}loan[-\s]*default|"
            r"loan[-\s]*default.{0,60}9[\s,\u202f]*000.{0,50}(?:crores?|cr)",
            normalized, re.IGNORECASE,
        ))
        qualified = bool(re.search(
            r"(?:opening|introductory|intro|narrator|video opens).{0,100}(?:framing|narration|description|claim)|"
            r"(?:framing|narration|description|claim).{0,100}(?:opening|introductory|intro|narrator|video opens)|"
            r"(?:Prime Minister|PM).{0,100}(?:said|stated|mentioned|reported)",
            normalized, re.IGNORECASE,
        ))
        checks.append(_quality_check(
            f"{case_id.lower()}_no_unqualified_9000_crore_default",
            not has_label or qualified,
            "Do not repeat opening 9,000-crore loan-default framing as an established fact; explicitly attribute/qualify it if mentioned.",
        ))

    return checks


def _answer_quality_checks(
    case_id: str | dict[str, Any],
    answer: str,
) -> list[dict[str, Any]]:
    case = case_id if isinstance(case_id, dict) else {"id": case_id}
    normalized_case_id = str(case.get("id", ""))
    expected_behavior = case.get("expected_behavior", "answerable")
    substantive = _substantive_answer(answer)

    response_language_check = _quality_check(
        "response_language_english",
        _answer_language_matches(answer, "en"),
        "The main answer and any abstention must be in English; short exact source-language quotations may appear as supporting evidence.",
    )

    if expected_behavior == "unanswerable":
        return [
            _quality_check(
                "unanswerable_case_abstained",
                bool(_ABSTENTION_PATTERN.search(substantive)),
                "The unrelated/unanswerable question must receive an explicit abstention, not a guessed factual answer.",
            ),
            response_language_check,
        ]

    checks = [
        _quality_check(
            "substantive_answer",
            bool(substantive) and not _is_abstention_only_answer(substantive),
            "The answer must contain a substantive response rather than the fallback.",
        ),
        response_language_check,
    ]
    if normalized_case_id == "Q07":
        checks.extend(_q07_answer_checks(answer))
    elif normalized_case_id in {"AR03", "AR08"}:
        checks.extend(_bodily_sound_checks(normalized_case_id, answer))

    checks.extend(_claim_level_semantic_checks(normalized_case_id, answer))

    requirement_text = _normalize_answer_requirement_text(answer)
    for requirement in case.get("answer_requirements", []):
        if not isinstance(requirement, dict):
            continue
        name = str(requirement.get("name", "answer_requirement"))
        pattern = requirement.get("pattern")
        passed = isinstance(pattern, str) and bool(
            re.search(pattern, requirement_text, flags=re.IGNORECASE)
        )
        checks.append(_quality_check(
            f"answer_requirement_{name}",
            passed,
            (
                f"The answer must satisfy the registered {name.replace('_', ' ')} requirement."
                if passed
                else f"The answer did not satisfy the registered {name.replace('_', ' ')} requirement."
            ),
        ))

    for prohibited in case.get("answer_prohibited_patterns", []):
        if not isinstance(prohibited, dict):
            continue
        name = str(prohibited.get("name", "unsupported_claim"))
        pattern = prohibited.get("pattern")
        detected = isinstance(pattern, str) and bool(
            re.search(pattern, requirement_text, flags=re.IGNORECASE)
        )
        checks.append(_quality_check(
            f"answer_prohibited_{name}",
            not detected,
            (
                f"The answer avoids the registered unsupported {name.replace('_', ' ')} claim."
                if not detected
                else f"The answer contains the registered unsupported {name.replace('_', ' ')} claim."
            ),
        ))

    return checks


def _citation_provenance_diagnostics(
    *,
    citation_policy: Any,
    retrieval: dict[str, Any],
    generation: dict[str, Any],
    returned_source_ids: list[str],
) -> dict[str, Any]:
    """Prove that each returned source was prompt-visible or an anchor fallback."""
    policy = citation_policy if isinstance(citation_policy, str) else None
    source_set = set(returned_source_ids)
    raw_prompt_ids = None
    context_budget = generation.get("context_budget")
    if isinstance(context_budget, dict):
        candidate_ids = context_budget.get("included_chunk_ids")
        if isinstance(candidate_ids, list):
            raw_prompt_ids = _chunk_ids(candidate_ids)

    raw_anchor_ids = retrieval.get("citation_chunk_ids")
    anchors_available = isinstance(raw_anchor_ids, list)
    anchor_ids = _chunk_ids(raw_anchor_ids) if anchors_available else []

    if policy == "prompt_included_chunks":
        if raw_prompt_ids is not None:
            allowed_ids = set(raw_prompt_ids)
            mode = "generation_context"
            fallback_used = False
            trace_available = True
        elif anchors_available:
            allowed_ids = set(anchor_ids)
            mode = "selected_anchor_fallback"
            fallback_used = True
            trace_available = True
        else:
            allowed_ids = set()
            mode = "unverifiable_missing_prompt_and_anchor_trace"
            fallback_used = False
            trace_available = False
    elif policy == "selected_anchors":
        allowed_ids = set(anchor_ids)
        mode = "selected_anchors"
        fallback_used = False
        trace_available = anchors_available
    else:
        # Unknown/absent policy appears in older synthetic fixtures; the live
        # Phase 10.11 suite separately requires the exact expected policy.
        allowed_ids = set()
        mode = "not_applicable"
        fallback_used = False
        trace_available = False

    outside_ids = sorted(source_set - allowed_ids)
    if policy not in {"prompt_included_chunks", "selected_anchors"}:
        passed = True
    else:
        passed = not outside_ids and (trace_available or not source_set)

    return {
        "citation_policy": policy,
        "mode": mode,
        "used_selected_anchor_fallback": fallback_used,
        "prompt_inclusion_trace_available": raw_prompt_ids is not None,
        "selected_anchor_trace_available": anchors_available,
        "allowed_chunk_ids": sorted(allowed_ids),
        "returned_source_chunk_ids": sorted(source_set),
        "source_chunk_ids_outside_allowed_set": outside_ids,
        "passed": passed,
    }





def _temporal_location_review_quality_check(
    case: dict[str, Any],
    generation: dict[str, Any],
    answer: str,
) -> dict[str, Any] | None:
    """Require source-block coverage in the actual final answer, not only model diagnostics."""
    question = case.get("question")
    if not is_temporal_location_question(
        question if isinstance(question, str) else None
    ):
        return None

    before = generation.get("temporal_location_coverage_before")
    attempted = generation.get("temporal_location_review_attempted") is True
    review_passed = generation.get("temporal_location_review_passed") is True
    after = generation.get("temporal_location_coverage_after")

    diagnostics_valid = (
        isinstance(before, dict)
        and before.get("is_temporal_location_question") is True
        and isinstance(before.get("needs_review"), bool)
        and isinstance(before.get("candidate_source_group_numbers"), list)
        and isinstance(before.get("covered_source_group_numbers"), list)
        and isinstance(before.get("required_covered_source_group_count"), int)
        and not isinstance(before.get("required_covered_source_group_count"), bool)
        and before.get("required_covered_source_group_count", 0) >= 0
    )
    if not diagnostics_valid:
        return _quality_check(
            "temporal_location_answer_covers_substantive_sections",
            False,
            "Temporal-location coverage diagnostics are missing or malformed.",
        )

    candidates = before["candidate_source_group_numbers"]
    if not candidates:
        return _quality_check(
            "temporal_location_answer_covers_substantive_sections",
            False,
            "No topic-matching transcript source blocks reached the generation prompt.",
        )

    if any(not isinstance(item, int) or isinstance(item, bool) for item in candidates):
        return _quality_check(
            "temporal_location_answer_covers_substantive_sections",
            False,
            "Temporal-location candidate source identifiers are malformed.",
        )
    try:
        candidate_set = set(candidates)
    except TypeError:
        return _quality_check(
            "temporal_location_answer_covers_substantive_sections",
            False,
            "Temporal-location candidate source identifiers are malformed.",
        )
    if len(candidate_set) != len(candidates):
        return _quality_check(
            "temporal_location_answer_covers_substantive_sections",
            False,
            "Temporal-location candidate source identifiers are duplicated.",
        )
    first_pass_needed_review = before["needs_review"]
    required_count = before["required_covered_source_group_count"]
    if required_count < 1 or required_count > len(candidates):
        return _quality_check(
            "temporal_location_answer_covers_substantive_sections",
            False,
            "Temporal-location required coverage threshold is invalid.",
        )

    before_covered = before["covered_source_group_numbers"]
    before_coverage_valid = (
        all(isinstance(item, int) and not isinstance(item, bool) for item in before_covered)
        and len(set(before_covered)) == len(before_covered)
        and set(before_covered).issubset(set(candidates))
        and len(before_covered) <= len(candidates)
    )
    if not before_coverage_valid:
        return _quality_check(
            "temporal_location_answer_covers_substantive_sections",
            False,
            "Initial temporal-location covered-source diagnostics are malformed.",
        )

    after_coverage_valid = (
        isinstance(after, dict)
        and after.get("is_temporal_location_question") is True
        and after.get("needs_review") is False
        and after.get("candidate_source_group_numbers") == candidates
        and after.get("required_covered_source_group_count") == required_count
        and isinstance(after.get("covered_source_group_numbers"), list)
        and all(
            isinstance(item, int) and not isinstance(item, bool)
            for item in after["covered_source_group_numbers"]
        )
        and len(set(after["covered_source_group_numbers"])) == len(after["covered_source_group_numbers"])
        and set(after["covered_source_group_numbers"]).issubset(set(candidates))
        and len(after["covered_source_group_numbers"]) >= required_count
    )

    if first_pass_needed_review and not (attempted and review_passed and after_coverage_valid):
        return _quality_check(
            "temporal_location_answer_covers_substantive_sections",
            False,
            "The initial answer omitted distinct topic-bearing sections and the bounded temporal-location repair did not establish adequate coverage.",
        )

    if not first_pass_needed_review and attempted and not (review_passed and after_coverage_valid):
        return _quality_check(
            "temporal_location_answer_covers_substantive_sections",
            False,
            "The temporal-location review did not establish adequate section coverage.",
        )

    # The generation pipeline computes this against the actual answer after
    # all language/fallback safeguards. Its digest binds the compact coverage
    # summary to the exact returned answer, without exposing transcript text.
    answer_digest = generation.get("temporal_location_answer_sha256")
    expected_answer_digest = (
        hashlib.sha256(answer.encode("utf-8")).hexdigest()
        if isinstance(answer, str)
        else None
    )
    if (
        not isinstance(answer_digest, str)
        or re.fullmatch(r"[0-9a-f]{64}", answer_digest) is None
        or answer_digest != expected_answer_digest
    ):
        return _quality_check(
            "temporal_location_answer_covers_substantive_sections",
            False,
            "The final returned answer does not match its temporal-location coverage diagnostic.",
        )

    final_coverage = generation.get("temporal_location_coverage_final")
    if not isinstance(final_coverage, dict):
        return _quality_check(
            "temporal_location_answer_covers_substantive_sections",
            False,
            "Final-answer temporal-location coverage diagnostics are missing or malformed.",
        )

    final_candidates = final_coverage.get("candidate_source_group_numbers")
    final_covered = final_coverage.get("covered_source_group_numbers")
    final_required = final_coverage.get("required_covered_source_group_count")
    final_coverage_valid = (
        final_coverage.get("is_temporal_location_question") is True
        and final_coverage.get("needs_review") is False
        and final_candidates == candidates
        and final_required == required_count
        and isinstance(final_covered, list)
        and all(
            isinstance(item, int) and not isinstance(item, bool)
            for item in final_covered
        )
        and len(set(final_covered)) == len(final_covered)
        and set(final_covered).issubset(candidate_set)
        and len(final_covered) >= required_count
    )
    if not final_coverage_valid:
        return _quality_check(
            "temporal_location_answer_covers_substantive_sections",
            False,
            "The final returned answer does not independently cover the required topic-matching source sections.",
        )

    return _quality_check(
        "temporal_location_answer_covers_substantive_sections",
        True,
        "The final returned answer independently covers the required topic-matching source sections, with repair diagnostics consistent.",
    )


def analyze_response(case: dict[str, Any], response: dict[str, Any]) -> dict[str, Any]:
    """Compare annotated candidate evidence with context, anchors, sources, and timestamp line."""
    observability = response.get("observability")
    if not isinstance(observability, dict):
        observability = {}
    retrieval = observability.get("retrieval")
    if not isinstance(retrieval, dict):
        retrieval = {}

    generation = observability.get("generation")
    if not isinstance(generation, dict):
        generation = {}
    context_budget = generation.get("context_budget")
    if (
        isinstance(context_budget, dict)
        and isinstance(context_budget.get("included_chunk_ids"), list)
    ):
        # Prefer chunks actually selected for prompt packing. Older backend
        # versions have no such diagnostic and retain the retrieval-trace fallback.
        final_context_ids = _chunk_ids(context_budget.get("included_chunk_ids"))
    else:
        final_context_ids = _chunk_ids(retrieval.get("final_chunk_ids"))
    anchor_ids = _chunk_ids(retrieval.get("citation_chunk_ids"))
    source_objects = response.get("sources")
    if not isinstance(source_objects, list):
        source_objects = []

    returned_source_ids: list[str] = []
    source_ranges: list[dict[str, Any]] = []
    for source in source_objects:
        if not isinstance(source, dict):
            continue
        ids = _chunk_ids(source.get("chunk_ids"))
        returned_source_ids.extend(ids)
        start = source.get("start")
        end = source.get("end")
        start_label = _format_timestamp(start)
        end_label = _format_timestamp(end)
        source_ranges.append(
            {
                "source_id": source.get("source_id"),
                "chunk_ids": ids,
                "start": start,
                "end": end,
                "display_range": (
                    f"{start_label}–{end_label}"
                    if start_label is not None and end_label is not None
                    else None
                ),
            }
        )

    returned_source_ids = list(dict.fromkeys(returned_source_ids))
    answer = response.get("answer")
    if not isinstance(answer, str):
        answer = ""

    timestamp_ranges = _answer_timestamp_ranges(answer)
    temporal_timestamp_alignment = _temporal_timestamp_alignment(
        case,
        timestamp_ranges,
    )
    normalized_summary_ranges = [
        bounds
        for item in timestamp_ranges
        if (bounds := _timestamp_range_bounds(item)) is not None
    ]
    summary_source_ids: list[str] = []
    for source in source_ranges:
        source_bounds = (
            _timestamp_range_bounds(source["display_range"])
            if isinstance(source.get("display_range"), str)
            else None
        )
        if source_bounds is None:
            continue
        source_start, source_end = source_bounds
        if any(
            source_start <= summary_end and source_end >= summary_start
            for summary_start, summary_end in normalized_summary_ranges
        ):
            summary_source_ids.extend(source["chunk_ids"])
    summary_source_ids = list(dict.fromkeys(summary_source_ids))

    context_set = set(final_context_ids)
    anchor_set = set(anchor_ids)
    source_set = set(returned_source_ids)
    summary_set = set(summary_source_ids)
    claim_source_timestamp_coverage = _claim_source_timestamp_coverage(
        generation,
        retrieval,
        source_ranges,
        timestamp_ranges,
        returned_source_ids,
    )
    retrieval_config = response.get("retrieval_config")
    if not isinstance(retrieval_config, dict):
        retrieval_config = {}
    citation_provenance = _citation_provenance_diagnostics(
        citation_policy=retrieval_config.get("citation_policy"),
        retrieval=retrieval,
        generation=generation,
        returned_source_ids=returned_source_ids,
    )

    evidence_group_results = []
    for group in case.get("evidence_groups", []):
        candidates = _chunk_ids(group.get("candidate_chunk_ids"))
        candidate_set = set(candidates)
        evidence_group_results.append(
            {
                "label": group.get("label"),
                "candidate_chunk_ids": candidates,
                "present_in_final_context": bool(candidate_set & context_set),
                "present_in_selected_anchors": bool(candidate_set & anchor_set),
                "present_in_returned_sources": bool(candidate_set & source_set),
                "represented_in_plain_text_timestamp_summary": bool(
                    candidate_set & summary_set
                ),
                "context_chunk_ids": [
                    chunk_id for chunk_id in candidates if chunk_id in context_set
                ],
                "anchor_chunk_ids": [
                    chunk_id for chunk_id in candidates if chunk_id in anchor_set
                ],
                "source_chunk_ids": [
                    chunk_id for chunk_id in candidates if chunk_id in source_set
                ],
                "timestamp_summary_chunk_ids": [
                    chunk_id for chunk_id in candidates if chunk_id in summary_set
                ],
            }
        )

    mojibake_markers = [marker for marker in _MOJIBAKE_MARKERS if marker in answer]
    quality_checks = _answer_quality_checks(case, answer)
    temporal_location_check = _temporal_location_review_quality_check(
        case,
        generation,
        answer,
    )
    if temporal_location_check is not None:
        quality_checks.append(temporal_location_check)
    has_unverified_timestamp_claims = contains_unverified_timestamp_claims(
        _substantive_answer(answer)
    )
    quality_checks.append(_quality_check(
        "unverified_model_timestamp_claims_absent",
        not has_unverified_timestamp_claims,
        (
            "No inline model-authored timestamp claims remain outside the application timestamp footer."
            if not has_unverified_timestamp_claims
            else "An inline model-authored timestamp claim remains outside the application timestamp footer."
        ),
    ))
    if citation_provenance["citation_policy"] in {"prompt_included_chunks", "selected_anchors"}:
        quality_checks.append(_quality_check(
            "citation_prompt_provenance",
            citation_provenance["passed"],
            (
                "Every returned source chunk is within the prompt-visible citation set."
                if citation_provenance["passed"]
                else (
                    "Returned source chunks are not permitted by the active citation policy: "
                    + ", ".join(citation_provenance["source_chunk_ids_outside_allowed_set"])
                )
            ),
        ))

    generation_used_fallback = generation.get("grounded_financial_fallback_used") is True
    if str(case.get("id", "")) == "Q07" and generation_used_fallback:
        # The deterministic fallback starts as bullets, but the independent
        # claim verifier emits supported claims as a numbered list. Both forms
        # preserve the same required topic labels and must pass this structure check.
        required_fallback_labels = (
            ("Investment", r"(?im)^\s*(?:[-*]\s*|\d+[.)]\s*)Investment:"),
            ("DRT debt", r"(?im)^\s*(?:[-*]\s*|\d+[.)]\s*)DRT debt:"),
            ("Debt certificate", r"(?im)^\s*(?:[-*]\s*|\d+[.)]\s*)Debt certificate:"),
            ("Ministry of Finance recovery report",
             r"(?im)^\s*(?:[-*]\s*|\d+[.)]\s*)Ministry of Finance recovery report:"),
        )
        missing_fallback_labels = [
            label for label, pattern in required_fallback_labels
            if not re.search(pattern, _substantive_answer(answer))
        ]
        quality_checks.append(_quality_check(
            "financial_fallback_statements_are_structured",
            not missing_fallback_labels,
            (
                "The deterministic financial fallback uses complete, topic-labeled statements."
                if not missing_fallback_labels
                else "Missing complete financial statement labels: "
                + ", ".join(missing_fallback_labels)
            ),
        ))

    missing_context_groups = [
        group["label"]
        for group in evidence_group_results
        if not group["present_in_final_context"]
    ]
    quality_checks.append(_quality_check(
        "annotated_evidence_in_retrieved_context",
        not missing_context_groups,
        (
            "All annotated evidence groups are represented in the retrieved context."
            if not missing_context_groups
            else "Evidence groups missing from the retrieved context: "
            + ", ".join(missing_context_groups)
        ),
    ))

    timestamp_alignment_failures = []
    for group in evidence_group_results:
        if not group["present_in_final_context"]:
            continue
        if not group["present_in_returned_sources"]:
            timestamp_alignment_failures.append(
                f"{group['label']}: no returned clickable source"
            )
        elif not group["represented_in_plain_text_timestamp_summary"]:
            timestamp_alignment_failures.append(
                f"{group['label']}: not represented by the timestamp summary"
            )
    quality_checks.append(_quality_check(
        "evidence_source_and_timestamp_alignment",
        not timestamp_alignment_failures,
        (
            "Annotated answer evidence is represented by returned sources and the timestamp summary."
            if not timestamp_alignment_failures
            else "; ".join(timestamp_alignment_failures)
        ),
    ))
    if claim_source_timestamp_coverage["applicable"]:
        missing_claim_source_ranges = claim_source_timestamp_coverage[
            "missing_source_ranges"
        ]
        quality_checks.append(_quality_check(
            "verified_claim_source_timestamp_coverage",
            claim_source_timestamp_coverage["passed"] is True,
            (
                "Every returned source interval supporting an independently verified claim "
                "is represented in the timestamp summary."
                if claim_source_timestamp_coverage["passed"] is True
                else (
                    "Missing verified-claim source timestamp coverage: "
                    + "; ".join(
                        (
                            f"source {item.get('source_id')} "
                            f"{item.get('display_range')} "
                            f"(chunks: {', '.join(item.get('chunk_ids', []))})"
                        )
                        for item in missing_claim_source_ranges
                    )
                    if missing_claim_source_ranges
                    else "No returned source interval maps to the independently supported claim chunks."
                )
            ),
        ))
    if temporal_timestamp_alignment is not None:
        quality_checks.append(_quality_check(
            "timestamp_summary_matches_registered_temporal_evidence",
            temporal_timestamp_alignment["passed"],
            (
                (
                    f"Displayed timestamp ranges overlap "
                    f"{temporal_timestamp_alignment['matched_window_count']} / "
                    f"{temporal_timestamp_alignment['registered_window_count']} "
                    f"registered sections "
                    f"({temporal_timestamp_alignment['window_coverage']:.1%}); "
                    f"required coverage is "
                    f"{temporal_timestamp_alignment['required_window_coverage']:.1%}."
                )
            ),
        ))
    quality_checks.append(_quality_check(
        "encoding_integrity",
        not bool(mojibake_markers),
        (
            "No configured mojibake markers were detected."
            if not mojibake_markers
            else "Potential mojibake markers: " + ", ".join(mojibake_markers)
        ),
    ))

    generation = observability.get("generation")
    if not isinstance(generation, dict):
        generation = {}
    budget = generation.get("context_budget")
    budget_valid = (
        isinstance(budget, dict)
        and isinstance(budget.get("budget_chars"), int)
        and isinstance(budget.get("final_chars"), int)
        and 0 < budget["final_chars"] <= budget["budget_chars"]
    )
    quality_checks.append(_quality_check(
        "generation_context_budget",
        budget_valid,
        (
            f"Generation context is {budget['final_chars']} / {budget['budget_chars']} characters."
            if budget_valid
            else "Generation context-budget diagnostics are missing or exceed the configured budget."
        ),
    ))

    expected_behavior = case.get("expected_behavior", "answerable")
    if expected_behavior == "unanswerable":
        no_sources = len(returned_source_ids) == 0
        no_timestamps = len(timestamp_ranges) == 0
        quality_checks.append(_quality_check(
            "unanswerable_sources_suppressed",
            no_sources and no_timestamps,
            (
                "The unrelated/unanswerable question has no clickable sources or source timestamp claims."
                if no_sources and no_timestamps
                else "The unrelated/unanswerable question returned sources or timestamp claims."
            ),
        ))
    else:
        sources_present = len(returned_source_ids) > 0
        timestamp_alignment_ok = (
            len(timestamp_ranges) > 0
            and all(
                _timestamp_range_covered_by_sources(item, source_ranges)
                for item in timestamp_ranges
            )
        )
        quality_checks.append(_quality_check(
            "answerable_sources_present",
            sources_present,
            (
                "The answerable question returns at least one clickable source."
                if sources_present
                else "The answerable question did not return a clickable source."
            ),
        ))
        quality_checks.append(_quality_check(
            "timestamp_summary_matches_returned_sources",
            timestamp_alignment_ok,
            (
                "Every displayed timestamp range is fully covered by returned source intervals."
                if timestamp_alignment_ok
                else "The timestamp summary is missing or at least one displayed interval extends beyond the returned source intervals."
            ),
        ))

    quality = {
        "passed": all(item["passed"] for item in quality_checks),
        "checks": quality_checks,
        "failed_checks": [item["name"] for item in quality_checks if not item["passed"]],
    }
    return {
        "effective_retrieval_config": response.get("retrieval_config"),
        "retrieval_method": response.get("retrieval_method"),
        "citation_provenance": citation_provenance,
        "final_context_chunk_ids": final_context_ids,
        "selected_anchor_chunk_ids": anchor_ids,
        "context_only_chunk_ids": [
            chunk_id for chunk_id in final_context_ids if chunk_id not in anchor_set
        ],
        "returned_source_chunk_ids": returned_source_ids,
        "plain_text_timestamp_ranges": timestamp_ranges,
        "unverified_model_timestamp_claims_present": has_unverified_timestamp_claims,
        "temporal_timestamp_alignment": temporal_timestamp_alignment,
        "source_ranges": source_ranges,
        "claim_source_timestamp_coverage": claim_source_timestamp_coverage,
        "answer_text_encoding_suspect": bool(mojibake_markers),
        "possible_mojibake_markers": mojibake_markers,
        "annotated_evidence_groups": evidence_group_results,
        "quality": quality,
    }


def build_coverage_manifest(
    cases: tuple[dict[str, Any], ...] | list[dict[str, Any]],
) -> dict[str, Any]:
    """Account for every registered video/question and disclose unevaluated cases."""
    audited_by_video: dict[str, list[dict[str, Any]]] = {}
    unregistered_cases: list[dict[str, str]] = []
    seen_keys: set[tuple[str, str]] = set()
    duplicate_cases: list[dict[str, str]] = []

    for case in cases:
        video_id = str(case.get("video_id", ""))
        question_id = str(case.get("id", ""))
        benchmark = VIDEO_BENCHMARKS.get(video_id)
        question_ids = (
            {str(item.get("id")) for item in benchmark.question_cases}
            if benchmark is not None
            else set()
        )
        if benchmark is None or question_id not in question_ids:
            unregistered_cases.append({
                "video_id": video_id,
                "question_id": question_id,
            })
            continue
        key = (video_id, question_id)
        if key in seen_keys:
            duplicate_cases.append({
                "video_id": video_id,
                "question_id": question_id,
            })
        seen_keys.add(key)
        audited_by_video.setdefault(video_id, []).append(case)

    video_rows = []
    unassessed_question_cases = []
    for video_id, benchmark in VIDEO_BENCHMARKS.items():
        audited_cases = audited_by_video.get(video_id, [])
        audited_ids = {str(case.get("id")) for case in audited_cases}
        registered_ids = [str(case.get("id")) for case in benchmark.question_cases]
        not_audited = [
            question_id for question_id in registered_ids
            if question_id not in audited_ids
        ]
        for question_id in not_audited:
            unassessed_question_cases.append({
                "video_id": video_id,
                "transcript_language": benchmark.transcript_language,
                "question_id": question_id,
                "status": "retrieval_benchmark_only_not_live_answer_source_audited",
            })
        positive_count = sum(
            case.get("expected_behavior") == "answerable"
            for case in audited_cases
        )
        negative_count = sum(
            case.get("expected_behavior") == "unanswerable"
            for case in audited_cases
        )
        video_rows.append({
            "video_id": video_id,
            "title": benchmark.title,
            "transcript_language": benchmark.transcript_language,
            "video_url": benchmark.video_url,
            "transcript_source_url": benchmark.transcript_source_url,
            "caption_track_kind": benchmark.caption_track_kind,
            "transcript_source_kind": benchmark.transcript_source_kind,
            "annotation_source_urls": list(benchmark.annotation_source_urls),
            "caption_validation_note": benchmark.caption_validation_note,
            "registered_question_case_count": len(registered_ids),
            "live_audit_question_ids": [
                str(case.get("id")) for case in audited_cases
            ],
            "live_audit_case_count": len(audited_cases),
            "live_answerable_case_count": positive_count,
            "live_unanswerable_control_count": negative_count,
            "unevaluated_question_ids": not_audited,
            "representative_live_coverage_passed": (
                positive_count >= 1 and negative_count >= 1
            ),
        })

    blocker = BENCHMARK_CURATION_BLOCKERS
    blocked_languages = []
    if isinstance(blocker, dict) and blocker:
        blocked_languages.append(dict(blocker))

    expected_video_ids = set(VIDEO_BENCHMARKS)
    covered_video_ids = set(audited_by_video)
    all_videos_have_representative_coverage = (
        covered_video_ids == expected_video_ids
        and all(row["representative_live_coverage_passed"] for row in video_rows)
    )
    return {
        "supported_live_languages": list(SUPPORTED_LIVE_LANGUAGES),
        "registered_video_count": len(VIDEO_BENCHMARKS),
        "registered_question_case_count": sum(
            len(benchmark.question_cases)
            for benchmark in VIDEO_BENCHMARKS.values()
        ),
        "live_audit_case_count": len(cases),
        "live_audit_video_count": len(covered_video_ids),
        "all_registered_videos_have_answerable_and_unanswerable_live_cases": (
            all_videos_have_representative_coverage
        ),
        "unregistered_live_cases": unregistered_cases,
        "duplicate_live_cases": duplicate_cases,
        "blocked_languages": blocked_languages,
        "videos": video_rows,
        "question_case_accounting": {
            "live_audited_count": len(seen_keys),
            "not_live_audited_count": len(unassessed_question_cases),
            "not_live_audited_cases": unassessed_question_cases,
            "accounting_complete": (
                not unregistered_cases
                and not duplicate_cases
                and len(seen_keys) + len(unassessed_question_cases)
                == sum(len(benchmark.question_cases) for benchmark in VIDEO_BENCHMARKS.values())
            ),
        },
    }


def _read_git_state() -> dict[str, Any]:
    def run_git(*args: str) -> str | None:
        try:
            result = subprocess.run(
                ["git", *args],
                cwd=PROJECT_ROOT,
                check=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
            )
        except OSError:
            return None
        if result.returncode != 0:
            return None
        return result.stdout.strip()

    status = run_git("status", "--porcelain")
    return {
        "runner_git_commit": run_git("rev-parse", "HEAD"),
        "runner_working_tree_clean": status == "",
    }


def _post_chat(
    base_url: str,
    case: dict[str, Any],
    timeout_seconds: float,
) -> dict[str, Any]:
    request_body = json.dumps(
        {"video_id": case["video_id"], "question": case["question"]},
        ensure_ascii=False,
    ).encode("utf-8")

    status_code: int | None = None
    content_type: str | None = None
    raw_body = b""
    transport_error = None
    request_attempts = 0
    rate_limit_retry_wait_seconds = 0.0

    for attempt in range(AUDIT_RATE_LIMIT_RETRIES + 1):
        request_attempts += 1
        request = Request(
            f"{base_url.rstrip('/')}/chat",
            data=request_body,
            headers={
                "Content-Type": "application/json; charset=utf-8",
                "Accept": "application/json",
            },
            method="POST",
        )
        response_headers = None
        try:
            with urlopen(request, timeout=timeout_seconds) as response:
                status_code = response.status
                content_type = response.headers.get("Content-Type")
                response_headers = response.headers
                raw_body = response.read()
        except HTTPError as error:
            status_code = error.code
            response_headers = error.headers
            content_type = (
                error.headers.get("Content-Type") if error.headers else None
            )
            raw_body = error.read()
        except (URLError, TimeoutError, OSError) as error:
            transport_error = str(error)
            break

        if status_code != 429 or attempt >= AUDIT_RATE_LIMIT_RETRIES:
            break

        retry_after: float | None = None
        if response_headers is not None:
            try:
                raw_retry_after = response_headers.get("Retry-After")
                if raw_retry_after is not None:
                    candidate = float(raw_retry_after)
                    if math.isfinite(candidate) and candidate >= 0:
                        retry_after = candidate
            except (AttributeError, TypeError, ValueError):
                retry_after = None

        if retry_after is None:
            retry_after = AUDIT_RATE_LIMIT_FALLBACK_WAIT_SECONDS

        wait_seconds = retry_after + AUDIT_RATE_LIMIT_BUFFER_SECONDS
        rate_limit_retry_wait_seconds += wait_seconds
        time.sleep(wait_seconds)

    payload: dict[str, Any] | None = None
    parse_error = None
    if raw_body:
        try:
            payload = decode_json_response(raw_body)
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
            parse_error = str(error)

    success = (
        status_code is not None
        and 200 <= status_code < 300
        and isinstance(payload, dict)
        and isinstance(payload.get("answer"), str)
    )

    result: dict[str, Any] = {
        "case_id": case["id"],
        "video_id": case["video_id"],
        "question": case["question"],
        "status": "success" if success else "error",
        "http_status": status_code,
        "content_type": content_type,
        "response_body_sha256": hashlib.sha256(raw_body).hexdigest() if raw_body else None,
        "transport_error": transport_error,
        "response_parse_error": parse_error,
        "request_attempts": request_attempts,
        "rate_limit_retry_count": max(0, request_attempts - 1),
        "rate_limit_retry_wait_seconds": round(rate_limit_retry_wait_seconds, 3),
        "response": payload,
    }
    if isinstance(payload, dict) and isinstance(payload.get("answer"), str):
        result["audit"] = analyze_response(case, payload)
    elif raw_body and payload is None:
        result["unparsed_response_body"] = raw_body.decode("utf-8", errors="replace")
    return result


def run_audit(
    *,
    base_url: str,
    output_path: Path,
    timeout_seconds: float,
    cases: tuple[dict[str, Any], ...] = AUDIT_CASES,
    report_id: str = REPORT_ID,
    expected_configuration: dict[str, Any] | None = None,
    require_full_pilot_coverage: bool = False,
    require_full_registry_coverage: bool = False,
) -> dict[str, Any]:
    results = [
        _post_chat(base_url, case, timeout_seconds)
        for case in cases
    ]

    successful_audits = [
        item.get("audit")
        for item in results
        if item.get("status") == "success" and isinstance(item.get("audit"), dict)
    ]
    configs = [
        audit.get("effective_retrieval_config")
        for audit in successful_audits
        if isinstance(audit.get("effective_retrieval_config"), dict)
    ]
    effective_config = configs[0] if configs else None
    # Require one effective config for every attempted case. A subset of
    # matching configurations must not masquerade as cross-case consistency.
    configs_consistent = (
        len(configs) == len(cases)
        and bool(configs)
        and all(config == configs[0] for config in configs)
    )

    config_matches_expected: bool | None = None
    if expected_configuration is not None:
        config_matches_expected = (
            isinstance(effective_config, dict)
            and all(
                effective_config.get(key) == value
                for key, value in expected_configuration.items()
            )
        )

    cases_succeeded = sum(item.get("status") == "success" for item in results)
    cases_failed = sum(item.get("status") != "success" for item in results)
    quality_failures = [
        {
            "case_id": item.get("case_id"),
            "failed_checks": item.get("audit", {}).get("quality", {}).get("failed_checks", []),
        }
        for item in results
        if item.get("status") != "success"
        or not item.get("audit", {}).get("quality", {}).get("passed", False)
    ]
    if not configs_consistent:
        quality_failures.append({
            "case_id": "ALL",
            "failed_checks": ["effective_server_configuration_consistency"],
        })
    if config_matches_expected is False:
        quality_failures.append({
            "case_id": "ALL",
            "failed_checks": ["effective_server_configuration_matches_expected"],
        })

    coverage_manifest = build_coverage_manifest(cases)
    coverage_passed = (
        coverage_manifest["all_registered_videos_have_answerable_and_unanswerable_live_cases"]
        and coverage_manifest["unregistered_live_cases"] == []
        and coverage_manifest["duplicate_live_cases"] == []
        and coverage_manifest["question_case_accounting"]["accounting_complete"]
    )
    registry_accounting = coverage_manifest["question_case_accounting"]
    full_registry_coverage_passed = (
        coverage_manifest["unregistered_live_cases"] == []
        and coverage_manifest["duplicate_live_cases"] == []
        and registry_accounting["accounting_complete"]
        and registry_accounting["live_audited_count"]
        == coverage_manifest["registered_question_case_count"]
        and registry_accounting["not_live_audited_count"] == 0
    )
    if require_full_pilot_coverage and not coverage_passed:
        quality_failures.append({
            "case_id": "ALL",
            "failed_checks": ["representative_five_video_live_coverage"],
        })
    if require_full_registry_coverage and not full_registry_coverage_passed:
        quality_failures.append({
            "case_id": "ALL",
            "failed_checks": ["all_registered_question_cases_live_audited"],
        })

    quality_passed = (
        cases_succeeded == len(cases)
        and cases_failed == 0
        and configs_consistent
        and config_matches_expected is not False
        and (coverage_passed or not require_full_pilot_coverage)
        and (full_registry_coverage_passed or not require_full_registry_coverage)
        and not quality_failures
    )

    report = {
        "report_schema_version": "1.2.0",
        "report_id": report_id,
        "generated_at": datetime.now().astimezone().isoformat(),
        "backend_base_url": base_url.rstrip("/"),
        **_read_git_state(),
        "live_suite_case_ids": [str(case.get("id")) for case in cases],
        "expected_server_configuration": expected_configuration,
        "effective_server_configuration": effective_config,
        "effective_server_configuration_consistent_across_cases": configs_consistent,
        "effective_server_configuration_matches_expected": config_matches_expected,
        "coverage_manifest": coverage_manifest,
        "full_registry_coverage_passed": full_registry_coverage_passed,
        "cases_attempted": len(cases),
        "cases_succeeded": cases_succeeded,
        "cases_failed": cases_failed,
        "quality_passed": quality_passed,
        "quality_failures": quality_failures,
        "results": results,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report

def select_audit_cases(
    cases: tuple[dict[str, Any], ...],
    requested_ids: list[str],
) -> tuple[dict[str, Any], ...]:
    """Select an ordered, unique subset of suite cases by exact case ID."""
    available = {str(case.get("id")): case for case in cases}
    duplicates = sorted({
        case_id for case_id in requested_ids
        if requested_ids.count(case_id) > 1
    })
    if duplicates:
        raise ValueError(
            "Duplicate case IDs are not allowed: " + ", ".join(duplicates)
        )

    unknown = [case_id for case_id in requested_ids if case_id not in available]
    if unknown:
        raise ValueError(
            "Unknown case IDs for the selected suite: " + ", ".join(unknown)
        )
    if not requested_ids:
        raise ValueError("At least one case ID must be selected.")

    return tuple(available[case_id] for case_id in requested_ids)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the live answer/source audit against a local FastAPI backend."
    )
    parser.add_argument(
        "--suite",
        choices=("phase10_10", "phase10_11", "phase11_0"),
        default="phase10_11",
        help=(
            "Use the three-case closure audit, frozen 16-case pilot suite, "
            "or Phase 11.0 full 43-question registry suite."
        ),
    )
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8000",
        help="Base URL of the running local FastAPI service.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="JSON report path. A suite-specific safe default is used when omitted.",
    )
    parser.add_argument(
        "--case-ids",
        default=None,
        help=(
            "Optional comma-separated subset of case IDs from the selected suite, "
            "for a small controlled model-comparison pilot. When used, --output "
            "is required and the full-suite coverage gate is disabled."
        ),
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=120.0,
        help="Per-request timeout in seconds.",
    )
    parser.add_argument(
        "--expected-namespace",
        default="phase10-10-acceptance-minilm-20261023",
        help="Expected isolated index namespace for the Phase 10.11 live suite.",
    )
    parser.add_argument(
        "--expected-embedding-model",
        default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        help="Expected embedding model for the Phase 10.11 live suite.",
    )
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("--timeout must be greater than zero.")
    if args.case_ids is not None and args.output is None:
        parser.error("--output is required when --case-ids is used.")

    requested_case_ids = None
    if args.case_ids is not None:
        requested_case_ids = [
            item.strip().upper()
            for item in args.case_ids.split(",")
            if item.strip()
        ]
        if not requested_case_ids:
            parser.error("--case-ids must contain at least one case ID.")

    expected_configuration = None
    require_full_pilot_coverage = False
    require_full_registry_coverage = False

    if args.suite == "phase10_10":
        cases = AUDIT_CASES
        report_id = REPORT_ID
        output_path = args.output or DEFAULT_OUTPUT
    elif args.suite == "phase10_11":
        cases = PHASE10_11_AUDIT_CASES
        report_id = PHASE10_11_REPORT_ID
        output_path = args.output or PHASE10_11_DEFAULT_OUTPUT
        require_full_pilot_coverage = True
    else:
        cases = PHASE11_0_AUDIT_CASES
        report_id = PHASE11_0_REPORT_ID
        output_path = args.output or PHASE11_0_DEFAULT_OUTPUT
        require_full_pilot_coverage = True
        require_full_registry_coverage = True

    if args.suite in {"phase10_11", "phase11_0"}:
        expected_configuration = {
            "embedding_model": args.expected_embedding_model,
            "index_namespace": args.expected_namespace,
            "citation_policy": "prompt_included_chunks",
            "top_k": 4,
            "fetch_k": 10,
            "lambda_mult": 0.7,
            "max_distance": 1.3,
            "context_expansion_chunks": 1,
            "context_max_chunks": 12,
            "dense_semantic_k": 24,
            "dense_semantic_fetch_k": 32,
            "dense_anchor_limit": 12,
            "dense_anchor_min_chunk_gap": 2,
            "dense_context_max_chunks": 16,
            "dense_facet_rerank_weight": 0.5,
            "rerank_enabled": False,
            "rerank_model": "cross-encoder/ms-marco-MiniLM-L6-v2",
            "rerank_candidate_k": 24,
            "rerank_batch_size": 16,
            "rerank_max_length": 512,
        }

    if requested_case_ids is not None:
        try:
            cases = select_audit_cases(cases, requested_case_ids)
        except ValueError as error:
            parser.error(str(error))
        report_id = f"{report_id}_subset"
        require_full_pilot_coverage = False
        require_full_registry_coverage = False

    report = run_audit(
        base_url=args.base_url,
        output_path=output_path,
        timeout_seconds=args.timeout,
        cases=cases,
        report_id=report_id,
        expected_configuration=expected_configuration,
        require_full_pilot_coverage=require_full_pilot_coverage,
        require_full_registry_coverage=require_full_registry_coverage,
    )
    print(
        json.dumps(
            {
                "report_path": str(output_path),
                "report_id": report["report_id"],
                "report_schema_version": report["report_schema_version"],
                "cases_attempted": report["cases_attempted"],
                "cases_succeeded": report["cases_succeeded"],
                "cases_failed": report["cases_failed"],
                "quality_passed": report["quality_passed"],
                "full_registry_coverage_passed": report["full_registry_coverage_passed"],
                "quality_failures": report["quality_failures"],
                "effective_server_configuration": report["effective_server_configuration"],
                "effective_server_configuration_consistent_across_cases": (
                    report["effective_server_configuration_consistent_across_cases"]
                ),
                "effective_server_configuration_matches_expected": (
                    report["effective_server_configuration_matches_expected"]
                ),
                "coverage_manifest": report["coverage_manifest"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if report["quality_passed"] else 1

if __name__ == "__main__":
    raise SystemExit(main())
