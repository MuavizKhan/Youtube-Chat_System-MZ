import subprocess
import sys
from pathlib import Path

import pytest

from scripts.phase14_1_unseen_video_corpus import (
    CONTENT_DOMAINS,
    validate_manifest,
)


def make_manifest():
    cases = []
    timeline_order = [
        "short", "medium", "long",
        "short", "medium", "long",
        "short", "medium", "medium", "long",
    ]
    styles = [
        "lecture_tutorial",
        "interview_podcast",
        "panel_discussion",
        "news_presentation",
    ]
    index = 0
    for language in ("en", "hi", "ar"):
        for position in range(10):
            index += 1
            video_id = f"T{index:010d}"
            cases.append({
                "case_id": f"U14-{index:02d}",
                "candidate_status": "accepted",
                "caption_verified_in_player": True,
                "video_id": video_id,
                "video_url": f"https://www.youtube.com/watch?v={video_id}",
                "video_title": f"Test video {index}",
                "channel_name": f"Test channel {index // 2}",
                "channel_id": f"UC{index // 2:010d}",
                "languages": [language],
                "expected_language_code": language,
                "expected_generated": position % 2 == 0,
                "expected_timeline_class": timeline_order[position],
                "content_domain": CONTENT_DOMAINS[(index - 1) % 6],
                "speaking_style": styles[position % len(styles)],
                "accent_or_variety": "not_assessed",
                "caption_track_label": f"{language} captions",
                "verification_date": "2026-12-16",
                "verification_notes": "Synthetic validator fixture; not a real candidate.",
            })
    return {
        "schema_version": "1.0.0",
        "dataset_id": "phase14_1_unseen_video_corpus_v1",
        "manifest_status": "ready_for_acceptance",
        "cases": cases,
    }


def test_validate_manifest_accepts_complete_balanced_corpus():
    assert len(validate_manifest(make_manifest())) == 30


def test_validate_manifest_rejects_intake_template():
    manifest = make_manifest()
    manifest["manifest_status"] = "candidate_intake_template"
    with pytest.raises(ValueError, match="not ready"):
        validate_manifest(manifest)


def test_validate_manifest_rejects_duplicate_video_ids():
    manifest = make_manifest()
    manifest["cases"][1]["video_id"] = manifest["cases"][0]["video_id"]
    manifest["cases"][1]["video_url"] = manifest["cases"][0]["video_url"]
    with pytest.raises(ValueError, match="duplicate video_id"):
        validate_manifest(manifest)


def test_validate_manifest_rejects_existing_benchmark_video():
    from Backend.rag_system.benchmark_registry import VIDEO_BENCHMARKS

    manifest = make_manifest()
    protected_id = next(iter(VIDEO_BENCHMARKS))
    manifest["cases"][0]["video_id"] = protected_id
    manifest["cases"][0]["video_url"] = (
        f"https://www.youtube.com/watch?v={protected_id}"
    )
    with pytest.raises(ValueError, match="frozen benchmark, smoke, or Phase 14.0 validation"):
        validate_manifest(manifest)


def test_validate_manifest_rejects_phase11_smoke_video():
    manifest = make_manifest()
    manifest["cases"][0]["video_id"] = "k1vQz0Pedfs"
    manifest["cases"][0]["video_url"] = "https://www.youtube.com/watch?v=k1vQz0Pedfs"
    with pytest.raises(ValueError, match="frozen benchmark, smoke, or Phase 14.0 validation"):
        validate_manifest(manifest)



@pytest.mark.parametrize("video_id", ["YcAYmIFtA0o", "OlLEyrOHiM8"])
def test_validate_manifest_rejects_phase14_overview_validation_videos(video_id):
    manifest = make_manifest()
    manifest["cases"][0]["video_id"] = video_id
    manifest["cases"][0]["video_url"] = f"https://www.youtube.com/watch?v={video_id}"
    with pytest.raises(ValueError, match="frozen benchmark, smoke, or Phase 14.0 validation"):
        validate_manifest(manifest)


def test_validate_manifest_rejects_language_matrix_mismatch():
    manifest = make_manifest()
    manifest["cases"][0]["expected_language_code"] = "hi"
    manifest["cases"][0]["languages"] = ["hi"]
    with pytest.raises(ValueError, match="Expected 10 en videos"):
        validate_manifest(manifest)


def test_validate_manifest_rejects_incorrect_timeline_distribution():
    manifest = make_manifest()
    manifest["cases"][0]["expected_timeline_class"] = "long"
    with pytest.raises(ValueError, match="expected timeline counts"):
        validate_manifest(manifest)


def test_validate_manifest_rejects_channel_overrepresentation():
    manifest = make_manifest()
    shared_channel = manifest["cases"][0]["channel_id"]
    for index in (2, 3):
        manifest["cases"][index]["channel_id"] = shared_channel
    with pytest.raises(ValueError, match="at least 15 distinct channels"):
        validate_manifest(manifest)


def test_runner_exposes_documented_direct_script_invocation():
    project_root = Path(__file__).resolve().parents[1]
    runner = project_root / "scripts" / "phase14_1_unseen_video_corpus.py"
    completed = subprocess.run(
        [sys.executable, str(runner), "--help"],
        cwd=project_root,
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stderr
    assert "--manifest" in completed.stdout
    assert "--max-wait-seconds" in completed.stdout
