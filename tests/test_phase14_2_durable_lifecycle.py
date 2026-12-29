"""Deterministic restart/recovery tests for the Phase 14.2 durable index lifecycle."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

from Backend.rag_system import browser_transcripts, index_service, indexing, retrieval
from Backend.rag_system.browser_transcripts import (
    BrowserTranscriptSubmission,
    fingerprint_browser_transcript,
    stage_browser_transcript,
)
from Backend.rag_system.indexing import IndexAction, IndexState
from Backend.rag_system.index_jobs import (
    JOB_BUILDING,
    JOB_QUEUED,
    JOB_READY,
    IndexJobStore,
)

VIDEO_ID = "Gfr50f6ZBvo"

# These tests launch a fresh interpreter that cold-imports the indexing stack.
# Windows Defender and first-import costs make the old 15/30-second Linux-sized
# deadlines unreliable on Windows. Keep a bounded platform-aware deadline and
# report the child's last bootstrap stage when it is exceeded.
_CHILD_PROCESS_BOUNDARY_TIMEOUT_SECONDS = 90 if os.name == "nt" else 30


def _child_process_diagnostics(progress_path: Path, log_path: Path) -> str:
    """Return the last child bootstrap stage and a bounded output tail."""
    stage = "progress file not written"
    if progress_path.is_file():
        try:
            stage = json.loads(progress_path.read_text(encoding="utf-8")).get(
                "stage",
                "stage missing",
            )
        except (OSError, ValueError, TypeError):
            stage = "progress file unreadable"

    output_tail = ""
    if log_path.is_file():
        try:
            output_tail = log_path.read_text(
                encoding="utf-8",
                errors="replace",
            )[-4000:]
        except OSError as error:
            output_tail = f"<could not read child log: {error}>"

    return f"last_child_stage={stage!r}; child_output_tail={output_tail!r}"


@pytest.mark.unit
def test_new_store_instance_recovers_expired_browser_index_job_after_restart(tmp_path):
    database = tmp_path / "phase14_2_index_jobs.sqlite3"
    original_store = IndexJobStore(database, lease_seconds=60)

    queued = original_store.enqueue_browser_transcript(
        VIDEO_ID,
        action="create",
        fingerprint="a" * 64,
    )
    claimed = original_store.claim(VIDEO_ID, worker_id="worker-before-restart")

    assert claimed is not None
    assert claimed.status == JOB_BUILDING
    assert claimed.job_id == queued.job_id
    assert claimed.attempt == 1

    # Simulate an abrupt process termination: the worker never released its
    # lease or finalized the job. The database survives the process.
    expired_at = time.time() - 1
    with original_store._managed_connection() as connection:
        connection.execute(
            """
            UPDATE index_jobs
            SET lease_until = ?, updated_at = ?
            WHERE video_id = ?
            """,
            (expired_at, expired_at, VIDEO_ID),
        )

    # A fresh store object represents the process after backend restart.
    restarted_store = IndexJobStore(database, lease_seconds=60)
    assert restarted_store.get(VIDEO_ID).status == JOB_BUILDING

    recovered_count = restarted_store.recover_expired_jobs()
    recovered = restarted_store.get(VIDEO_ID)

    assert recovered_count == 1
    assert recovered.status == JOB_QUEUED
    assert recovered.job_id == queued.job_id
    assert recovered.attempt == 1
    assert recovered.worker_id is None
    assert recovered.lease_until == 0
    assert recovered.browser_transcript_fingerprint == "a" * 64

    # A replacement worker may now claim the same durable job, while retaining
    # its video identity and the exact browser transcript revision.
    replacement_claim = restarted_store.claim(
        VIDEO_ID,
        worker_id="worker-after-restart",
    )
    assert replacement_claim is not None
    assert replacement_claim.job_id == queued.job_id
    assert replacement_claim.status == JOB_BUILDING
    assert replacement_claim.attempt == 2
    assert replacement_claim.worker_id == "worker-after-restart"
    assert replacement_claim.browser_transcript_fingerprint == "a" * 64


@pytest.mark.unit
def test_new_store_instance_does_not_reclaim_a_live_worker_lease(tmp_path):
    database = tmp_path / "phase14_2_live_lease.sqlite3"
    first_store = IndexJobStore(database, lease_seconds=60)
    second_store = IndexJobStore(database, lease_seconds=60)

    queued = first_store.enqueue_browser_transcript(
        VIDEO_ID,
        action="create",
        fingerprint="b" * 64,
    )
    claimed = first_store.claim(VIDEO_ID, worker_id="live-worker")

    assert claimed is not None
    assert claimed.job_id == queued.job_id

    assert second_store.recover_expired_jobs() == 0
    assert second_store.claim(VIDEO_ID, worker_id="replacement-worker") is None

    still_live = second_store.get(VIDEO_ID)
    assert still_live.status == JOB_BUILDING
    assert still_live.worker_id == "live-worker"
    assert still_live.job_id == queued.job_id
    assert still_live.browser_transcript_fingerprint == "b" * 64


@pytest.mark.unit
def test_restart_preserves_browser_revision_and_blocks_stale_ready_result(tmp_path):
    database = tmp_path / "phase14_2_revision.sqlite3"
    first_store = IndexJobStore(database, lease_seconds=60)
    original = first_store.enqueue_browser_transcript(
        VIDEO_ID,
        action="create",
        fingerprint="c" * 64,
    )
    claimed = first_store.claim(VIDEO_ID, worker_id="worker-a")
    assert claimed is not None

    restarted_store = IndexJobStore(database, lease_seconds=60)
    updated = restarted_store.enqueue_browser_transcript(
        VIDEO_ID,
        action="create",
        fingerprint="d" * 64,
    )

    assert updated.job_id == original.job_id
    assert updated.status == JOB_BUILDING
    assert updated.browser_transcript_fingerprint == "d" * 64

    # The pre-restart worker may still finish late, but it cannot mark its
    # obsolete transcript revision ready.
    assert first_store.mark_ready(
        claimed.job_id,
        worker_id="worker-a",
        action="create",
        indexed_transcript_fingerprint="c" * 64,
    ) is False
    assert restarted_store.get(VIDEO_ID).status == JOB_BUILDING

    assert restarted_store.mark_ready(
        claimed.job_id,
        worker_id="worker-a",
        action="create",
        indexed_transcript_fingerprint="d" * 64,
    ) is True
    assert restarted_store.get(VIDEO_ID).status == JOB_READY

@pytest.mark.unit
def test_backend_startup_recovery_dispatches_expired_browser_index_job(
    tmp_path,
    monkeypatch,
):
    from Backend.rag_system import index_service

    database = tmp_path / "phase14_2_startup_recovery.sqlite3"
    store = IndexJobStore(database, lease_seconds=60)
    original = store.enqueue_browser_transcript(
        VIDEO_ID,
        action="create",
        fingerprint="e" * 64,
    )
    claimed = store.claim(VIDEO_ID, worker_id="previous-process-worker")
    assert claimed is not None

    expired_at = time.time() - 1
    with store._managed_connection() as connection:
        connection.execute(
            "UPDATE index_jobs SET lease_until = ?, updated_at = ? WHERE video_id = ?",
            (expired_at, expired_at, VIDEO_ID),
        )

    dispatched = []
    monkeypatch.setattr(index_service, "_JOB_STORE", store)
    monkeypatch.setattr(
        index_service,
        "_dispatch_available_jobs",
        lambda: dispatched.extend(store.list_queued(limit=8)),
    )

    index_service.recover_index_jobs()

    recovered = store.get(VIDEO_ID)
    assert recovered.status == JOB_QUEUED
    assert recovered.job_id == original.job_id
    assert recovered.browser_transcript_fingerprint == "e" * 64
    assert [job.job_id for job in dispatched] == [original.job_id]




@pytest.mark.unit
def test_identical_active_browser_revision_keeps_one_durable_job(tmp_path):
    store = IndexJobStore(tmp_path / "identical_revision.sqlite3")
    first = store.enqueue_browser_transcript(
        VIDEO_ID,
        action="create",
        fingerprint="1" * 64,
    )
    duplicate = store.enqueue_browser_transcript(
        VIDEO_ID,
        action="create",
        fingerprint="1" * 64,
    )

    assert duplicate.job_id == first.job_id
    assert duplicate.status == JOB_QUEUED
    assert duplicate.browser_transcript_fingerprint == "1" * 64
    assert store.get(VIDEO_ID).job_id == first.job_id


@pytest.mark.unit
def test_changed_browser_revision_after_ready_queues_a_new_rebuild(tmp_path):
    store = IndexJobStore(tmp_path / "changed_after_ready.sqlite3")
    first = store.enqueue_browser_transcript(
        VIDEO_ID,
        action="create",
        fingerprint="2" * 64,
    )
    claimed = store.claim(VIDEO_ID, worker_id="first-worker")

    assert claimed is not None
    assert store.mark_ready(
        first.job_id,
        worker_id="first-worker",
        action="create",
        indexed_transcript_fingerprint="2" * 64,
    )

    rebuild = store.enqueue_browser_transcript(
        VIDEO_ID,
        action="rebuild",
        fingerprint="3" * 64,
    )

    assert rebuild.job_id != first.job_id
    assert rebuild.status == JOB_QUEUED
    assert rebuild.action == "rebuild"
    assert rebuild.attempt == 0
    assert rebuild.browser_transcript_fingerprint == "3" * 64


@pytest.mark.unit
def test_sqlite_worker_reconciles_new_browser_revision_before_ready(
    tmp_path,
    monkeypatch,
):
    database = tmp_path / "worker_revision_convergence.sqlite3"
    store = IndexJobStore(database, lease_seconds=60)
    old_fingerprint = "4" * 64
    new_fingerprint = "5" * 64
    queued = store.enqueue_browser_transcript(
        VIDEO_ID,
        action="create",
        fingerprint=old_fingerprint,
    )

    build_calls = []
    provenance = {
        "source": "youtube_browser_captions",
        "fingerprint": old_fingerprint,
    }

    def build(_video_id, languages=None, force_rebuild=False):
        build_calls.append(force_rebuild)
        if len(build_calls) == 1:
            revised = store.enqueue_browser_transcript(
                VIDEO_ID,
                action="rebuild",
                fingerprint=new_fingerprint,
            )
            assert revised.job_id == queued.job_id
            assert revised.status == JOB_BUILDING
        else:
            provenance["fingerprint"] = new_fingerprint
        return object(), IndexAction.CREATE

    monkeypatch.setattr(index_service, "_JOB_STORE", store)
    monkeypatch.setattr(index_service, "_WORKER_ID", "phase14-2-revision-worker")
    monkeypatch.setattr(index_service, "ensure_index_with_action", build)
    monkeypatch.setattr(
        index_service,
        "get_index_state",
        lambda _video_id: IndexState.VALID,
    )
    monkeypatch.setattr(
        index_service,
        "get_index_transcript_provenance",
        lambda _video_id: dict(provenance),
    )

    index_service._run_index_job(VIDEO_ID)

    finished = store.get(VIDEO_ID)
    assert build_calls == [False, True]
    assert finished is not None
    assert finished.job_id == queued.job_id
    assert finished.status == JOB_READY
    assert finished.browser_transcript_fingerprint == new_fingerprint


@pytest.mark.unit
def test_killed_worker_process_recovers_same_sqlite_job_after_restart(
    tmp_path,
    monkeypatch,
):
    database = tmp_path / "killed_worker.sqlite3"
    marker = tmp_path / "worker-claimed.json"
    progress = tmp_path / "worker-progress.json"
    child_log = tmp_path / "worker-child.log"
    original_fingerprint = "6" * 64
    store = IndexJobStore(database, lease_seconds=60)
    queued = store.enqueue_browser_transcript(
        VIDEO_ID,
        action="create",
        fingerprint=original_fingerprint,
    )

    child_script = r"""
import json
import os
import sys
import time
from pathlib import Path

database_path, marker_path, progress_path, video_id = sys.argv[1:5]

def write_progress(stage):
    Path(progress_path).write_text(
        json.dumps({"stage": stage}),
        encoding="utf-8",
    )

write_progress("child-started")
os.environ["INDEX_JOB_DB_PATH"] = database_path
write_progress("before-index-service-import")

from Backend.rag_system import index_service
write_progress("after-index-service-import")
from Backend.rag_system.index_jobs import IndexJobStore
write_progress("after-index-job-store-import")

index_service._JOB_STORE = IndexJobStore(database_path, lease_seconds=60)
index_service._WORKER_ID = "phase14-2-child-worker"
write_progress("store-configured")

def block_inside_worker_build(video_id, languages=None, force_rebuild=False):
    write_progress("worker-build-hook-entered")
    job = index_service._JOB_STORE.get(video_id)
    Path(marker_path).write_text(
        json.dumps({
            "job_id": job.job_id,
            "fingerprint": job.browser_transcript_fingerprint,
            "attempt": job.attempt,
            "status": job.status,
            "worker_id": job.worker_id,
        }),
        encoding="utf-8",
    )
    while True:
        time.sleep(0.1)

index_service.ensure_index_with_action = block_inside_worker_build
write_progress("before-run-index-job")
index_service._run_index_job(video_id)
write_progress("after-run-index-job")
"""
    repository_root = Path(__file__).resolve().parents[1]
    with child_log.open("w", encoding="utf-8") as output:
        process = subprocess.Popen(
            [
                sys.executable,
                "-u",
                "-c",
                child_script,
                str(database),
                str(marker),
                str(progress),
                VIDEO_ID,
            ],
            cwd=repository_root,
            stdout=output,
            stderr=subprocess.STDOUT,
            text=True,
        )

    try:
        deadline = time.monotonic() + _CHILD_PROCESS_BOUNDARY_TIMEOUT_SECONDS
        while time.monotonic() < deadline and not marker.exists():
            if process.poll() is not None:
                pytest.fail(
                    "Worker subprocess exited before acquiring its lease. "
                    + _child_process_diagnostics(progress, child_log)
                )
            time.sleep(0.05)

        assert marker.is_file(), (
            "Worker subprocess did not reach the claimed-job boundary. "
            + _child_process_diagnostics(progress, child_log)
        )
        marker_payload = json.loads(marker.read_text(encoding="utf-8"))
        assert marker_payload == {
            "job_id": queued.job_id,
            "fingerprint": original_fingerprint,
            "attempt": 1,
            "status": JOB_BUILDING,
            "worker_id": "phase14-2-child-worker",
        }
    finally:
        if process.poll() is None:
            process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)

    restarted_store = IndexJobStore(database, lease_seconds=60)
    still_building = restarted_store.get(VIDEO_ID)
    assert still_building is not None
    assert still_building.status == JOB_BUILDING
    assert still_building.job_id == queued.job_id
    assert still_building.browser_transcript_fingerprint == original_fingerprint

    # A fresh worker must not steal a lease that the killed process still has
    # on record. Once the lease expires, startup recovery makes it dispatchable.
    assert restarted_store.claim(
        VIDEO_ID,
        worker_id="premature-replacement",
    ) is None
    expired_at = time.time() - 1
    with restarted_store._managed_connection() as connection:
        connection.execute(
            "UPDATE index_jobs SET lease_until = ?, updated_at = ? WHERE video_id = ?",
            (expired_at, expired_at, VIDEO_ID),
        )

    dispatched = []
    monkeypatch.setattr(index_service, "_JOB_STORE", restarted_store)
    monkeypatch.setattr(
        index_service,
        "_dispatch_available_jobs",
        lambda: dispatched.extend(restarted_store.list_queued(limit=8)),
    )
    index_service.recover_index_jobs()

    assert [job.job_id for job in dispatched] == [queued.job_id]
    recovered = restarted_store.get(VIDEO_ID)
    assert recovered is not None
    assert recovered.status == JOB_QUEUED
    assert recovered.worker_id is None
    assert recovered.browser_transcript_fingerprint == original_fingerprint

    replacement = restarted_store.claim(
        VIDEO_ID,
        worker_id="phase14-2-replacement-worker",
    )
    assert replacement is not None
    assert replacement.job_id == queued.job_id
    assert replacement.status == JOB_BUILDING
    assert replacement.attempt == 2
    assert replacement.browser_transcript_fingerprint == original_fingerprint
    assert restarted_store.mark_ready(
        replacement.job_id,
        worker_id="phase14-2-replacement-worker",
        action="create",
        indexed_transcript_fingerprint=original_fingerprint,
    )
    completed = restarted_store.get(VIDEO_ID)
    assert completed is not None
    assert completed.status == JOB_READY
    assert completed.browser_transcript_fingerprint == original_fingerprint



@pytest.mark.unit
@pytest.mark.parametrize("interrupt_at", ["embedding", "publication"])
def test_killed_worker_during_embedding_or_faiss_publication_recovers_valid_index(
    tmp_path,
    monkeypatch,
    interrupt_at,
):
    """Kill during embedding or after FAISS staging, then recover the same job."""
    database = tmp_path / "faiss_interruption.sqlite3"
    staged_root = tmp_path / "browser-transcripts"
    vector_root = tmp_path / "vector-stores"
    marker = tmp_path / "faiss-staged-before-publish.json"
    progress = tmp_path / "faiss-worker-progress.json"
    child_log = tmp_path / "faiss-worker-child.log"
    monkeypatch.setattr(
        browser_transcripts,
        "BROWSER_TRANSCRIPT_DIRECTORY",
        staged_root,
    )
    monkeypatch.setattr(indexing, "VECTOR_STORE_ROOT", vector_root)
    monkeypatch.setattr(retrieval, "VECTOR_STORE_ROOT", vector_root)
    retrieval.load_vector_store.cache_clear()

    class DeterministicEmbeddings:
        def embed_documents(self, texts):
            return [
                [1.0, float((index % 7) + 1), 0.5, 0.25]
                for index, _text in enumerate(texts)
            ]

        def embed_query(self, _text):
            return [1.0, 1.0, 0.5, 0.25]

    monkeypatch.setattr(
        retrieval,
        "create_embedding_model",
        lambda: DeterministicEmbeddings(),
    )
    monkeypatch.setattr(
        indexing,
        "EMBEDDING_MODEL",
        "phase14-2-deterministic-test-embeddings",
    )

    submission = BrowserTranscriptSubmission(
        video_id=VIDEO_ID,
        language="English",
        language_code="en",
        is_generated=False,
        acquisition_method="youtube_player_timedtext",
        snippets=[
            {"text": "A persisted browser caption for process-restart testing.", "start": 0.0, "duration": 2.0},
            {"text": "A second caption verifies ordered transcript provenance.", "start": 2.0, "duration": 2.5},
        ],
    )
    stage_browser_transcript(submission)
    expected_fingerprint = fingerprint_browser_transcript(submission)
    store = IndexJobStore(database, lease_seconds=60)
    queued = store.enqueue_browser_transcript(
        VIDEO_ID,
        action="create",
        fingerprint=expected_fingerprint,
    )

    child_script = r"""
import json
import os
import sys
import time
from pathlib import Path

database_path, stage_root, vector_root, marker_path, progress_path, video_id, interrupt_at = sys.argv[1:8]

def write_progress(stage):
    Path(progress_path).write_text(
        json.dumps({"stage": stage}),
        encoding="utf-8",
    )

write_progress("child-started")
os.environ["INDEX_JOB_DB_PATH"] = database_path
write_progress("before-indexing-stack-import")

from Backend.rag_system import browser_transcripts, index_service, indexing, retrieval
write_progress("after-indexing-stack-import")
from Backend.rag_system.index_jobs import IndexJobStore
write_progress("after-index-job-store-import")

index_service._JOB_STORE = IndexJobStore(database_path, lease_seconds=60)
index_service._WORKER_ID = "phase14-2-faiss-interruption-worker"
write_progress("store-configured")
browser_transcripts.BROWSER_TRANSCRIPT_DIRECTORY = Path(stage_root)
indexing.VECTOR_STORE_ROOT = Path(vector_root)
retrieval.VECTOR_STORE_ROOT = Path(vector_root)
retrieval.load_vector_store.cache_clear()
indexing.EMBEDDING_MODEL = "phase14-2-deterministic-test-embeddings"

class DeterministicEmbeddings:
    def embed_documents(self, texts):
        if interrupt_at == "embedding":
            job = index_service._JOB_STORE.get(video_id)
            write_progress("embedding-boundary-reached")
            Path(marker_path).write_text(
                json.dumps({
                    "phase": "embedding",
                    "job_fingerprint": job.browser_transcript_fingerprint,
                    "text_count": len(texts),
                }),
                encoding="utf-8",
            )
            while True:
                time.sleep(0.05)
        return [
            [1.0, float((index % 7) + 1), 0.5, 0.25]
            for index, _text in enumerate(texts)
        ]

    def embed_query(self, _text):
        return [1.0, 1.0, 0.5, 0.25]

indexing.create_embedding_model = lambda: DeterministicEmbeddings()
retrieval.create_embedding_model = lambda: DeterministicEmbeddings()
original_rename = indexing._rename_directory_with_retry
final_index_path = Path(vector_root) / video_id

def block_after_staged_faiss_is_valid(source, destination):
    source_path = Path(source)
    destination_path = Path(destination)
    if (
        interrupt_at == "publication"
        and destination_path == final_index_path
        and source_path.is_dir()
    ):
        metadata = json.loads(
            (source_path / "metadata.json").read_text(encoding="utf-8")
        )
        write_progress("publication-boundary-reached")
        Path(marker_path).write_text(
            json.dumps({
                "phase": "publication",
                "job_fingerprint": (
                    index_service._JOB_STORE.get(video_id).browser_transcript_fingerprint
                ),
                "staging_path": str(source_path),
                "destination_path": str(destination_path),
                "files": sorted(item.name for item in source_path.iterdir()),
                "fingerprint": metadata.get("transcript_fingerprint"),
                "video_id": metadata.get("video_id"),
            }),
            encoding="utf-8",
        )
        # Simulate abrupt process death after FAISS files + metadata validate,
        # but before the final staging-directory rename commits the index.
        while True:
            time.sleep(0.05)
    return original_rename(source, destination)

indexing._rename_directory_with_retry = block_after_staged_faiss_is_valid
write_progress("before-run-index-job")
index_service._run_index_job(video_id)
write_progress("after-run-index-job")
"""
    repository_root = Path(__file__).resolve().parents[1]
    child_environment = dict(os.environ)
    child_environment["INDEX_JOB_DB_PATH"] = str(database)
    with child_log.open("w", encoding="utf-8") as output:
        process = subprocess.Popen(
            [
                sys.executable,
                "-u",
                "-c",
                child_script,
                str(database),
                str(staged_root),
                str(vector_root),
                str(marker),
                str(progress),
                VIDEO_ID,
                interrupt_at,
            ],
            cwd=repository_root,
            env=child_environment,
            stdout=output,
            stderr=subprocess.STDOUT,
            text=True,
        )

    try:
        deadline = time.monotonic() + _CHILD_PROCESS_BOUNDARY_TIMEOUT_SECONDS
        while time.monotonic() < deadline and not marker.exists():
            if process.poll() is not None:
                pytest.fail(
                    "Worker exited before the staged FAISS index reached the "
                    "pre-publication boundary. "
                    + _child_process_diagnostics(progress, child_log)
                )
            time.sleep(0.05)

        assert marker.is_file(), (
            "Worker did not reach the FAISS publication boundary. "
            + _child_process_diagnostics(progress, child_log)
        )
        marker_payload = json.loads(marker.read_text(encoding="utf-8"))
        assert marker_payload["job_fingerprint"] == expected_fingerprint
        final_index_path = vector_root / VIDEO_ID
        assert not final_index_path.exists(), "An interrupted index must not appear ready."
        if interrupt_at == "publication":
            assert marker_payload["phase"] == "publication"
            assert marker_payload["video_id"] == VIDEO_ID
            assert marker_payload["fingerprint"] == expected_fingerprint
            assert {"index.faiss", "index.pkl", "metadata.json"}.issubset(
                set(marker_payload["files"])
            )
            assert Path(marker_payload["staging_path"]).is_dir()
        else:
            assert marker_payload["phase"] == "embedding"
            assert marker_payload["text_count"] > 0
            assert not vector_root.exists() or not list(vector_root.glob(f".{VIDEO_ID}.staging-*"))

        interrupted_job = store.get(VIDEO_ID)
        assert interrupted_job is not None
        assert interrupted_job.job_id == queued.job_id
        assert interrupted_job.status == JOB_BUILDING
        assert interrupted_job.browser_transcript_fingerprint == expected_fingerprint
        assert interrupted_job.lease_until > time.time()

    finally:
        if process.poll() is None:
            process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)
        # Output is redirected to child_log, avoiding an unread subprocess
        # pipe that could fill during cold dependency imports on Windows.

    # A fresh worker/store recovers the expired lease and rebuilds from the
    # unchanged staged transcript. The test embeddings keep this deterministic
    # while still exercising the actual LangChain FAISS save and directory publish.
    interrupted_job = store.get(VIDEO_ID)
    assert interrupted_job is not None
    assert interrupted_job.status == JOB_BUILDING

    # Expire the lease explicitly after the child has been terminated. This
    # models the restart boundary without making the test depend on a short
    # wall-clock lease while real FAISS serialization runs.
    expired_at = time.time() - 1
    with store._managed_connection() as connection:
        connection.execute(
            "UPDATE index_jobs SET lease_until = ?, updated_at = ? WHERE video_id = ?",
            (expired_at, expired_at, VIDEO_ID),
        )

    restarted_store = IndexJobStore(database, lease_seconds=60)
    assert restarted_store.recover_expired_jobs() == 1
    recovered = restarted_store.get(VIDEO_ID)
    assert recovered is not None
    assert recovered.job_id == queued.job_id
    assert recovered.status == JOB_QUEUED
    assert recovered.browser_transcript_fingerprint == expected_fingerprint

    class DeterministicEmbeddings:
        def embed_documents(self, texts):
            return [
                [1.0, float((index % 7) + 1), 0.5, 0.25]
                for index, _text in enumerate(texts)
            ]

        def embed_query(self, _text):
            return [1.0, 1.0, 0.5, 0.25]

    monkeypatch.setattr(
        indexing,
        "create_embedding_model",
        lambda: DeterministicEmbeddings(),
    )
    monkeypatch.setattr(
        retrieval,
        "create_embedding_model",
        lambda: DeterministicEmbeddings(),
    )
    retrieval.load_vector_store.cache_clear()
    monkeypatch.setattr(index_service, "_JOB_STORE", restarted_store)
    monkeypatch.setattr(
        index_service,
        "_WORKER_ID",
        "phase14-2-faiss-restart-worker",
    )

    index_service._run_index_job(VIDEO_ID)

    completed = restarted_store.get(VIDEO_ID)
    assert completed is not None
    assert completed.job_id == queued.job_id
    assert completed.status == JOB_READY
    assert completed.attempt == 2
    assert completed.browser_transcript_fingerprint == expected_fingerprint
    assert indexing.get_index_state(VIDEO_ID) is IndexState.VALID
    assert indexing.get_index_transcript_provenance(VIDEO_ID) == {
        "source": "youtube_browser_captions",
        "fingerprint": expected_fingerprint,
    }
    assert {"index.faiss", "index.pkl", "metadata.json"}.issubset(
        {item.name for item in (vector_root / VIDEO_ID).iterdir()}
    )
    restored_submission = browser_transcripts.load_browser_transcript(VIDEO_ID)
    assert restored_submission is not None
    # load_browser_transcript validates the persisted JSON and SHA-256, then
    # returns a worker-facing namespace carrying that verified fingerprint.
    assert restored_submission.fingerprint == expected_fingerprint
    assert restored_submission.source == "youtube_browser_captions"
