"""Deterministic restart/recovery tests for the Phase 14.2 durable index lifecycle."""

from __future__ import annotations

import time

import pytest

from Backend.rag_system.index_jobs import (
    JOB_BUILDING,
    JOB_QUEUED,
    JOB_READY,
    IndexJobStore,
)

VIDEO_ID = "Gfr50f6ZBvo"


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

