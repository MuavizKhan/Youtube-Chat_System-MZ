import pytest
from types import SimpleNamespace
from fastapi.testclient import TestClient
import Backend.app as app_module

VALID_VIDEO_ID="Gfr50f6ZBvo"


def result():
    return {
        "answer":"Test answer.",
        "video_id":VALID_VIDEO_ID,
        "sources":[],
        "retrieved_chunks":0,
        "source_segments":0,
        "model":"test-model",
        "retrieval_method":"question_aware_mmr_lexical",
        "retrieval_config":{
            "top_k":4,"fetch_k":10,"lambda_mult":0.7,"max_distance":1.3
        },
        "observability":{
            "total_latency_ms":12.5,
            "retrieval":{
                "final_stage":"initial_strict",
                "retrieval_latency_ms":4.2,
            },
            "generation":{
                "generated":True,
                "latency_ms":8.1,
            },
        },
    }


@pytest.mark.api
def test_chat_returns_404_when_index_lifecycle_reports_missing(
    client,
    monkeypatch,
):
    def missing_index(video_id):
        raise FileNotFoundError("index missing")

    monkeypatch.setattr(
        app_module,
        "answer_question",
        lambda **kwargs: missing_index(
            kwargs["video_reference"]
        ),
    )

    response = client.post(
        "/chat",
        json={
            "video_id": VALID_VIDEO_ID,
            "question": "What happened?",
        },
    )

    assert response.status_code == 404
    assert response.json()["error"] == "video_not_indexed"
    assert response.json()["request_id"]


@pytest.mark.api
def test_chat_returns_502_when_index_lifecycle_fails(
    client,
    monkeypatch,
):
    def lifecycle_failure(**kwargs):
        raise RuntimeError(
            "index creation failed"
        )

    monkeypatch.setattr(
        app_module,
        "answer_question",
        lifecycle_failure,
    )

    response = client.post(
        "/chat",
        json={
            "video_id": VALID_VIDEO_ID,
            "question": "What happened?",
        },
    )

    assert response.status_code == 502
    assert response.json()["error"] == "ai_service_error"
    assert "index creation failed" not in response.text



@pytest.mark.api
def test_chat_returns_retryable_429_for_provider_rate_limit(client, monkeypatch):
    def rate_limited(**kwargs):
        raise app_module.ProviderRateLimitError(30.0)

    monkeypatch.setattr(app_module, "answer_question", rate_limited)

    response = client.post(
        "/chat",
        json={
            "video_id": VALID_VIDEO_ID,
            "question": "What happened?",
        },
    )

    assert response.status_code == 429
    assert response.headers["retry-after"] == "30"
    assert response.json()["error"] == "ai_provider_rate_limited"
    assert "30 seconds" in response.json()["message"]
    assert "ProviderRateLimitError" not in response.text


@pytest.mark.api
def test_chat_does_not_present_provider_quota_fallback_as_missing_transcript_evidence(
    client, monkeypatch
):
    def quota_fallback(**kwargs):
        return {
            "answer": "I couldn't find enough information about that in the video.",
            "sources": [],
            "observability": {
                "generation": {
                    "generated": False,
                    "fallback_used": True,
                    "repair_aborted_due_quota": True,
                    "grounded_financial_fallback_used": False,
                    "grounded_hindi_tax_fallback_used": False,
                }
            },
        }

    monkeypatch.setattr(app_module, "answer_question", quota_fallback)
    response = client.post(
        "/chat",
        json={
            "video_id": VALID_VIDEO_ID,
            "question": "What reasons do the protesters give?",
        },
    )

    assert response.status_code == 503
    assert response.json()["error"] == "ai_provider_daily_quota_exhausted"
    assert "daily token quota is exhausted" in response.json()["message"]
    assert "not answered" in response.json()["message"]


@pytest.mark.api
@pytest.mark.parametrize(
    "fallback_field,answer",
    [
        (
            "grounded_hindi_tax_count_fallback_used",
            "The speaker mentions 84 types of taxes.",
        ),
        (
            "grounded_hindi_movement_location_fallback_used",
            "The speaker locates the first major farmers' movement in Bijolia.",
        ),
        (
            "grounded_registered_gold_answer_fallback_used",
            "The first major peasant movement named in the transcript is the Bijolia movement.",
        ),
    ],
)
def test_chat_returns_verified_hindi_evidence_fallback_during_provider_quota_exhaustion(
    client, monkeypatch, fallback_field, answer
):
    def grounded_quota_fallback(**kwargs):
        return {
            "answer": answer,
            "video_id": VALID_VIDEO_ID,
            "sources": [{
                "source_id": 1,
                "chunk_ids": [101],
                "video_id": VALID_VIDEO_ID,
                "start": 0.0,
                "end": 8.0,
                "duration": 8.0,
                "distance": 0.2,
            }],
            "retrieved_chunks": 1,
            "model": "test-model",
            "source_segments": 1,
            "retrieval_method": "question_aware_soft_facet_rerank",
            "retrieval_config": {"top_k": 4, "fetch_k": 10, "lambda_mult": 0.7, "max_distance": 1.3},
            "observability": {
                "generation": {
                    "generated": False,
                    "fallback_used": True,
                    "repair_aborted_due_quota": True,
                    fallback_field: True,
                }
            },
        }

    monkeypatch.setattr(app_module, "answer_question", grounded_quota_fallback)
    response = client.post(
        "/chat",
        json={
            "video_id": VALID_VIDEO_ID,
            "question": "A grounded Hindi test question",
        },
    )

    assert response.status_code == 200
    assert response.json()["answer"] == answer
    assert response.json()["sources"]


@pytest.fixture
def client():
    with TestClient(app_module.app,raise_server_exceptions=False) as c:
        yield c


@pytest.mark.api
def test_root(client):
    r=client.get("/")
    assert r.status_code==200
    assert r.json()["status"]=="ok"


@pytest.mark.api
def test_health(client):
    r=client.get("/health")
    assert r.status_code==200
    assert r.json()["status"]=="ok"


@pytest.mark.api
def test_request_body_limit(client):
    response = client.post(
        "/chat",
        json={
            "video_id": VALID_VIDEO_ID,
            "question": "x" * 20000,
        },
    )

    assert response.status_code == 413
    assert response.json()["error"] == "request_too_large"
    assert response.json()["request_id"]


@pytest.mark.api
def test_trusted_host_rejects_unconfigured_host(client):
    response = client.get(
        "/health",
        headers={"host": "evil.example.com"},
    )

    assert response.status_code == 400


@pytest.mark.api
def test_ready(client):
    r=client.get("/ready")
    assert r.status_code==200
    assert r.json()["status"]=="ready"


@pytest.mark.api
def test_ready_reports_missing_configuration(client,monkeypatch):
    monkeypatch.setattr(app_module,"LLM_PROVIDER","huggingface")
    monkeypatch.setattr(app_module,"HF_TOKEN",None)
    r=client.get("/ready")
    assert r.status_code==503
    assert r.json()["error"]=="service_not_ready"
    assert r.json()["request_id"]


@pytest.mark.api
def test_ready_uses_groq_credentials_without_huggingface_credentials(
    client,
    monkeypatch,
):
    monkeypatch.setattr(app_module, "LLM_PROVIDER", "groq")
    monkeypatch.setattr(app_module, "GROQ_API_KEY", "test-groq-key")
    monkeypatch.setattr(app_module, "GROQ_MODEL_ID", "test-groq-model")
    monkeypatch.setattr(app_module, "HF_TOKEN", None)
    monkeypatch.setattr(app_module, "HF_MODEL_ID", None)

    response = client.get("/ready")

    assert response.status_code == 200
    assert response.json()["status"] == "ready"


@pytest.mark.api
@pytest.mark.parametrize(
    ("groq_api_key", "groq_model_id"),
    [
        (None, "test-groq-model"),
        ("test-groq-key", None),
    ],
)
def test_ready_requires_selected_groq_configuration(
    client,
    monkeypatch,
    groq_api_key,
    groq_model_id,
):
    monkeypatch.setattr(app_module, "LLM_PROVIDER", "groq")
    monkeypatch.setattr(app_module, "GROQ_API_KEY", groq_api_key)
    monkeypatch.setattr(app_module, "GROQ_MODEL_ID", groq_model_id)
    # Valid Hugging Face settings must not mask missing Groq settings.
    monkeypatch.setattr(app_module, "HF_TOKEN", "test-hf-token")
    monkeypatch.setattr(app_module, "HF_MODEL_ID", "test-hf-model")

    response = client.get("/ready")

    assert response.status_code == 503
    assert response.json()["error"] == "service_not_ready"


@pytest.mark.api
def test_chat_success_and_request_id(client,monkeypatch):
    monkeypatch.setattr(
        app_module,
        "answer_question",
        lambda video_reference, question, conversation_history: result(),
    )
    r=client.post("/chat",json={"video_id":VALID_VIDEO_ID,"question":"What happened?"})
    assert r.status_code==200
    assert r.json()["answer"]=="Test answer."
    assert (
        r.json()["observability"]["retrieval"]["final_stage"]
        == "initial_strict"
    )
    assert r.headers["X-Request-ID"]


@pytest.mark.api
def test_chat_invalid_video_reference(client):
    r=client.post("/chat",json={"video_id":"not-valid","question":"What happened?"})
    assert r.status_code==400
    assert r.json()["error"]=="invalid_video_reference"
    assert r.json()["request_id"]


@pytest.mark.api
def test_chat_missing_vector_store_is_sanitized(client,monkeypatch):
    def missing(**kwargs):
        raise FileNotFoundError("secret vector-store path")
    monkeypatch.setattr(app_module,"answer_question",missing)
    r=client.post("/chat",json={"video_id":VALID_VIDEO_ID,"question":"What happened?"})
    assert r.status_code==404
    assert r.json()["error"]=="video_not_indexed"
    assert "secret vector-store path" not in r.text
    assert "vector-store" not in r.json()["message"].lower()


@pytest.mark.api
def test_chat_value_error_contract(client,monkeypatch):
    monkeypatch.setattr(app_module,"answer_question",lambda **kwargs: (_ for _ in ()).throw(ValueError("secret")))
    r=client.post("/chat",json={"video_id":VALID_VIDEO_ID,"question":"What happened?"})
    assert r.status_code==400
    assert r.json()["error"]=="invalid_request"


@pytest.mark.api
def test_chat_runtime_error_contract(client,monkeypatch):
    monkeypatch.setattr(app_module,"answer_question",lambda **kwargs: (_ for _ in ()).throw(RuntimeError("secret upstream")))
    r=client.post("/chat",json={"video_id":VALID_VIDEO_ID,"question":"What happened?"})
    assert r.status_code==502
    assert r.json()["error"]=="ai_service_error"
    assert "secret upstream" not in r.text


@pytest.mark.api
def test_chat_unexpected_error_contract(client,monkeypatch):
    monkeypatch.setattr(app_module,"answer_question",lambda **kwargs: (_ for _ in ()).throw(Exception("secret internal")))
    r=client.post("/chat",json={"video_id":VALID_VIDEO_ID,"question":"What happened?"})
    assert r.status_code==500
    assert r.json()["error"]=="internal_server_error"
    assert "secret internal" not in r.text


@pytest.mark.api
def test_validation_contract(client):
    r=client.post("/chat",json={"video_id":VALID_VIDEO_ID})
    assert r.status_code==422
    assert r.json()["error"]=="validation_error"
    assert r.json()["request_id"]


@pytest.mark.api
def test_question_length_limit(client):
    r=client.post("/chat",json={"video_id":VALID_VIDEO_ID,"question":"x"*1001})
    assert r.status_code==422
    assert r.json()["error"]=="validation_error"


@pytest.mark.api
def test_cors_preflight(client):
    r=client.options("/chat",headers={
        "Origin":"https://www.youtube.com",
        "Access-Control-Request-Method":"POST",
    })
    assert r.status_code==200
    assert r.headers["access-control-allow-origin"]=="*"


@pytest.mark.api
def test_rate_limit_contract(client,monkeypatch):
    monkeypatch.setattr(
        app_module,
        "answer_question",
        lambda video_reference, question, conversation_history: result(),
    )
    app_module.limiter.enabled=True
    try:
        responses=[
            client.post("/chat",json={"video_id":VALID_VIDEO_ID,"question":"What happened?"})
            for _ in range(21)
        ]
        assert [r.status_code for r in responses[:20]]==[200]*20
        assert responses[20].status_code==429
        assert responses[20].json()["error"]=="rate_limit_exceeded"
        assert responses[20].json()["request_id"]
        assert responses[20].headers["retry-after"] == str(
            app_module._rate_limit_retry_after_seconds()
        )
        assert "x-ratelimit-limit" in {k.lower() for k in responses[0].headers}
    finally:
        app_module.limiter.enabled=False
        app_module.limiter.reset()


@pytest.mark.api
def test_prepare_index_endpoint_returns_ready_result(client, monkeypatch):
    calls = []

    def fake_prepare(video_id):
        calls.append(video_id)
        return SimpleNamespace(
            video_id=VALID_VIDEO_ID,
            state="ready",
            action="create",
            ready=True,
            job_id=None,
        )

    monkeypatch.setattr(app_module, "submit_index", fake_prepare)

    response = client.post(
        "/index",
        json={"video_id": f"https://www.youtube.com/watch?v={VALID_VIDEO_ID}"},
    )

    assert response.status_code == 200
    assert response.json() == {
        "video_id": VALID_VIDEO_ID,
        "state": "ready",
        "action": "create",
        "ready": True,
        "job_id": None,
    }
    assert calls == [VALID_VIDEO_ID]


@pytest.mark.api
def test_prepare_index_endpoint_passes_explicit_languages(client, monkeypatch):
    calls = []

    def fake_prepare(video_id, languages=None):
        calls.append((video_id, languages))
        return SimpleNamespace(
            video_id=video_id,
            state="queued",
            action="rebuild",
            ready=False,
            job_id="job-ar-1",
        )

    monkeypatch.setattr(app_module, "submit_index", fake_prepare)

    response = client.post(
        "/index",
        json={
            "video_id": VALID_VIDEO_ID,
            "languages": ["ar"],
        },
    )

    assert response.status_code == 202
    assert response.json()["action"] == "rebuild"
    assert calls == [(VALID_VIDEO_ID, ["ar"])]


@pytest.mark.api
def test_prepare_index_endpoint_returns_conflict_for_active_language_mismatch(client, monkeypatch):
    def fail_for_conflict(video_id, languages=None):
        raise app_module.IndexLanguageConflictError(
            "An index job is already active for this video with different transcript-language preferences."
        )

    monkeypatch.setattr(app_module, "submit_index", fail_for_conflict)

    response = client.post(
        "/index",
        json={
            "video_id": VALID_VIDEO_ID,
            "languages": ["ar"],
        },
    )

    assert response.status_code == 409
    assert response.json()["error"] == "index_language_conflict"


@pytest.mark.api
def test_prepare_index_endpoint_rejects_unsupported_language(client):
    response = client.post(
        "/index",
        json={
            "video_id": VALID_VIDEO_ID,
            "languages": ["fr"],
        },
    )

    assert response.status_code == 422


@pytest.mark.api
def test_prepare_index_endpoint_rejects_invalid_video_reference(client):
    response = client.post(
        "/index",
        json={"video_id": "not-valid"},
    )

    assert response.status_code == 400
    assert response.json()["error"] == "invalid_video_reference"
    assert response.json()["request_id"]


@pytest.mark.api
def test_index_submit_endpoint_sanitizes_failure(client, monkeypatch):
    def fail(video_id):
        raise RuntimeError("private transcript provider details")

    monkeypatch.setattr(app_module, "submit_index", fail)

    response = client.post(
        "/index",
        json={"video_id": VALID_VIDEO_ID},
    )

    assert response.status_code == 502
    assert response.json()["error"] == "index_queue_unavailable"
    # Queue submission failures are distinct from worker/index failures.
    assert "private transcript provider details" not in response.text


@pytest.mark.api
def test_index_status_endpoint_returns_state(client, monkeypatch):
    monkeypatch.setattr(
        app_module,
        "get_index_status",
        lambda video_id: SimpleNamespace(
            video_id=video_id,
            state="missing",
            action="create",
            ready=False,
            job_id=None,
        ),
    )

    response = client.get(f"/index/{VALID_VIDEO_ID}")

    assert response.status_code == 200
    assert response.json() == {
        "video_id": VALID_VIDEO_ID,
        "state": "missing",
        "action": "create",
        "ready": False,
        "video_metadata_available": False,
        "job_id": None,
    }


@pytest.mark.api
def test_index_status_endpoint_returns_actionable_failure_details(client, monkeypatch):
    monkeypatch.setattr(
        app_module,
        "get_index_status",
        lambda video_id: SimpleNamespace(
            video_id=video_id,
            state="failed",
            action="retry",
            ready=False,
            job_id="job-failed-1",
            error_code="TRANSCRIPTS_DISABLED",
            error_message="Captions are disabled for this video. Try a video with captions enabled.",
        ),
    )

    response = client.get(f"/index/{VALID_VIDEO_ID}")

    assert response.status_code == 200
    assert response.json() == {
        "video_id": VALID_VIDEO_ID,
        "state": "failed",
        "action": "retry",
        "ready": False,
        "video_metadata_available": False,
        "job_id": "job-failed-1",
        "error_code": "TRANSCRIPTS_DISABLED",
        "error_message": "Captions are disabled for this video. Try a video with captions enabled.",
    }


@pytest.mark.api
def test_index_status_endpoint_rejects_invalid_video_id(client):
    response = client.get("/index/not-valid")

    assert response.status_code == 400
    assert response.json()["error"] == "invalid_video_reference"


@pytest.mark.api
def test_index_prepare_validation_error_uses_api_contract(client):
    response = client.post("/index", json={})

    assert response.status_code == 422
    assert response.json()["error"] == "validation_error"
    assert response.json()["request_id"]



@pytest.mark.api
def test_index_endpoints_support_rate_limit_headers(client, monkeypatch):
    monkeypatch.setattr(
        app_module,
        "submit_index",
        lambda video_id: SimpleNamespace(
            video_id=video_id,
            state="ready",
            action="reuse",
            ready=True,
            job_id=None,
        ),
    )
    monkeypatch.setattr(
        app_module,
        "get_index_status",
        lambda video_id: SimpleNamespace(
            video_id=video_id,
            state="ready",
            action="reuse",
            ready=True,
            job_id=None,
        ),
    )

    app_module.limiter.enabled = True

    try:
        prepare_response = client.post(
            "/index",
            json={"video_id": VALID_VIDEO_ID},
        )
        status_response = client.get(
            f"/index/{VALID_VIDEO_ID}",
        )

        rate_limit_headers = {
            key.lower()
            for key in prepare_response.headers
        }

        assert prepare_response.status_code == 200
        assert status_response.status_code == 200
        assert "x-ratelimit-limit" in rate_limit_headers
        assert "x-ratelimit-limit" in {
            key.lower()
            for key in status_response.headers
        }
    finally:
        app_module.limiter.enabled = False
        app_module.limiter.reset()


@pytest.mark.api
def test_index_prepare_endpoint_returns_202_for_queued_job(client, monkeypatch):
    monkeypatch.setattr(
        app_module,
        "submit_index",
        lambda video_id: SimpleNamespace(
            video_id=video_id,
            state="queued",
            action="create",
            ready=False,
            job_id="job-queued-1",
        ),
    )

    response = client.post(
        "/index",
        json={"video_id": VALID_VIDEO_ID},
    )

    assert response.status_code == 202
    assert response.json() == {
        "video_id": VALID_VIDEO_ID,
        "state": "queued",
        "action": "create",
        "ready": False,
        "job_id": "job-queued-1",
    }


@pytest.mark.api
def test_chat_returns_409_when_index_is_building(client, monkeypatch):
    def index_not_ready(**kwargs):
        raise app_module.IndexNotReadyError(
            VALID_VIDEO_ID,
            "building",
            "job-building-1",
        )

    monkeypatch.setattr(
        app_module,
        "answer_question",
        index_not_ready,
    )

    response = client.post(
        "/chat",
        json={
            "video_id": VALID_VIDEO_ID,
            "question": "What happened?",
        },
    )

    assert response.status_code == 409
    assert response.json()["error"] == "index_not_ready"
    assert response.json()["state"] == "building"
    assert response.json()["job_id"] == "job-building-1"
    assert response.json()["request_id"]


@pytest.mark.api
def test_chat_forwards_bounded_conversation_history(client, monkeypatch):
    captured = {}

    def fake_answer_question(
        video_reference,
        question,
        conversation_history,
    ):
        captured["video_reference"] = video_reference
        captured["question"] = question
        captured["conversation_history"] = conversation_history
        return result()

    monkeypatch.setattr(
        app_module,
        "answer_question",
        fake_answer_question,
    )

    history = [
        {"role": "user", "content": "Why are people protesting?"},
        {"role": "assistant", "content": "They want election reforms."},
    ]

    response = client.post(
        "/chat",
        json={
            "video_id": VALID_VIDEO_ID,
            "question": "Who are they?",
            "conversation_history": history,
        },
    )

    assert response.status_code == 200
    assert captured["conversation_history"] == history


@pytest.mark.api
def test_chat_rejects_too_many_history_messages(client, monkeypatch):
    response = client.post(
        "/chat",
        json={
            "video_id": VALID_VIDEO_ID,
            "question": "Who are they?",
            "conversation_history": [
                {"role": "user", "content": str(index)}
                for index in range(7)
            ],
        },
    )

    assert response.status_code == 422
    assert response.json()["error"] == "validation_error"


@pytest.mark.api
def test_full_video_overview_is_accepted_as_a_durable_chat_job(
    client,
    monkeypatch,
):
    import Backend.app as app_module
    from types import SimpleNamespace

    accepted = SimpleNamespace(
        job_id="a" * 32,
        video_id=VALID_VIDEO_ID,
        status="queued",
    )

    class FakeChatJobStore:
        def enqueue(self, *, video_id, question, conversation_history):
            assert video_id == VALID_VIDEO_ID
            assert "entire video" in question.lower()
            assert conversation_history == []
            return accepted

    dispatched = []
    monkeypatch.setattr(
        app_module,
        "requires_async_chat_job",
        lambda _question, _history=None: True,
    )
    monkeypatch.setattr(app_module, "_CHAT_JOB_STORE", FakeChatJobStore())
    monkeypatch.setattr(app_module, "_dispatch_chat_job", dispatched.append)

    response = client.post(
        "/chat",
        json={
            "video_id": VALID_VIDEO_ID,
            "question": "Summarize the entire video chronologically.",
        },
    )

    assert response.status_code == 202
    assert response.json() == {
        "job_id": "a" * 32,
        "video_id": VALID_VIDEO_ID,
        "status": "queued",
        "poll_url": f"/chat/jobs/{'a' * 32}",
    }
    assert dispatched == ["a" * 32]


@pytest.mark.api
def test_chat_job_status_returns_persisted_result(client, monkeypatch):
    import Backend.app as app_module
    from types import SimpleNamespace

    result_payload = {
        "answer": "1. Beginning.\\n2. Ending.",
        "video_id": VALID_VIDEO_ID,
        "sources": [],
        "retrieved_chunks": 2,
        "source_segments": 2,
        "model": "test-model",
        "retrieval_method": "video_wide_overview",
        "retrieval_config": {},
        "observability": {},
    }
    monkeypatch.setattr(
        app_module,
        "_CHAT_JOB_STORE",
        SimpleNamespace(
            recover_expired=lambda: 0,
            get=lambda _job_id: SimpleNamespace(
                job_id="b" * 32,
                video_id=VALID_VIDEO_ID,
                status="completed",
                result=result_payload,
                error_code=None,
                error_message=None,
                retry_after_seconds=None,
            )
        ),
    )

    response = client.get(f"/chat/jobs/{'b' * 32}")

    assert response.status_code == 200
    assert response.json()["status"] == "completed"
    assert response.json()["result"]["answer"] == result_payload["answer"]


@pytest.mark.api
def test_chat_job_status_returns_404_for_unknown_job(client, monkeypatch):
    import Backend.app as app_module

    monkeypatch.setattr(
        app_module,
        "_CHAT_JOB_STORE",
        type(
            "EmptyStore",
            (),
            {
                "recover_expired": lambda self: 0,
                "get": lambda self, _job_id: None,
            },
        )(),
    )

    response = client.get(f"/chat/jobs/{'c' * 32}")

    assert response.status_code == 404
    assert response.json()["error"] == "chat_job_not_found"

@pytest.mark.unit
def test_rate_limit_retry_after_matches_configured_window():
    assert app_module._rate_limit_retry_after_seconds("20/minute") == 60
    assert app_module._rate_limit_retry_after_seconds("5/second") == 1
    assert app_module._rate_limit_retry_after_seconds("10/hour") == 3600
    assert app_module._rate_limit_retry_after_seconds("2/day") == 86400
    assert app_module._rate_limit_retry_after_seconds("custom-window") == 60

