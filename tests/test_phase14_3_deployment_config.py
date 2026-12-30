"""Static safety checks for the local single-host container profile."""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_local_compose_publishes_unauthenticated_api_on_loopback_only():
    compose = (PROJECT_ROOT / "compose.yaml").read_text(encoding="utf-8")
    assert '"127.0.0.1:8000:8000"' in compose
    assert '"8000:8000"' not in compose
    assert "APP_ENV: development" in compose
    assert "env_file:" in compose


def test_local_compose_persists_each_application_state_class():
    compose = (PROJECT_ROOT / "compose.yaml").read_text(encoding="utf-8")
    assert "app_state:/var/lib/youtube-chat" in compose
    assert "vector_stores:/app/Backend/rag_system/vector_stores" in compose
    assert "browser_transcripts:/app/data/browser_transcripts" in compose
    assert "INDEX_JOB_DB_PATH: /var/lib/youtube-chat/index_jobs.sqlite3" in compose
    assert "CHAT_JOB_DB_PATH: /var/lib/youtube-chat/index_jobs.sqlite3" in compose
    assert "GROQ_QUOTA_DB_PATH: /var/lib/youtube-chat/groq_token_quota.sqlite3" in compose
    assert "RAG_FEEDBACK_DB_PATH: /var/lib/youtube-chat/feedback.sqlite3" in compose


def test_docker_build_context_is_allowlisted_and_excludes_runtime_data():
    dockerignore = (PROJECT_ROOT / ".dockerignore").read_text(encoding="utf-8")
    lines = {line.strip() for line in dockerignore.splitlines() if line.strip()}
    assert "*" in lines
    assert "!requirements.txt" in lines
    assert "!Backend/" in lines
    assert "!Backend/**" in lines
    assert "Backend/rag_system/vector_stores/" in lines
    assert "Backend/rag_system/*.sqlite3" in lines
    assert "Backend/rag_system/*.sqlite3-*" in lines
    assert not any(
        line.startswith("!")
        and line not in {"!requirements.txt", "!Backend/", "!Backend/**"}
        for line in lines
    )
