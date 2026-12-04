"""
config.py

Central configuration for the YouTube RAG system.

This file contains configuration only.
Application logic belongs in the other modules.
"""

import math
import os
import re
from pathlib import Path

from dotenv import load_dotenv


# ============================================================
# PROJECT PATHS
# ============================================================

# config.py
#     ↓
# rag_system/
#     ↓ parents[0] = rag_system
#     ↓ parents[1] = Backend
#     ↓ parents[2] = project root

PROJECT_ROOT = Path(__file__).resolve().parents[2]


RAG_ROOT = Path(__file__).resolve().parent

# Capture an intentional process-level override before dotenv loads values
# from .env. An isolated namespace gets its own job database by default even
# when .env contains the historical default INDEX_JOB_DB_PATH.
_PROCESS_INDEX_JOB_DB_PATH = os.environ.get("INDEX_JOB_DB_PATH")


# ============================================================
# ENVIRONMENT
# ============================================================

ENV_FILE = PROJECT_ROOT / ".env"

load_dotenv(dotenv_path=ENV_FILE)


# Optional namespace for isolated index/embedding experiments. Empty preserves
# the historical production paths exactly. Restrict this to one safe path
# segment so a namespace cannot escape the experiments directory.
RAG_INDEX_NAMESPACE = os.getenv("RAG_INDEX_NAMESPACE", "").strip()
if RAG_INDEX_NAMESPACE and not re.fullmatch(
    r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", RAG_INDEX_NAMESPACE
):
    raise RuntimeError(
        "RAG_INDEX_NAMESPACE must be 1-64 characters containing only "
        "letters, digits, underscores, or hyphens, and start with a letter or digit."
    )

_DEFAULT_VECTOR_STORE_ROOT = RAG_ROOT / "vector_stores"
if RAG_INDEX_NAMESPACE:
    VECTOR_STORE_ROOT = (
        _DEFAULT_VECTOR_STORE_ROOT / "experiments" / RAG_INDEX_NAMESPACE
    )
else:
    VECTOR_STORE_ROOT = _DEFAULT_VECTOR_STORE_ROOT


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def _get_int(
    name: str,
    default: int,
) -> int:

    value = os.getenv(name)

    if value is None:
        return default

    try:
        return int(value)

    except ValueError as error:

        raise RuntimeError(
            f"Environment variable '{name}' must be an integer."
        ) from error


def _get_float(
    name: str,
    default: float,
) -> float:

    value = os.getenv(name)

    if value is None:
        return default

    try:
        return float(value)

    except ValueError as error:

        raise RuntimeError(
            f"Environment variable '{name}' must be a number."
        ) from error


def _get_bool(
    name: str,
    default: bool,
) -> bool:
    """Read a boolean environment variable."""

    value = os.getenv(name)

    if value is None:
        return default

    normalized = value.strip().lower()

    if normalized in {"1", "true", "yes", "on"}:
        return True

    if normalized in {"0", "false", "no", "off"}:
        return False

    raise RuntimeError(
        f"Environment variable '{name}' must be a boolean."
    )


def _get_list(
    name: str,
    default: list[str],
) -> list[str]:
    """
    Read a comma-separated environment variable
    and return a cleaned list of values.
    """

    value = os.getenv(name)

    if value is None or not value.strip():
        return default.copy()

    return [
        item.strip()
        for item in value.split(",")
        if item.strip()
    ]

# ============================================================
# INDEX JOB COORDINATION
# ============================================================

_default_index_job_db_path = (
    RAG_ROOT / f"index_jobs_{RAG_INDEX_NAMESPACE}.sqlite3"
    if RAG_INDEX_NAMESPACE
    else RAG_ROOT / "index_jobs.sqlite3"
)

# With a namespace, prefer its dedicated database over a legacy/default value
# loaded from .env. An explicitly exported process-level override remains honored.
if RAG_INDEX_NAMESPACE and _PROCESS_INDEX_JOB_DB_PATH is None:
    INDEX_JOB_DB_PATH = _default_index_job_db_path
else:
    INDEX_JOB_DB_PATH = Path(
        os.getenv(
            "INDEX_JOB_DB_PATH",
            str(_default_index_job_db_path),
        )
    ).expanduser()

if not INDEX_JOB_DB_PATH.is_absolute():
    INDEX_JOB_DB_PATH = PROJECT_ROOT / INDEX_JOB_DB_PATH

# Whole-video chat jobs are product-level state, not experiment state. Keep
# their database stable when RAG_INDEX_NAMESPACE changes between index tests.
CHAT_JOB_DB_PATH = Path(
    os.getenv(
        "CHAT_JOB_DB_PATH",
        str(RAG_ROOT / "index_jobs.sqlite3"),
    )
).expanduser()
if not CHAT_JOB_DB_PATH.is_absolute():
    CHAT_JOB_DB_PATH = PROJECT_ROOT / CHAT_JOB_DB_PATH

# Shared SQLite state for provider organization-level token pacing.
# Deliberately independent of RAG_INDEX_NAMESPACE so separate index experiments
# cannot each assume a fresh copy of the same Groq organization quota.
PROVIDER_QUOTA_DB_PATH = Path(
    os.getenv(
        "GROQ_QUOTA_DB_PATH",
        str(PROJECT_ROOT / "data" / "groq_token_quota.sqlite3"),
    )
).expanduser()
if not PROVIDER_QUOTA_DB_PATH.is_absolute():
    PROVIDER_QUOTA_DB_PATH = PROJECT_ROOT / PROVIDER_QUOTA_DB_PATH

CHAT_JOB_LEASE_SECONDS = _get_int(
    "CHAT_JOB_LEASE_SECONDS",
    180,
)

CHAT_JOB_MAX_PROVIDER_WAIT_SECONDS = _get_int(
    "CHAT_JOB_MAX_PROVIDER_WAIT_SECONDS",
    3600,
)

INDEX_JOB_WORKERS = _get_int(
    "INDEX_JOB_WORKERS",
    2,
)

INDEX_JOB_LEASE_SECONDS = _get_int(
    "INDEX_JOB_LEASE_SECONDS",
    1800,
)


# ============================================================
# APPLICATION
# ============================================================

APP_ENV = os.getenv(
    "APP_ENV",
    "development",
).strip().lower()


if APP_ENV not in {
    "development",
    "production",
    "test",
}:

    raise RuntimeError(
        "APP_ENV must be one of: "
        "development, production, test."
    )


CORS_ALLOW_ORIGINS = _get_list(
    "CORS_ALLOW_ORIGINS",
    ["*"] if APP_ENV == "development" else [],
)


if "*" in CORS_ALLOW_ORIGINS and len(
    CORS_ALLOW_ORIGINS
) > 1:

    raise RuntimeError(
        "CORS_ALLOW_ORIGINS cannot combine "
        "'*' with explicit origins."
    )


if (
    APP_ENV == "production"
    and not CORS_ALLOW_ORIGINS
):

    raise RuntimeError(
        "CORS_ALLOW_ORIGINS must be configured "
        "when APP_ENV=production."
    )

# ============================================================
# NETWORK / HOST HARDENING
# ============================================================

MAX_REQUEST_BODY_BYTES = _get_int(
    "MAX_REQUEST_BODY_BYTES",
    16384,
)

TRUSTED_HOSTS = _get_list(
    "TRUSTED_HOSTS",
    (
        ["testserver", "127.0.0.1", "localhost"]
        if APP_ENV == "test"
        else ["127.0.0.1", "localhost"]
    ),
)

if APP_ENV == "production" and not TRUSTED_HOSTS:
    raise RuntimeError(
        "TRUSTED_HOSTS must be configured when APP_ENV=production."
    )


# ============================================================
# RATE LIMITING
# ============================================================

RATE_LIMIT = os.getenv(
    "RATELIMIT_LIMIT",
    "20/minute",
).strip()


RATE_LIMIT_STORAGE_URI = os.getenv(
    "RATELIMIT_STORAGE_URI",
    "memory://",
).strip()


if not RATE_LIMIT:

    raise RuntimeError(
        "RATELIMIT_LIMIT cannot be empty."
    )


if not RATE_LIMIT_STORAGE_URI:

    raise RuntimeError(
        "RATELIMIT_STORAGE_URI cannot be empty."
    )


if (
    APP_ENV == "production"
    and RATE_LIMIT_STORAGE_URI == "memory://"
):

    raise RuntimeError(
        "Production rate limiting requires "
        "shared storage. Configure "
        "RATELIMIT_STORAGE_URI for Redis "
        "or another shared backend."
    )



# ============================================================
# YOUTUBE / INDEXING
# ============================================================

# Preferred transcript language order: English first, then Hindi, Urdu, and Arabic.
# Add more language codes here when expanding supported transcript languages.
PREFERRED_LANGUAGES = ["en", "hi", "ur", "ar"]

CHUNK_SIZE = _get_int(
    "RAG_CHUNK_SIZE",
    1000,
)

CHUNK_OVERLAP = _get_int(
    "RAG_CHUNK_OVERLAP",
    200,
)


# ============================================================
# EMBEDDINGS
# ============================================================

EMBEDDING_MODEL = os.getenv(
    "HF_EMBEDDING_MODEL",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
)


# ============================================================
# RETRIEVAL
# ============================================================

TOP_K = _get_int(
    "RAG_TOP_K",
    4,
)

MMR_FETCH_K = _get_int(
    "RAG_MMR_FETCH_K",
    10,
)

MMR_LAMBDA = _get_float(
    "RAG_MMR_LAMBDA",
    0.7,
)

# Reciprocal Rank Fusion constant used to combine semantic and lexical
# rankings without comparing their incompatible score scales.
RRF_K = _get_int(
    "RAG_RRF_K",
    60,
)

# Slightly emphasize lexical rank for evidence-dense questions, where exact
# transcript terminology can be missed by semantic retrieval. A value of 1.0
# restores equal semantic/lexical contributions.
DENSE_LEXICAL_RRF_WEIGHT = _get_float(
    "RAG_DENSE_LEXICAL_RRF_WEIGHT",
    1.25,
)

MAX_DISTANCE = _get_float(
    "RAG_MAX_DISTANCE",
    1.30,
)

# Recovery retrieval is intentionally more permissive than normal retrieval.
# It is only used after strict retrieval and query reformulation fail.
RECOVERY_MAX_DISTANCE = _get_float(
    "RAG_RECOVERY_MAX_DISTANCE",
    1.60,
)

RECOVERY_TOP_K = _get_int(
    "RAG_RECOVERY_TOP_K",
    6,
)

RECOVERY_FETCH_K = _get_int(
    "RAG_RECOVERY_FETCH_K",
    18,
)


# Optional context expansion around strong retrieval hits.
# A window of 1 adds at most one chronological neighbor on each side.
CONTEXT_EXPANSION_CHUNKS = _get_int(
    "RAG_CONTEXT_EXPANSION_CHUNKS",
    1,
)

# Hard upper bound for the final retrieved context before generation.
CONTEXT_MAX_CHUNKS = _get_int(
    "RAG_CONTEXT_MAX_CHUNKS",
    12,
)

# Character ceiling for the final prompt's transcript context. This is a
# generation-only guard for providers with strict request/TPM budgets; it does
# not alter retrieval candidates or the source metadata returned to the client.
RAG_GENERATION_CONTEXT_MAX_CHARS = _get_int(
    "RAG_GENERATION_CONTEXT_MAX_CHARS",
    8000,
)


# Evidence-dense questions need more semantic and downstream capacity because
# one answer can require multiple transcript regions.
DENSE_SEMANTIC_K = _get_int(
    "RAG_DENSE_SEMANTIC_K",
    24,
)

DENSE_SEMANTIC_FETCH_K = _get_int(
    "RAG_DENSE_SEMANTIC_FETCH_K",
    32,
)

DENSE_ANCHOR_LIMIT = _get_int(
    "RAG_DENSE_ANCHOR_LIMIT",
    12,
)

# Minimum transcript chunk-id separation used by the dense-question
# diversity pass. A smaller gap allows nearby complementary evidence to
# survive anchor selection while the final context cap remains bounded.
DENSE_ANCHOR_MIN_CHUNK_GAP = _get_int(
    "RAG_DENSE_ANCHOR_MIN_CHUNK_GAP",
    2,
)

DENSE_CONTEXT_MAX_CHUNKS = _get_int(
    "RAG_DENSE_CONTEXT_MAX_CHUNKS",
    16,
)

# Facet support must be strong enough to rescue evidence found by a focused
# query variant when global fusion dilutes that evidence across unrelated
# variants. This is a rank bonus, not a hard facet quota. A value of 0 disables it.
DENSE_FACET_RERANK_WEIGHT = _get_float(
    "RAG_DENSE_FACET_RERANK_WEIGHT",
    0.5,
)


# Cross-Encoder reranking is applied after semantic/lexical candidate
# generation and before final anchor selection. It only reorders existing
# candidates; it never expands the candidate set or bypasses evidence gates.
RAG_RERANK_ENABLED = _get_bool(
    "RAG_RERANK_ENABLED",
    False,
)

# Citation selection follows the chunks that actually survived generation-context
# budgeting. Phase 10.10's live answer/source audit showed that anchor-only links
# omit a required context-expanded evidence chunk; the expanded policy now defaults
# on. Set the flag to false only for controlled comparisons or rollback.
RAG_CITATION_INCLUDE_CONTEXT_NEIGHBORS = _get_bool(
    "RAG_CITATION_INCLUDE_CONTEXT_NEIGHBORS",
    True,
)

RAG_RERANK_MODEL = os.getenv(
    "RAG_RERANK_MODEL",
    "cross-encoder/ms-marco-MiniLM-L6-v2",
).strip()

RAG_RERANK_CANDIDATE_K = _get_int(
    "RAG_RERANK_CANDIDATE_K",
    24,
)

RAG_RERANK_BATCH_SIZE = _get_int(
    "RAG_RERANK_BATCH_SIZE",
    16,
)

RAG_RERANK_MAX_LENGTH = _get_int(
    "RAG_RERANK_MAX_LENGTH",
    512,
)


# ============================================================
# SOURCE SEGMENTATION
# ============================================================

# Retrieval chunks can overlap because chunk_overlap is used
# during indexing. For UI/source display, overlapping chunks
# are merged into one chronological evidence segment.

SOURCE_MERGE_GAP_SECONDS = _get_float(
    "RAG_SOURCE_MERGE_GAP_SECONDS",
    0.0,
)

# Validation
if SOURCE_MERGE_GAP_SECONDS < 0:

    raise RuntimeError(
        "RAG_SOURCE_MERGE_GAP_SECONDS cannot be negative."
    )

# ============================================================
# LLM PROVIDER
# ============================================================

LLM_PROVIDER = os.getenv(
    "LLM_PROVIDER",
    "huggingface",
).strip().lower()

SUPPORTED_LLM_PROVIDERS = {
    "huggingface",
    "groq",
}

if LLM_PROVIDER not in SUPPORTED_LLM_PROVIDERS:

    raise RuntimeError(
        "LLM_PROVIDER must be one of: "
        "huggingface, groq."
    )


# ============================================================
# GROQ GENERATION
# ============================================================

GROQ_API_KEY = os.getenv(
    "GROQ_API_KEY",
)

GROQ_MODEL_ID = os.getenv(
    "GROQ_MODEL_ID",
    "openai/gpt-oss-20b",
)

# Conservative default for free-tier token budgets; callers can raise this
# explicitly in .env when their model and quota support larger outputs.
GROQ_MAX_TOKENS = _get_int(
    "GROQ_MAX_TOKENS",
    800,
)

# Evidence assessment is a separate structured task. GPT-OSS reasoning tokens
# count toward max_completion_tokens, so it needs a larger bounded allowance
# than normal user-facing generation to finish all requested claim assessments.
GROQ_ASSESSMENT_MAX_COMPLETION_TOKENS = _get_int(
    "GROQ_ASSESSMENT_MAX_COMPLETION_TOKENS",
    900,
)

# Overview prompts and assessment payloads have separate, bounded output budgets.
# Keeping reserved output small matters on Groq Free because completion ceilings
# contribute to the per-minute token allowance.
GROQ_OVERVIEW_MAX_COMPLETION_TOKENS = _get_int(
    "GROQ_OVERVIEW_MAX_COMPLETION_TOKENS",
    900,
)

# Groq Free currently publishes 8K TPM for GPT-OSS 20B. Response headers
# override this default at runtime; the environment value supports other
# models or organization-specific limits.
GROQ_TPM_LIMIT = _get_int(
    "GROQ_TPM_LIMIT",
    8000,
)
GROQ_TPM_SAFETY_FACTOR = _get_float(
    "GROQ_TPM_SAFETY_FACTOR",
    0.90,
)

GROQ_TEMPERATURE = _get_float(
    "GROQ_TEMPERATURE",
    0.1,
)

GROQ_REASONING_EFFORT = os.getenv(
    "GROQ_REASONING_EFFORT",
    "low",
).strip().lower()

if GROQ_REASONING_EFFORT not in {
    "low",
    "medium",
    "high",
}:

    raise RuntimeError(
        "GROQ_REASONING_EFFORT must be one of: "
        "low, medium, high for openai/gpt-oss-20b."
    )

GROQ_MAX_RETRIES = _get_int(
    "GROQ_MAX_RETRIES",
    2,
)

GROQ_RETRY_DELAY_SECONDS = _get_float(
    "GROQ_RETRY_DELAY_SECONDS",
    1.0,
)

if GROQ_MAX_RETRIES < 0:

    raise RuntimeError(
        "GROQ_MAX_RETRIES cannot be negative."
    )

if GROQ_RETRY_DELAY_SECONDS < 0:

    raise RuntimeError(
        "GROQ_RETRY_DELAY_SECONDS cannot be negative."
    )

if GROQ_TPM_LIMIT <= 0:
    raise RuntimeError("GROQ_TPM_LIMIT must be greater than 0.")

if not 0.1 <= GROQ_TPM_SAFETY_FACTOR <= 1.0:
    raise RuntimeError("GROQ_TPM_SAFETY_FACTOR must be between 0.1 and 1.0.")

if GROQ_OVERVIEW_MAX_COMPLETION_TOKENS <= 0:
    raise RuntimeError("GROQ_OVERVIEW_MAX_COMPLETION_TOKENS must be greater than 0.")

if CHAT_JOB_LEASE_SECONDS < 60:
    raise RuntimeError("CHAT_JOB_LEASE_SECONDS must be at least 60.")

if CHAT_JOB_MAX_PROVIDER_WAIT_SECONDS < 60:
    raise RuntimeError("CHAT_JOB_MAX_PROVIDER_WAIT_SECONDS must be at least 60.")

if GROQ_MAX_TOKENS <= 0:

    raise RuntimeError(
        "GROQ_MAX_TOKENS must be greater than 0."
    )

if GROQ_ASSESSMENT_MAX_COMPLETION_TOKENS <= 0:

    raise RuntimeError(
        "GROQ_ASSESSMENT_MAX_COMPLETION_TOKENS must be greater than 0."
    )

if not 0.0 <= GROQ_TEMPERATURE <= 2.0:

    raise RuntimeError(
        "GROQ_TEMPERATURE must be between 0.0 and 2.0."
    )

if (
    LLM_PROVIDER == "groq"
    and not GROQ_API_KEY
):

    raise RuntimeError(
        "GROQ_API_KEY must be configured "
        "when LLM_PROVIDER=groq."
    )


# ============================================================
# HUGGING FACE GENERATION
# ============================================================

HF_TOKEN = os.getenv(
    "HF_TOKEN",
)

HF_MODEL_ID = os.getenv(
    "HF_MODEL_ID",
    "openai/gpt-oss-20b",
)

HF_PROVIDER = os.getenv(
    "HF_PROVIDER",
    "auto",
)

HF_MAX_TOKENS = _get_int(
    "HF_MAX_TOKENS",
    800,
)

HF_TEMPERATURE = _get_float(
    "HF_TEMPERATURE",
    0.1,
)

HF_REASONING_EFFORT = os.getenv(
    "HF_REASONING_EFFORT",
    "low",
).strip().lower()

if HF_REASONING_EFFORT not in {
    "none",
    "minimal",
    "low",
    "medium",
    "high",
    "xhigh",
}:
    raise RuntimeError(
        "HF_REASONING_EFFORT must be one of: "
        "none, minimal, low, medium, high, xhigh."
    )

HF_MAX_RETRIES = _get_int(
    "HF_MAX_RETRIES",
    2,
)

HF_RETRY_DELAY_SECONDS = _get_float(
    "HF_RETRY_DELAY_SECONDS",
    1.0,
)

if HF_MAX_RETRIES < 0:

    raise RuntimeError(
        "HF_MAX_RETRIES cannot be negative."
    )


if HF_RETRY_DELAY_SECONDS < 0:

    raise RuntimeError(
        "HF_RETRY_DELAY_SECONDS cannot be negative."
    )


# ============================================================
# VALIDATION
# ============================================================\n\nif MAX_REQUEST_BODY_BYTES <= 0:
    raise RuntimeError(
        "MAX_REQUEST_BODY_BYTES must be greater than 0."
    )




if INDEX_JOB_WORKERS <= 0:

    raise RuntimeError(
        "INDEX_JOB_WORKERS must be greater than 0."
    )


if INDEX_JOB_LEASE_SECONDS < 30:

    raise RuntimeError(
        "INDEX_JOB_LEASE_SECONDS must be at least 30 seconds."
    )

if CHUNK_SIZE <= 0:

    raise RuntimeError(
        "RAG_CHUNK_SIZE must be greater than 0."
    )


if CHUNK_OVERLAP < 0:

    raise RuntimeError(
        "RAG_CHUNK_OVERLAP cannot be negative."
    )


if CHUNK_OVERLAP >= CHUNK_SIZE:

    raise RuntimeError(
        "RAG_CHUNK_OVERLAP must be smaller than RAG_CHUNK_SIZE."
    )


if TOP_K <= 0:

    raise RuntimeError(
        "RAG_TOP_K must be greater than 0."
    )


if MMR_FETCH_K <= 0:

    raise RuntimeError(
        "RAG_MMR_FETCH_K must be greater than 0."
    )


if TOP_K > MMR_FETCH_K:

    raise RuntimeError(
        "RAG_TOP_K cannot be greater than RAG_MMR_FETCH_K."
    )


if not 0.0 <= MMR_LAMBDA <= 1.0:

    raise RuntimeError(
        "RAG_MMR_LAMBDA must be between 0.0 and 1.0."
    )


if RRF_K <= 0:
    raise RuntimeError(
        "RAG_RRF_K must be greater than 0."
    )

if (
    not math.isfinite(DENSE_LEXICAL_RRF_WEIGHT)
    or DENSE_LEXICAL_RRF_WEIGHT <= 0
):
    raise RuntimeError(
        "RAG_DENSE_LEXICAL_RRF_WEIGHT must be finite and greater than 0."
    )


if MAX_DISTANCE < 0:

    raise RuntimeError(
        "RAG_MAX_DISTANCE cannot be negative."
    )

if RECOVERY_MAX_DISTANCE < MAX_DISTANCE:

    raise RuntimeError(
        "RAG_RECOVERY_MAX_DISTANCE cannot be smaller than RAG_MAX_DISTANCE."
    )

if RECOVERY_TOP_K <= 0:

    raise RuntimeError(
        "RAG_RECOVERY_TOP_K must be greater than 0."
    )

if RECOVERY_FETCH_K <= 0:

    raise RuntimeError(
        "RAG_RECOVERY_FETCH_K must be greater than 0."
    )

if RECOVERY_TOP_K > RECOVERY_FETCH_K:

    raise RuntimeError(
        "RAG_RECOVERY_TOP_K cannot be greater than RAG_RECOVERY_FETCH_K."
    )


if DENSE_FACET_RERANK_WEIGHT < 0:

    raise RuntimeError(
        "RAG_DENSE_FACET_RERANK_WEIGHT cannot be negative."
    )


if not RAG_RERANK_MODEL:

    raise RuntimeError(
        "RAG_RERANK_MODEL cannot be empty."
    )


if RAG_RERANK_CANDIDATE_K <= 0:

    raise RuntimeError(
        "RAG_RERANK_CANDIDATE_K must be greater than 0."
    )


if RAG_RERANK_BATCH_SIZE <= 0:

    raise RuntimeError(
        "RAG_RERANK_BATCH_SIZE must be greater than 0."
    )


if RAG_RERANK_MAX_LENGTH <= 0:

    raise RuntimeError(
        "RAG_RERANK_MAX_LENGTH must be greater than 0."
    )


if DENSE_ANCHOR_LIMIT <= 0:

    raise RuntimeError(
        "RAG_DENSE_ANCHOR_LIMIT must be greater than 0."
    )


if DENSE_ANCHOR_MIN_CHUNK_GAP < 0:

    raise RuntimeError(
        "RAG_DENSE_ANCHOR_MIN_CHUNK_GAP cannot be negative."
    )


if CONTEXT_EXPANSION_CHUNKS < 0:

    raise RuntimeError(
        "RAG_CONTEXT_EXPANSION_CHUNKS cannot be negative."
    )


if CONTEXT_MAX_CHUNKS <= 0:

    raise RuntimeError(
        "RAG_CONTEXT_MAX_CHUNKS must be greater than 0."
    )


if RAG_GENERATION_CONTEXT_MAX_CHARS <= 0:

    raise RuntimeError(
        "RAG_GENERATION_CONTEXT_MAX_CHARS must be greater than 0."
    )


if HF_MAX_TOKENS <= 0:

    raise RuntimeError(
        "HF_MAX_TOKENS must be greater than 0."
    )


if HF_TEMPERATURE < 0:

    raise RuntimeError(
        "HF_TEMPERATURE cannot be negative."
    )