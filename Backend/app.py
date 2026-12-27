"""
app.py

FastAPI entry point for the YouTube Video ChatSystem.

Flow:

Chrome Extension
        ↓
POST /chat
        ↓
FastAPI
        ↓
RAG chain
        ↓
MMR retrieval
        ↓
Prompt
        ↓
Hugging Face
        ↓
Answer + Sources
"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
import logging
import socket
import threading
import time
import uuid

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware
from pydantic import BaseModel, Field
from typing import Any, Literal

from Backend.rag_system.chain import (
    ProviderRateLimitError,
    answer_question,
    requires_async_chat_job,
)
from Backend.rag_system.chat_jobs import (
    COMPLETED as CHAT_JOB_COMPLETED,
    FAILED as CHAT_JOB_FAILED,
    ChatJob,
    ChatJobStore,
)
from Backend.rag_system.retrieval import extract_video_id
from Backend.rag_system.browser_transcripts import BrowserTranscriptSubmission
from Backend.rag_system.video_metadata import get_index_video_metadata
from Backend.rag_system.feedback import (
    FeedbackReceipt,
    FeedbackStore,
    FeedbackSubmission,
)
from Backend.rag_system.index_service import (
    IndexLanguageConflictError,
    IndexNotReadyError,
    get_index_status,
    recover_index_jobs,
    shutdown_index_workers,
    submit_index,
    submit_browser_transcript,
)

from Backend.rag_system.config import (
    CORS_ALLOW_ORIGINS,
    CHAT_JOB_DB_PATH,
    CHAT_JOB_LEASE_SECONDS,
    CHAT_JOB_MAX_PROVIDER_WAIT_SECONDS,
    GROQ_API_KEY,
    GROQ_MAX_RETRIES,
    GROQ_MAX_TOKENS,
    GROQ_MODEL_ID,
    GROQ_REASONING_EFFORT,
    HF_MAX_RETRIES,
    HF_MAX_TOKENS,
    HF_MODEL_ID,
    HF_REASONING_EFFORT,
    HF_TOKEN,
    LLM_PROVIDER,
    RATE_LIMIT,
    RATE_LIMIT_STORAGE_URI,
    MAX_REQUEST_BODY_BYTES,
    TRUSTED_HOSTS,
)

from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

# Browser caption uploads have a separate bounded request-size allowance.
MAX_BROWSER_TRANSCRIPT_BODY_BYTES = 16 * 1024 * 1024

# ============================================================
# LOGGING
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format=(
        "%(asctime)s | "
        "%(levelname)s | "
        "%(name)s | "
        "%(message)s"
    ),
)

logger = logging.getLogger(
    __name__
)


# ============================================================
# APPLICATION LIFECYCLE
# ============================================================

@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Report the effective, non-secret model configuration at each startup.
    # This makes environment overrides visible without exposing credentials.
    if LLM_PROVIDER == "groq":
        logger.info(
            "LLM runtime configuration provider=%s model=%s "
            "max_completion_tokens=%s max_retries=%s reasoning_effort=%s",
            LLM_PROVIDER,
            GROQ_MODEL_ID,
            GROQ_MAX_TOKENS,
            GROQ_MAX_RETRIES,
            GROQ_REASONING_EFFORT,
        )
    else:
        logger.info(
            "LLM runtime configuration provider=%s model=%s "
            "max_tokens=%s max_retries=%s reasoning_effort=%s",
            LLM_PROVIDER,
            HF_MODEL_ID,
            HF_MAX_TOKENS,
            HF_MAX_RETRIES,
            HF_REASONING_EFFORT,
        )

    recover_index_jobs()
    recover_chat_jobs()
    try:
        yield
    finally:
        shutdown_chat_workers()
        shutdown_index_workers()


# ============================================================
# APPLICATION
# ============================================================

app = FastAPI(

    title="YouTube Video AI Chat",

    description=(
        "RAG-powered backend for chatting "
        "with YouTube videos."
    ),

    version="1.0.0",
    lifespan=lifespan,
)

# ============================================================
# RATE LIMITING
# ============================================================

limiter = Limiter(
    key_func=get_remote_address,
    storage_uri=RATE_LIMIT_STORAGE_URI,
    headers_enabled=True,
)

app.state.limiter = limiter

feedback_store = FeedbackStore()

# Whole-video summaries may wait through several Groq token windows. Keep
# their lifecycle outside the synchronous /chat request and serialize these
# jobs so they do not compete with each other for the Free-plan TPM allowance.
_CHAT_JOB_STORE = ChatJobStore(
    CHAT_JOB_DB_PATH,
    lease_seconds=CHAT_JOB_LEASE_SECONDS,
)
_CHAT_JOB_EXECUTOR: ThreadPoolExecutor | None = None
_CHAT_JOB_EXECUTOR_LOCK = threading.Lock()
_DISPATCHED_CHAT_JOBS: set[str] = set()
_DISPATCHED_CHAT_JOBS_LOCK = threading.Lock()
_CHAT_JOB_WORKER_ID = (
    f"{socket.gethostname()}:{uuid.uuid4().hex[:12]}"
)


def _get_chat_job_executor() -> ThreadPoolExecutor:
    global _CHAT_JOB_EXECUTOR
    with _CHAT_JOB_EXECUTOR_LOCK:
        if _CHAT_JOB_EXECUTOR is None:
            _CHAT_JOB_EXECUTOR = ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix="whole-video-chat",
            )
        return _CHAT_JOB_EXECUTOR


def _dispatch_chat_job(job_id: str) -> None:
    with _DISPATCHED_CHAT_JOBS_LOCK:
        if job_id in _DISPATCHED_CHAT_JOBS:
            return
        _DISPATCHED_CHAT_JOBS.add(job_id)
    try:
        _get_chat_job_executor().submit(_run_chat_job, job_id)
    except Exception:
        with _DISPATCHED_CHAT_JOBS_LOCK:
            _DISPATCHED_CHAT_JOBS.discard(job_id)
        logger.exception("Could not dispatch whole-video chat job job_id=%s", job_id)
        raise


def _dispatch_available_chat_jobs() -> None:
    for job in _CHAT_JOB_STORE.list_queued(limit=32):
        _dispatch_chat_job(job.job_id)


def _on_chat_job_finished(job_id: str) -> None:
    with _DISPATCHED_CHAT_JOBS_LOCK:
        _DISPATCHED_CHAT_JOBS.discard(job_id)
    try:
        _dispatch_available_chat_jobs()
    except Exception:
        logger.exception("Could not dispatch queued whole-video chat jobs.")


def _run_chat_job(job_id: str) -> None:
    job = _CHAT_JOB_STORE.claim(job_id, worker_id=_CHAT_JOB_WORKER_ID)
    if job is None:
        _on_chat_job_finished(job_id)
        return

    heartbeat_stop = threading.Event()

    def heartbeat() -> None:
        while not heartbeat_stop.wait(30.0):
            try:
                if not _CHAT_JOB_STORE.renew_lease(
                    job.job_id,
                    worker_id=_CHAT_JOB_WORKER_ID,
                ):
                    logger.warning(
                        "Whole-video chat job lease was lost job_id=%s",
                        job.job_id,
                    )
                    return
            except Exception:
                logger.exception(
                    "Whole-video chat job heartbeat failed job_id=%s",
                    job.job_id,
                )
                return

    heartbeat_thread = threading.Thread(
        target=heartbeat,
        name=f"chat-job-heartbeat-{job.job_id[:8]}",
        daemon=True,
    )
    heartbeat_thread.start()
    try:
        result = answer_question(
            video_reference=job.video_id,
            question=job.question,
            conversation_history=job.conversation_history,
            max_retry_wait_seconds=CHAT_JOB_MAX_PROVIDER_WAIT_SECONDS,
        )
        if not _CHAT_JOB_STORE.complete(
            job.job_id,
            worker_id=_CHAT_JOB_WORKER_ID,
            result=result,
        ):
            logger.warning(
                "Whole-video chat result was not persisted because its lease changed "
                "job_id=%s",
                job.job_id,
            )
        else:
            logger.info(
                "Whole-video chat job completed job_id=%s video_id=%s "
                "elapsed_seconds=%.2f",
                job.job_id,
                job.video_id,
                time.time() - job.created_at,
            )
    except ProviderRateLimitError as error:
        retry_after = error.retry_after_seconds
        _CHAT_JOB_STORE.fail(
            job.job_id,
            worker_id=_CHAT_JOB_WORKER_ID,
            error_code="ai_provider_rate_limited",
            error_message=(
                "The provider quota window could not be reached within the "
                "configured job wait budget. Submit the summary again to retry."
            ),
            retry_after_seconds=(
                int(retry_after + 0.999)
                if isinstance(retry_after, (int, float))
                else None
            ),
        )
        logger.warning(
            "Whole-video chat job exhausted provider wait budget job_id=%s "
            "retry_after_seconds=%s",
            job.job_id,
            retry_after,
        )
    except RuntimeError as error:
        if "daily token quota" in str(error).casefold():
            _CHAT_JOB_STORE.fail(
                job.job_id,
                worker_id=_CHAT_JOB_WORKER_ID,
                error_code="ai_provider_daily_quota_exhausted",
                error_message=(
                    "The Groq Free-plan daily token quota is exhausted. "
                    "The summary was not completed; retry after the daily quota resets."
                ),
            )
            logger.warning(
                "Whole-video chat job stopped by daily provider quota job_id=%s "
                "video_id=%s",
                job.job_id,
                job.video_id,
            )
        else:
            _CHAT_JOB_STORE.fail(
                job.job_id,
                worker_id=_CHAT_JOB_WORKER_ID,
                error_code="chat_job_failed",
                error_message=(
                    "The whole-video answer could not be completed. "
                    "Check that the video index is ready and retry the request."
                ),
            )
            logger.exception(
                "Whole-video chat job failed job_id=%s video_id=%s",
                job.job_id,
                job.video_id,
            )
    except Exception:
        _CHAT_JOB_STORE.fail(
            job.job_id,
            worker_id=_CHAT_JOB_WORKER_ID,
            error_code="chat_job_failed",
            error_message=(
                "The whole-video answer could not be completed. "
                "Check that the video index is ready and retry the request."
            ),
        )
        logger.exception(
            "Whole-video chat job failed job_id=%s video_id=%s",
            job.job_id,
            job.video_id,
        )
    finally:
        heartbeat_stop.set()
        heartbeat_thread.join(timeout=1.0)
        _on_chat_job_finished(job_id)


def recover_chat_jobs() -> None:
    """Requeue expired job leases and resume queued work after backend startup."""
    _CHAT_JOB_STORE.recover_expired()
    _dispatch_available_chat_jobs()


def shutdown_chat_workers() -> None:
    """Stop local job dispatch without cancelling a persisted in-flight result."""
    global _CHAT_JOB_EXECUTOR
    with _CHAT_JOB_EXECUTOR_LOCK:
        executor = _CHAT_JOB_EXECUTOR
        _CHAT_JOB_EXECUTOR = None
    if executor is not None:
        executor.shutdown(wait=False, cancel_futures=False)


# ============================================================
# CORS
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ALLOW_ORIGINS,
    allow_credentials=False,
    allow_methods=[
        "GET",
        "POST",
        "OPTIONS",
    ],
    allow_headers=[
        "Content-Type",
        "Accept",
    ],
    expose_headers=[
        "X-Request-ID",
        "X-RateLimit-Limit",
        "X-RateLimit-Remaining",
        "X-RateLimit-Reset",
        "Retry-After",
    ],
)


# ============================================================
# HOST HARDENING
# ============================================================

app.add_middleware(
    TrustedHostMiddleware,
    allowed_hosts=TRUSTED_HOSTS,
)

# ============================================================
# REQUEST CONTEXT / LOGGING MIDDLEWARE
# ============================================================

@app.middleware("http")
async def request_context_middleware(
    request: Request,
    call_next,
):
    request_id = uuid.uuid4().hex

    request.state.request_id = request_id

    start_time = time.perf_counter()

    content_length = request.headers.get("content-length")

    request_body_limit = (
        MAX_BROWSER_TRANSCRIPT_BODY_BYTES
        if request.url.path == "/index/browser-transcript"
        else MAX_REQUEST_BODY_BYTES
    )

    if content_length:
        try:
            request_size = int(content_length)
        except ValueError:
            request_size = None

        if (
            request_size is not None
            and request_size > request_body_limit
        ):
            logger.warning(
                "request rejected: body too large "
                "request_id=%s size=%s limit=%s method=%s path=%s",
                request_id,
                request_size,
                request_body_limit,
                request.method,
                request.url.path,
            )

            response = JSONResponse(
                status_code=413,
                content={
                    "error": "request_too_large",
                    "message": "The request body is too large.",
                    "request_id": request_id,
                },
            )
            response.headers["X-Request-ID"] = request_id
            return response

    try:

        response = await call_next(
            request
        )

    except Exception:

        duration_ms = (
            time.perf_counter()
            - start_time
        ) * 1000

        logger.exception(
            "request failed "
            "request_id=%s method=%s path=%s "
            "duration_ms=%.2f",
            request_id,
            request.method,
            request.url.path,
            duration_ms,
        )

        raise

    duration_ms = (
        time.perf_counter()
        - start_time
    ) * 1000

    response.headers[
        "X-Request-ID"
    ] = request_id

    logger.info(
        "request completed "
        "request_id=%s method=%s path=%s "
        "status_code=%s duration_ms=%.2f",
        request_id,
        request.method,
        request.url.path,
        response.status_code,
        duration_ms,
    )

    return response


# ============================================================
# API ERROR HANDLERS
# ============================================================

@app.exception_handler(HTTPException)
async def http_exception_handler(
    request: Request,
    exception: HTTPException,
):
    request_id = getattr(
        request.state,
        "request_id",
        "unknown",
    )

    detail = exception.detail

    if isinstance(detail, dict):

        error_code = detail.get(
            "error",
            "request_error",
        )

        message = detail.get(
            "message",
            "The request could not be processed.",
        )

    else:

        error_code = {
            400: "invalid_request",
            404: "not_found",
            405: "method_not_allowed",
            409: "conflict",
            429: "rate_limited",
            502: "upstream_error",
            503: "service_not_ready",
        }.get(
            exception.status_code,
            "request_error",
        )

        message = str(
            detail
        )

    logger.warning(
        "API error "
        "request_id=%s status_code=%s error=%s",
        request_id,
        exception.status_code,
        error_code,
    )

    error_content = {
        "error": error_code,
        "message": message,
        "request_id": request_id,
    }

    if isinstance(detail, dict):
        if "state" in detail:
            error_content["state"] = detail["state"]
        if "job_id" in detail:
            error_content["job_id"] = detail["job_id"]

    response = JSONResponse(
        status_code=exception.status_code,
        content=error_content,
    )

    if exception.headers:

        for header_name, header_value in (
            exception.headers.items()
        ):

            response.headers[
                header_name
            ] = header_value

    return response


# ============================================================
# RATE LIMIT ERROR HANDLER
# ============================================================

def _rate_limit_retry_after_seconds(rate_limit: str = RATE_LIMIT) -> int:
    """Return a conservative retry window for the configured SlowAPI limit."""
    normalized = str(rate_limit).strip().casefold()
    period = normalized.rsplit("/", 1)[-1].strip()
    for unit, seconds in (
        ("second", 1),
        ("minute", 60),
        ("hour", 3600),
        ("day", 86400),
    ):
        if unit in period:
            return seconds
    # Unknown/custom period syntax must not encourage an early retry.
    return 60


@app.exception_handler(RateLimitExceeded)
async def rate_limit_exception_handler(
    request: Request,
    exception: RateLimitExceeded,
):

    request_id = getattr(
        request.state,
        "request_id",
        "unknown",
    )

    logger.warning(
        "Rate limit exceeded "
        "request_id=%s path=%s",
        request_id,
        request.url.path,
    )

    return JSONResponse(
        status_code=429,
        content={
            "error": "rate_limit_exceeded",
            "message": (
                "Too many requests. "
                "Please try again later."
            ),
            "request_id": request_id,
        },
        headers={
            "Retry-After": str(_rate_limit_retry_after_seconds()),
        },
    )



# Validation error handler for request body validation errors
@app.exception_handler(RequestValidationError)
async def request_validation_exception_handler(
    request: Request,
    exception: RequestValidationError,
):
    request_id = getattr(
        request.state,
        "request_id",
        "unknown",
    )

    logger.warning(
        "Request validation failed "
        "request_id=%s",
        request_id,
    )

    return JSONResponse(
        status_code=422,
        content={
            "error": "validation_error",
            "message": (
                "The request contains invalid "
                "or missing fields."
            ),
            "request_id": request_id,
        },
    )

# Global unexpected-error handler
@app.exception_handler(Exception)
async def unexpected_exception_handler(
    request: Request,
    exception: Exception,
):
    request_id = getattr(
        request.state,
        "request_id",
        "unknown",
    )

    logger.exception(
        "Unhandled application exception "
        "request_id=%s",
        request_id,
    )

    return JSONResponse(
        status_code=500,
        content={
            "error": "internal_server_error",
            "message": (
                "An unexpected error occurred "
                "while processing the request."
            ),
            "request_id": request_id,
        },
    )


# ============================================================
# REQUEST MODELS
# ============================================================

class IndexPrepareRequest(BaseModel):
    video_id: str = Field(
        ...,
        min_length=1,
        max_length=2048,
        description="YouTube video ID or URL to prepare.",
    )
    languages: list[Literal["en", "hi", "ur", "ar"]] | None = Field(
        default=None,
        min_length=1,
        max_length=4,
        description=(
            "Optional ordered list of transcript language codes. "
            "Omitting it preserves the existing default priority."
        ),
    )


class IndexStatusResponse(BaseModel):
    video_id: str
    state: str
    action: str
    ready: bool
    video_metadata_available: bool = False
    job_id: str | None = None
    error_code: str | None = None
    error_message: str | None = None


class ConversationTurn(BaseModel):

    role: Literal["user", "assistant"]

    content: str = Field(
        ...,
        min_length=1,
        max_length=1000,
    )


class ChatRequest(BaseModel):

    video_id: str = Field(
    ...,
    min_length=1,
    max_length=2048,
    description=(
        "YouTube video ID or YouTube URL."
    ),
)

    question: str = Field(
    ...,
    min_length=1,
    max_length=1000,
    description=(
        "Question about the YouTube video."
    ),
)

    conversation_history: list[ConversationTurn] = Field(
        default_factory=list,
        max_length=6,
        description=(
            "Recent user/assistant turns used only to resolve "
            "follow-up references."
        ),
    )


class SourceResponse(BaseModel):

    source_id: int

    chunk_ids: list[int]

    video_id: str | None

    start: float

    end: float

    duration: float

    distance: float


class ChatResponse(BaseModel):

    answer: str

    video_id: str

    sources: list[SourceResponse]

    retrieved_chunks: int

    model: str

    source_segments: int

    retrieval_method: str

    retrieval_config: dict[str, int | float | bool | str]

    observability: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Safe retrieval/generation timing and stage diagnostics. "
            "No transcript text or credentials are included."
        ),
    )

class ChatJobAcceptedResponse(BaseModel):
    job_id: str
    video_id: str
    status: Literal["queued", "running"]
    poll_url: str


class ChatJobStatusResponse(BaseModel):
    job_id: str
    video_id: str
    status: Literal["queued", "running", "completed", "failed"]
    result: dict[str, Any] | None = None
    error_code: str | None = None
    error_message: str | None = None
    retry_after_seconds: int | None = None

# ============================================================
# ERROR RESPONSE MODEL
# ============================================================

class ErrorResponse(BaseModel):
    error: str
    message: str
    request_id: str


# ============================================================
# ROOT
# ============================================================

@app.get("/")
def root():

    return {
        "status": "ok",
        "service": "YouTube Video AI Chat",
        "message": "FastAPI backend is running.",
        "version": app.version,
    }


# ============================================================
# HEALTH CHECKS
# ============================================================

@app.get("/health")
def health():

    return {
        "status": "ok",
        "service": "YouTube Video AI Chat",
        "version": app.version,
    }


@app.get("/ready")
def readiness():

    missing_dependencies = []

    if LLM_PROVIDER == "groq":
        if not GROQ_API_KEY:
            missing_dependencies.append("GROQ_API_KEY")
        if not GROQ_MODEL_ID:
            missing_dependencies.append("GROQ_MODEL_ID")
    else:
        if not HF_TOKEN:
            missing_dependencies.append("HF_TOKEN")
        if not HF_MODEL_ID:
            missing_dependencies.append("HF_MODEL_ID")

    if missing_dependencies:

        logger.error(
            "Service is not ready. "
            "Missing configuration: %s",
            ", ".join(
                missing_dependencies
            ),
        )

        raise HTTPException(
            status_code=503,
            detail={
                "error": "service_not_ready",
                "message": (
                    "The service is not ready "
                    "to accept requests."
                ),
            },
        )

    return {
        "status": "ready",
        "service": "YouTube Video AI Chat",
        "version": app.version,
    }


# ============================================================
# INDEX PREPARATION AND STATUS
# ============================================================

@app.post(
    "/index/browser-transcript",
    response_model=IndexStatusResponse,
    response_model_exclude_unset=True,
)
@limiter.limit(RATE_LIMIT)
def index_browser_transcript(
    submission: BrowserTranscriptSubmission,
    request: Request,
    response: Response,
):
    """Accept timestamped captions captured from the active YouTube tab."""
    result = submit_browser_transcript(submission)
    logger.info(
        "Browser caption transcript accepted request_id=%s video_id=%s "
        "state=%s language=%s generated=%s segments=%s",
        request.state.request_id,
        result.video_id,
        result.state,
        submission.language_code,
        submission.is_generated,
        len(submission.snippets),
    )

    if result.state == "failed":
        response.status_code = 503
    elif not result.ready:
        response.status_code = 202

    payload = {
        "video_id": result.video_id,
        "state": result.state,
        "action": result.action,
        "ready": result.ready,
        "job_id": result.job_id,
    }
    if result.error_code:
        payload["error_code"] = result.error_code
    if result.error_message:
        payload["error_message"] = result.error_message
    return payload


@app.post(
    "/index",
    response_model=IndexStatusResponse,
    response_model_exclude_unset=True,
)
@limiter.limit(RATE_LIMIT)
def index_prepare(
    index_request: IndexPrepareRequest,
    request: Request,
    response: Response,
):
    """Queue, reuse, or rebuild a video's index without blocking the request."""


    try:
        video_id = extract_video_id(
            index_request.video_id.strip()
        )
    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail={
                "error": "invalid_video_reference",
                "message": "The supplied value is not a valid YouTube video ID or URL.",
            },
        ) from error

    try:
        if index_request.languages is None:
            result = submit_index(video_id)
        else:
            result = submit_index(
                video_id,
                languages=index_request.languages,
            )
        logger.info(
            "Index request accepted request_id=%s video_id=%s state=%s action=%s",
            request.state.request_id,
            video_id,
            result.state,
            result.action,
        )

        if result.state == "failed":
            response.status_code = 503
        elif not result.ready:
            response.status_code = 202

        payload = {
            "video_id": result.video_id,
            "state": result.state,
            "action": result.action,
            "ready": result.ready,
            "job_id": result.job_id,
        }
        error_code = getattr(result, "error_code", None)
        error_message = getattr(result, "error_message", None)
        if error_code and error_message:
            payload["error_code"] = error_code
            payload["error_message"] = error_message
        return payload

    except IndexLanguageConflictError as error:
        raise HTTPException(
            status_code=409,
            detail={
                "error": "index_language_conflict",
                "message": str(error),
            },
        ) from error

    except Exception as error:
        logger.exception(
            "Index preparation failed request_id=%s video_id=%s",
            request.state.request_id,
            video_id,
        )
        raise HTTPException(
            status_code=502,
            detail={
                "error": "index_queue_unavailable",
                "message": "The index preparation service is temporarily unavailable. Please retry.",
            },
        ) from error


@app.get(
    "/index/{video_id}",
    response_model=IndexStatusResponse,
    response_model_exclude_unset=True,
)
@limiter.limit(RATE_LIMIT)
def index_status(
    video_id: str,
    request: Request,
    response: Response,
):
    """Return the currently persisted index state for a video."""

    try:
        result = get_index_status(video_id)
        payload = {
            "video_id": result.video_id,
            "state": result.state,
            "action": result.action,
            "ready": result.ready,
            "video_metadata_available": bool(
                get_index_video_metadata(result.video_id)
            ),
            "job_id": result.job_id,
        }
        error_code = getattr(result, "error_code", None)
        error_message = getattr(result, "error_message", None)
        if error_code and error_message:
            payload["error_code"] = error_code
            payload["error_message"] = error_message
        return payload

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail={
                "error": "invalid_video_reference",
                "message": "The supplied value is not a valid YouTube video ID.",
            },
        ) from error


# ============================================================
# USER ANSWER FEEDBACK
# ============================================================

@app.post(
    "/feedback",
    response_model=FeedbackReceipt,
    status_code=202,
)
@limiter.limit(RATE_LIMIT)
def submit_feedback(
    feedback_submission: FeedbackSubmission,
    request: Request,
    response: Response,
):
    """Persist an answer rating without entering the RAG answer-generation path."""
    receipt = feedback_store.save(feedback_submission)
    logger.info(
        "Answer feedback received request_id=%s feedback_id=%s video_id=%s "
        "helpful=%s context_shared=%s status=%s",
        request.state.request_id,
        receipt.feedback_id,
        feedback_submission.video_id,
        feedback_submission.helpful,
        feedback_submission.share_context,
        receipt.status,
    )
    return receipt


# ============================================================
# CHAT
# ============================================================

@app.post(
    "/chat",
    response_model=ChatResponse | ChatJobAcceptedResponse,
)
@limiter.limit(RATE_LIMIT)
def chat(
    chat_request: ChatRequest,
    request: Request,
    response: Response,
):

    video_id = chat_request.video_id.strip()
    question = chat_request.question.strip()

    conversation_history = [
        {
            "role": turn.role,
            "content": turn.content.strip(),
        }
        for turn in chat_request.conversation_history
        if turn.content.strip()
    ][-6:]

    if not video_id:

        raise HTTPException(
            status_code=400,
            detail="video_id cannot be empty.",
        )

    if not question:

        raise HTTPException(
            status_code=400,
            detail="question cannot be empty.",
        )

    try:

        canonical_video_id = extract_video_id(
            video_id
        )

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail={
                "error": "invalid_video_reference",
                "message": (
                    "The supplied value is not a "
                    "valid YouTube video ID or URL."
                ),
            },
        ) from error

    if requires_async_chat_job(question, conversation_history):
        job = _CHAT_JOB_STORE.enqueue(
            video_id=canonical_video_id,
            question=question,
            conversation_history=conversation_history,
        )
        _dispatch_chat_job(job.job_id)
        response.status_code = 202
        logger.info(
            "Whole-video chat job accepted request_id=%s job_id=%s "
            "video_id=%s state=%s",
            request.state.request_id,
            job.job_id,
            canonical_video_id,
            job.status,
        )
        return ChatJobAcceptedResponse(
            job_id=job.job_id,
            video_id=canonical_video_id,
            status=job.status,
            poll_url=f"/chat/jobs/{job.job_id}",
        )

    try:

        result = answer_question(
            video_reference=canonical_video_id,
            question=question,
            conversation_history=conversation_history,
        )

        observability = result.get("observability", {})
        generation_trace = observability.get("generation", {})
        # Do not present provider-quota fallback text as if retrieval proved
        # the topic was absent from the transcript. Keep deterministic,
        # source-grounded fallbacks available when they were actually built.
        has_grounded_non_llm_fallback = bool(
            generation_trace.get("grounded_financial_fallback_used")
            or generation_trace.get("grounded_hindi_tax_fallback_used")
            or generation_trace.get("grounded_hindi_tax_count_fallback_used")
            or generation_trace.get("grounded_hindi_movement_location_fallback_used")
            or generation_trace.get("grounded_registered_gold_answer_fallback_used")
        )
        if (
            generation_trace.get("repair_aborted_due_quota")
            and not has_grounded_non_llm_fallback
        ):
            logger.warning(
                "Chat answer withheld because provider daily quota is exhausted "
                "request_id=%s video_id=%s",
                request.state.request_id,
                canonical_video_id,
            )
            raise HTTPException(
                status_code=503,
                detail={
                    "error": "ai_provider_daily_quota_exhausted",
                    "message": (
                        "The AI provider's daily token quota is exhausted. "
                        "This question was not answered; try again after quota "
                        "resets or configure an available provider/model."
                    ),
                },
            )
        logger.info(
            "Chat RAG trace request_id=%s video_id=%s "
            "retrieval_stage=%s retrieved_chunks=%s source_segments=%s "
            "retrieval_ms=%s generation_ms=%s total_ms=%s",
            request.state.request_id,
            canonical_video_id,
            observability.get("retrieval", {}).get("final_stage"),
            result.get("retrieved_chunks"),
            result.get("source_segments"),
            observability.get("retrieval", {}).get("retrieval_latency_ms"),
            observability.get("generation", {}).get("latency_ms"),
            observability.get("total_latency_ms"),
        )

        return result

    except IndexNotReadyError as error:

        logger.info(
            "Index not ready request_id=%s video_id=%s state=%s",
            request.state.request_id,
            canonical_video_id,
            error.state,
        )

        if error.state in {"queued", "building"}:
            raise HTTPException(
                status_code=409,
                detail={
                    "error": "index_not_ready",
                    "message": "The video index is still being prepared. Retry chat after it becomes ready.",
                    "state": error.state,
                    "job_id": error.job_id,
                },
            ) from error

        if error.state == "failed":
            raise HTTPException(
                status_code=503,
                detail={
                    "error": "index_preparation_failed",
                    "message": "The video index could not be prepared. Open the index status and retry preparation.",
                    "state": error.state,
                    "job_id": error.job_id,
                },
            ) from error

        raise HTTPException(
            status_code=404,
            detail={
                "error": "video_not_indexed",
                "message": "No indexed transcript is available for this video.",
            },
        ) from error

    except FileNotFoundError as error:

        logger.warning(
            "Vector store not found. "
            "request_id=%s video_id=%s",
            request.state.request_id,
            canonical_video_id,
        )

        raise HTTPException(
            status_code=404,
            detail={
                "error": "video_not_indexed",
                "message": (
                    "No indexed transcript is available "
                    "for this video."
                ),
            },
        ) from error

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail={
                "error": "invalid_request",
                "message": (
                    "The request contains an invalid value."
                ),
            },
        ) from error

    except ProviderRateLimitError as error:
        retry_after_seconds = error.retry_after_seconds
        if retry_after_seconds is None:
            retry_after_seconds = 5.0
        retry_after = max(1, int(retry_after_seconds + 0.999))

        logger.warning(
            "AI provider rate limited request_id=%s video_id=%s retry_after_seconds=%s",
            request.state.request_id,
            canonical_video_id,
            retry_after,
        )
        raise HTTPException(
            status_code=429,
            detail={
                "error": "ai_provider_rate_limited",
                "message": (
                    "The AI provider is temporarily rate-limited. "
                    f"Please wait about {retry_after} seconds, then retry."
                ),
            },
            headers={"Retry-After": str(retry_after)},
        ) from error

    except RuntimeError as error:

        logger.exception(
            "Upstream RAG/Hugging Face error. "
            "request_id=%s video_id=%s",
            request.state.request_id,
            canonical_video_id,
        )

        raise HTTPException(
            status_code=502,
            detail={
                "error": "ai_service_error",
                "message": (
                    "The AI service could not process "
                    "the request."
                ),
            },
        ) from error


@app.get(
    "/chat/jobs/{job_id}",
    response_model=ChatJobStatusResponse,
)
@limiter.limit(RATE_LIMIT)
def chat_job_status(
    job_id: str,
    request: Request,
    response: Response,
):
    """Return the durable state/result for a queued whole-video answer."""
    recovered_jobs = _CHAT_JOB_STORE.recover_expired()
    if recovered_jobs:
        _dispatch_available_chat_jobs()
    job = _CHAT_JOB_STORE.get(job_id)
    if job is None:
        raise HTTPException(
            status_code=404,
            detail={
                "error": "chat_job_not_found",
                "message": "The requested video-answer job was not found.",
            },
        )
    return ChatJobStatusResponse(
        job_id=job.job_id,
        video_id=job.video_id,
        status=job.status,
        result=job.result,
        error_code=job.error_code,
        error_message=job.error_message,
        retry_after_seconds=job.retry_after_seconds,
    )
