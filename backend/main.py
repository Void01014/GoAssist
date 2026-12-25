"""GoAssist FastAPI Application: JWT Auth, 4-Agent Assist, Godot MCP Status, ML Info, Prometheus Metrics."""

from __future__ import annotations

import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from agents.graph import GoAssistOrchestrator
from agents.guardrails import GuardrailViolationError
from agents.llm_client import LLMClient, LLMSettings
from agents.memory import SessionMemoryStore
from agents.schemas import GoAssistResponse
from backend.auth import UserPublic, auth_router, get_current_user
from backend.config import Settings, get_settings
from backend.metrics import (
    AGENT_LATENCY_SECONDS,
    LLM_TOKENS_TOTAL,
    ML_PREDICTIONS_TOTAL,
    REQUESTS_TOTAL,
    REVIEWER_REJECTIONS_TOTAL,
    render_prometheus_metrics,
)
from backend.telemetry import log_scrubbed_telemetry
from mcp_server.bridge_client import BridgeConnectionError, GodotBridgeClient
from mcp_server.mock_godot_bridge import MockGodotBridgeServer
from mcp_server.server import GoAssistMCPToolbox


class AssistRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=4000, description="Godot 4 developer request")
    session_id: str | None = Field(default=None, description="Optional session ID for short-term memory")


class SlidingWindowRateLimiter:
    def __init__(self, max_per_minute: int = 60) -> None:
        self.max_per_minute = max_per_minute
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def check(self, key: str) -> None:
        now = time.monotonic()
        bucket = self._hits[key]
        while bucket and (now - bucket[0]) > 60.0:
            bucket.popleft()
        if len(bucket) >= self.max_per_minute:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded. Please wait before sending more requests.",
            )
        bucket.append(now)


class AppStateContainer:
    mock_bridge: MockGodotBridgeServer | None = None
    bridge_client: GodotBridgeClient
    toolbox: GoAssistMCPToolbox
    orchestrator: GoAssistOrchestrator
    memory_store: SessionMemoryStore
    ml_metadata: dict[str, Any] = {}
    rate_limiter: SlidingWindowRateLimiter


def _init_runtime(settings: Settings) -> tuple[AppStateContainer, MockGodotBridgeServer | None]:
    container = AppStateContainer()
    container.rate_limiter = SlidingWindowRateLimiter(settings.rate_limit_requests_per_min)
    container.memory_store = SessionMemoryStore(ttl_seconds=settings.session_ttl_seconds)

    mock_server: MockGodotBridgeServer | None = None
    if settings.godot_bridge_mode.lower() == "mock":
        mock_server = MockGodotBridgeServer(host="127.0.0.1", port=0)
        container.mock_bridge = mock_server
        # Port will be bound in async lifespan
        container.bridge_client = GodotBridgeClient(
            host="127.0.0.1", port=6543, mode="mock"
        )
    else:
        container.bridge_client = GodotBridgeClient(
            host=settings.godot_bridge_host,
            port=settings.godot_bridge_port,
            mode="live",
        )

    rag_search_fn = None
    try:
        from rag.retriever import GodotRAGRetriever

        retriever = GodotRAGRetriever(
            persist_dir=settings.chroma_persist_dir,
            embedding_backend=settings.embedding_backend,
        )
        rag_search_fn = lambda q, k=4, cf=None: [  # noqa: E731
            d.model_dump() for d in retriever.search(q, top_k=k, class_filter=cf)
        ]
    except Exception:
        rag_search_fn = None

    ml_predict_fn = None
    try:
        from ml.inference import IntentClassifier

        clf = IntentClassifier(artifact_path=settings.ml_artifact_path)
        ml_predict_fn = clf.predict
        container.ml_metadata = clf.get_metadata()
    except Exception:
        container.ml_metadata = {
            "model_version": "0.1.0",
            "active_model": "heuristic-fallback",
            "classes": [
                "scene_node_creation",
                "physics_movement_script",
                "signals_and_ui",
                "debugging_error_fix",
                "architecture_question",
            ],
        }

    container.toolbox = GoAssistMCPToolbox(
        bridge=container.bridge_client,
        rag_search_fn=rag_search_fn,
        project_dir=settings.godot_project_dir or None,
        godot_bin=settings.godot_bin or None,
    )
    llm_settings = LLMSettings(
        backend=settings.llm_backend.lower(),  # type: ignore[arg-type]
        base_url=settings.llm_base_url,
        model=settings.llm_model,
        api_key=settings.llm_api_key,
        lora_adapter=settings.llm_lora_adapter,
        timeout=settings.llm_timeout,
    )
    container.orchestrator = GoAssistOrchestrator(
        toolbox=container.toolbox,
        llm_client=LLMClient(llm_settings),
        memory_store=container.memory_store,
        ml_predict_fn=ml_predict_fn,
        rag_search_fn=rag_search_fn,
    )
    return container, mock_server


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    container, mock_server = _init_runtime(settings)
    if mock_server is not None:
        bound_port = await mock_server.start()
        container.bridge_client.port = bound_port
    app.state.container = container
    try:
        yield
    finally:
        if mock_server is not None:
            await mock_server.stop()


def create_app() -> FastAPI:
    settings = get_settings()
    application = FastAPI(
        title="GoAssist API",
        description=(
            "Multi-Agent AI Assistant for Godot 4 (GDScript) powered by MCP, "
            "LangGraph, ChromaDB RAG, Supervised ML Triage, and Prometheus Monitoring."
        ),
        version="0.1.0",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.exception_handler(GuardrailViolationError)
    async def guardrail_exception_handler(_req: Request, exc: GuardrailViolationError) -> JSONResponse:
        REQUESTS_TOTAL.labels(endpoint="/api/v1/assist", status="guardrail_blocked").inc()
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={"detail": str(exc), "code": exc.code},
        )

    @application.exception_handler(Exception)
    async def global_exception_handler(_req: Request, exc: Exception) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": f"Internal GoAssist error: {type(exc).__name__}: {str(exc)[:220]}"},
        )

    application.include_router(auth_router)

    def _get_container(request: Request) -> AppStateContainer:
        return request.app.state.container

    @application.get("/health", tags=["Operations"])
    async def health(request: Request) -> dict[str, Any]:
        container = _get_container(request)
        return {
            "status": "healthy",
            "service": "goassist-backend",
            "llm_backend": settings.llm_backend,
            "godot_bridge_mode": settings.godot_bridge_mode,
            "ml_model": container.ml_metadata.get("active_model", "unknown"),
        }

    @application.get("/metrics", tags=["Operations"])
    async def metrics() -> Response:
        payload, media_type = render_prometheus_metrics()
        return Response(content=payload, media_type=media_type)

    @application.get("/api/v1/godot/status", tags=["Godot Bridge"])
    async def godot_status(request: Request) -> dict[str, Any]:
        container = _get_container(request)
        try:
            engine_status = await container.toolbox.ping_engine()
            scene_tree = await container.toolbox.get_scene_tree()
            return {
                "connected": True,
                "engine": engine_status.model_dump(),
                "scene_tree": scene_tree.model_dump(),
            }
        except BridgeConnectionError as exc:
            return {
                "connected": False,
                "engine": {
                    "status": "disconnected",
                    "engine": "godot",
                    "mode": settings.godot_bridge_mode,
                    "detail": str(exc),
                },
                "scene_tree": {"has_scene": False, "scene_path": "", "root": None},
            }

    @application.get("/api/v1/ml/info", tags=["MLOps"])
    async def ml_info(request: Request) -> dict[str, Any]:
        container = _get_container(request)
        return container.ml_metadata

    @application.get("/api/v1/sessions/{session_id}", tags=["Assist"])
    async def get_session_history(
        session_id: str,
        request: Request,
        _user: Annotated[UserPublic, Depends(get_current_user)],
    ) -> dict[str, Any]:
        container = _get_container(request)
        turns = container.memory_store.get_session(session_id)
        return {"session_id": session_id, "turns": turns, "turn_count": len(turns)}

    @application.post("/api/v1/assist", response_model=GoAssistResponse, tags=["Assist"])
    async def assist(
        body: AssistRequest,
        request: Request,
        current_user: Annotated[UserPublic, Depends(get_current_user)],
    ) -> GoAssistResponse:
        container = _get_container(request)
        container.rate_limiter.check(current_user.email)

        t0 = time.perf_counter()
        response = await container.orchestrator.run(
            user_prompt=body.prompt,
            session_id=body.session_id,
        )
        total_ms = (time.perf_counter() - t0) * 1000.0

        REQUESTS_TOTAL.labels(endpoint="/api/v1/assist", status=response.review_verdict.status).inc()
        ML_PREDICTIONS_TOTAL.labels(intent_class=response.ml_prediction.intent).inc()
        LLM_TOKENS_TOTAL.labels(token_type="prompt", backend=response.llm_usage.backend).inc(
            response.llm_usage.prompt_tokens
        )
        LLM_TOKENS_TOTAL.labels(token_type="completion", backend=response.llm_usage.backend).inc(
            response.llm_usage.completion_tokens
        )

        for step in response.agent_trace:
            AGENT_LATENCY_SECONDS.labels(agent_name=step.agent_name).observe(
                step.duration_ms / 1000.0
            )
            if step.agent_name == "reviewer_node" and step.output_payload.get("status") == "NEEDS_REVISION":
                REVIEWER_REJECTIONS_TOTAL.labels(reason="static_or_scene_check").inc()

        log_scrubbed_telemetry(
            log_path=settings.telemetry_log_path,
            sanitized_prompt=response.sanitized_prompt,
            intent=response.ml_prediction.intent,
            confidence=response.ml_prediction.confidence,
            complexity=response.ml_prediction.complexity,
            review_status=response.review_verdict.status,
            retry_count=response.retry_count,
            total_latency_ms=total_ms,
        )
        return response

    return application


app = create_app()
