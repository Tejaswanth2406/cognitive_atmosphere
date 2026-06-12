"""FastAPI application factory."""

from __future__ import annotations

import time

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from cognitive_atmosphere.src.api.routes import router
from cognitive_atmosphere.src.utils.config import get_settings
from cognitive_atmosphere.src.utils.logging import configure_logging, get_logger

logger = get_logger(__name__)


def create_app() -> FastAPI:
    configure_logging()
    cfg = get_settings()

    app = FastAPI(
        title="Cognitive Atmosphere API",
        description="Frontogenesis-inspired LLM reasoning pipeline",
        version="0.1.0",
        docs_url="/docs" if cfg.api.enable_docs else None,
        redoc_url="/redoc" if cfg.api.enable_docs else None,
    )

    # CORS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.api.cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Request logging middleware
    @app.middleware("http")
    async def log_requests(request: Request, call_next: object) -> Response:
        t0 = time.perf_counter()
        import inspect
        if inspect.iscoroutinefunction(call_next):
            response = await call_next(request)  # type: ignore[operator]
        else:
            response = call_next(request)  # type: ignore[operator]
        latency = (time.perf_counter() - t0) * 1000
        logger.info(
            "http_request",
            method=request.method,
            path=request.url.path,
            status=response.status_code,
            latency_ms=round(latency, 1),
        )
        return response  # type: ignore[return-value]

    # Prometheus metrics endpoint
    @app.get("/metrics", include_in_schema=False)
    async def metrics() -> Response:
        return Response(
            content=generate_latest(),
            media_type=CONTENT_TYPE_LATEST,
        )

    app.include_router(router, prefix="/v1")

    @app.on_event("startup")
    async def startup() -> None:
        logger.info("api_startup", provider=cfg.provider, model=cfg.model)

    return app


app = create_app()
