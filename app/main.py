from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import settings
from app.api.routes import api_router
from app.api.openapi_enhancer import install_openapi_enhancer
from app.middleware.http_json_logger import HTTPJsonLoggerMiddleware


APP_DESCRIPTION = """
Backend API for exampleapp.

Notes:
- All endpoints are under `/v1`.
- Authentication is cookie-based by default; Swagger's *Authorize* also works via `/v1/auth/login`.
- Most list endpoints use `limit` and `offset` query parameters and return `total_items`.

The OpenAPI schema is post-processed to add UUID formats and examples, so Swagger UI is
more readable for new developers.
""".strip()


def create_app() -> FastAPI:
    app = FastAPI(
        title=settings.app_name,
        version="0.1.0",
        description=APP_DESCRIPTION,
    )

    origins = [o.strip() for o in settings.cors_origins.split(",") if o.strip()]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins or ["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Log JSON request/response payloads (useful to debug frontend ↔ backend integration).
    exclude_paths = {p.strip() for p in settings.http_log_exclude_paths.split(",") if p.strip()}
    app.add_middleware(
        HTTPJsonLoggerMiddleware,
        enabled=settings.http_log_enabled,
        json_only=settings.http_log_json_only,
        pretty=settings.http_log_pretty,
        truncate=settings.http_log_truncate,
        max_chars=settings.http_log_max_chars,
        exclude_paths=exclude_paths,
    )

    app.include_router(api_router, prefix="/v1")

    # Docs-only OpenAPI patching (adds UUID formats/examples and a few descriptions).
    install_openapi_enhancer(app)

    return app


app = create_app()
