from __future__ import annotations

import json
import logging
import time
import uuid
from typing import Any, Callable, Optional

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response
from starlette.types import ASGIApp

logger = logging.getLogger("uvicorn.error")


def _is_json_content_type(value: str | None) -> bool:
    if not value:
        return False
    v = value.split(";", 1)[0].strip().lower()
    return v in {"application/json", "application/problem+json"}


def _safe_decode(b: bytes) -> str:
    try:
        return b.decode("utf-8")
    except UnicodeDecodeError:
        return b.decode("utf-8", errors="replace")


def _json_to_text(obj: Any, pretty: bool) -> str:
    if pretty:
        return json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=False)
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), sort_keys=False)


def _truncate(s: str, max_chars: int, enabled: bool) -> str:
    if not enabled or max_chars <= 0:
        return s
    if len(s) <= max_chars:
        return s
    return s[:max_chars] + f"...(truncated, {len(s)} chars total)"


class HTTPJsonLoggerMiddleware(BaseHTTPMiddleware):
    """Log *data* in/out (JSON), not HTTP noise.

    This is meant for debugging frontend ↔ backend integration:
    - GET: logs method/path/query + JSON response body
    - POST/PUT/PATCH: logs request JSON body (if any) + JSON response body
    """

    def __init__(
        self,
        app: ASGIApp,
        *,
        enabled: bool,
        json_only: bool = True,
        pretty: bool = False,
        truncate: bool = True,
        max_chars: int = 3000,
        exclude_paths: Optional[set[str]] = None,
    ) -> None:
        super().__init__(app)
        self.enabled = bool(enabled)
        self.json_only = bool(json_only)
        self.pretty = bool(pretty)
        self.truncate = bool(truncate)
        self.max_chars = int(max_chars)
        self.exclude_paths = exclude_paths or set()

    async def dispatch(self, request: Request, call_next: Callable[[Request], Any]) -> Response:
        if not self.enabled:
            return await call_next(request)

        path = request.url.path
        if path in self.exclude_paths:
            return await call_next(request)

        rid = request.headers.get("x-request-id") or str(uuid.uuid4())
        start = time.perf_counter()

        # ---- request payload ----
        req_text = ""
        try:
            if request.method in {"POST", "PUT", "PATCH"}:
                body_bytes = await request.body()

                # Re-inject body so downstream can read it again.
                async def _receive() -> dict:
                    return {"type": "http.request", "body": body_bytes, "more_body": False}

                request._receive = _receive  # type: ignore[attr-defined]

                if body_bytes:
                    if _is_json_content_type(request.headers.get("content-type")):
                        try:
                            req_obj = json.loads(_safe_decode(body_bytes))
                            req_text = _json_to_text(req_obj, self.pretty)
                        except Exception:
                            req_text = _safe_decode(body_bytes)
                    else:
                        req_text = f"<non-json body, {len(body_bytes)} bytes>"
        except Exception as e:
            req_text = f"<failed to read request body: {type(e).__name__}: {e}>"

        # ---- response payload ----
        response = await call_next(request)
        duration_ms = (time.perf_counter() - start) * 1000.0

        resp_ct = response.headers.get("content-type")
        is_json_resp = _is_json_content_type(resp_ct)

        # If json_only=1 and response isn't JSON, keep it minimal and don't touch the body.
        if self.json_only and not is_json_resp:
            logger.info(
                "HTTP rid=%s %s %s query=%s -> %s (%.2fms)",
                rid,
                request.method,
                path,
                dict(request.query_params),
                response.status_code,
                duration_ms,
            )
            return response

        # Try to read response body without breaking the response.
        try:
            body_bytes = getattr(response, "body", None)

            # If body isn't materialized (e.g. StreamingResponse), consume iterator and rebuild.
            if body_bytes is None:
                chunks: list[bytes] = []
                async for chunk in response.body_iterator:  # type: ignore[attr-defined]
                    chunks.append(chunk)
                body_bytes = b"".join(chunks)

                headers = dict(response.headers)
                headers.pop("content-length", None)  # will be recalculated
                response = Response(
                    content=body_bytes,
                    status_code=response.status_code,
                    headers=headers,
                    media_type=response.media_type,
                    background=getattr(response, "background", None),
                )

            resp_text = ""
            if body_bytes:
                if is_json_resp:
                    try:
                        resp_obj = json.loads(_safe_decode(body_bytes))
                        resp_text = _json_to_text(resp_obj, self.pretty)
                    except Exception:
                        resp_text = _safe_decode(body_bytes)
                else:
                    resp_text = f"<non-json body, {len(body_bytes)} bytes>"

            resp_text = _truncate(resp_text, self.max_chars, self.truncate)
            req_text_tr = _truncate(req_text, self.max_chars, self.truncate)

            if req_text_tr:
                logger.info(
                    "HTTP rid=%s %s %s query=%s req=%s -> %s (%.2fms) resp=%s",
                    rid,
                    request.method,
                    path,
                    dict(request.query_params),
                    req_text_tr,
                    response.status_code,
                    duration_ms,
                    resp_text,
                )
            else:
                logger.info(
                    "HTTP rid=%s %s %s query=%s -> %s (%.2fms) resp=%s",
                    rid,
                    request.method,
                    path,
                    dict(request.query_params),
                    response.status_code,
                    duration_ms,
                    resp_text,
                )
            return response

        except Exception as e:
            logger.warning(
                "HTTP rid=%s %s %s -> %s (%.2fms) <failed to capture response body: %s: %s>",
                rid,
                request.method,
                path,
                response.status_code,
                duration_ms,
                type(e).__name__,
                e,
            )
            return response
