"""Azure OpenAI provider.

This module uses the Azure OpenAI *deployments* endpoint:

- "/openai/deployments/<deployment>/chat/completions"
- The **deployment name** is passed as the `model` parameter.

We prefer the OpenAI Python SDK first (AsyncAzureOpenAI) and fall back to direct
httpx calls if the SDK is missing or fails.
"""

from __future__ import annotations

import os
import json
import logging
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import httpx

from app.core.config import settings
from app.services.ai.base import AIProvider
from app.services.ai.essay_analysis_pipeline import (
    build_essay_analysis_messages,
    extract_chat_message_content,
    normalize_model_output,
    sanitize_result_for_ui,
)

# NOTE: Uvicorn config typically wires handlers for `uvicorn.error` / `uvicorn.access`
# but not always for arbitrary module loggers. To make sure logs are visible in
# `docker compose logs -f api` without additional logging config, we emit through
# `uvicorn.error`.
logger = logging.getLogger("uvicorn.error")


# ----------------------------- helpers -----------------------------


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _looks_like_model_id(s: str) -> bool:
    """Heuristic: model ids usually look like 'gpt-4o-mini' / 'o3-mini-2025-...' etc."""
    if not s:
        return False
    return bool(re.match(r"^(gpt|o\d|model-router|computer-use|codex|whisper|dall-e|text-embedding)-", s))


def _json_load_best_effort(text: str) -> Optional[Dict[str, Any]]:
    try:
        return json.loads(text)
    except Exception:
        return None


def _extract_request_id(headers: httpx.Headers) -> str:
    return (
        headers.get("x-request-id")
        or headers.get("x-ms-request-id")
        or headers.get("x-ms-client-request-id")
        or ""
    )


def _log_http_error(prefix: str, resp: httpx.Response) -> None:
    rid = _extract_request_id(resp.headers)
    body = (resp.text or "")[:2000]
    logger.error(
        "%s: status=%s url=%s request_id=%s body=%s",
        prefix,
        resp.status_code,
        str(resp.request.url),
        rid,
        body,
    )


def _extract_openai_error(ex: Exception) -> Tuple[str, str, str]:
    """Best-effort parse of OpenAI/Azure error payload from openai-python exceptions.
    Returns (code, param, message). Values may be empty strings.
    """
    body = getattr(ex, "body", None)
    if isinstance(body, dict):
        err = body.get("error") or body
        code = str(err.get("code") or "")
        param = str(err.get("param") or "")
        msg = str(err.get("message") or "")
        return code, param, msg
    return "", "", str(ex)



def _redact_headers(headers: Dict[str, str]) -> Dict[str, str]:
    """Return a copy of headers with secrets redacted."""
    out: Dict[str, str] = {}
    for k, v in (headers or {}).items():
        lk = k.lower()
        if lk in {"api-key", "authorization"} or "key" in lk and lk.endswith("key"):
            out[k] = "***"
        else:
            out[k] = v
    return out


def _json_dumps_full(obj: Any) -> str:
    try:
        return json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=False, default=str)
    except Exception:
        try:
            return str(obj)
        except Exception:
            return "<unprintable>"



def _env_flag(name: str, default: bool = False) -> bool:
    """Parse a bool env var.

    This is intentionally *strict* (only '1/true/yes/on' enable) so that
    '0/false/off' reliably disable.
    """
    v = os.getenv(name)
    if v is None:
        return default
    return str(v).strip().lower() in ("1", "true", "yes", "on")


def _env_int(name: str, default: int) -> int:
    v = os.getenv(name)
    if v is None or str(v).strip() == "":
        return default
    try:
        return int(v)
    except Exception:
        return default


# Logging controls (all optional).
#
# Important nuance: pydantic-settings reads values from the project's ".env" file
# *without* exporting them into os.environ.
#
# So we resolve logging flags dynamically from either:
#   1) real environment variables, OR
#   2) Settings fields (loaded from .env)
#
# This avoids the "I set AZURE_OPENAI_LOG_TRUNCATE=0 but nothing changed" confusion.


def _get_log_flag(env_name: str, settings_attr: str, default: bool) -> bool:
    v = os.getenv(env_name)
    if v is not None:
        return str(v).strip().lower() in ("1", "true", "yes", "on")
    try:
        sv = getattr(settings, settings_attr)
    except Exception:
        return default
    if sv is None:
        return default
    return bool(sv)


def _get_log_int(env_name: str, settings_attr: str, default: int) -> int:
    v = os.getenv(env_name)
    if v is not None and str(v).strip() != "":
        try:
            return int(v)
        except Exception:
            return default
    try:
        sv = getattr(settings, settings_attr)
    except Exception:
        return default
    try:
        return int(sv)
    except Exception:
        return default


def _log_truncate_enabled() -> bool:
    return _get_log_flag("AZURE_OPENAI_LOG_TRUNCATE", "azure_openai_log_truncate", True)


def _log_max_chars() -> int:
    return _get_log_int("AZURE_OPENAI_LOG_MAX_CHARS", "azure_openai_log_max_chars", 3000)


def _log_include_system() -> bool:
    return _get_log_flag("AZURE_OPENAI_LOG_INCLUDE_SYSTEM", "azure_openai_log_include_system", False)


def _log_include_user() -> bool:
    return _get_log_flag("AZURE_OPENAI_LOG_INCLUDE_USER", "azure_openai_log_include_user", False)

def _truncate_str(val: Any, limit: int | None = None) -> str:
    try:
        s = "" if val is None else str(val)
    except Exception:
        return "<unprintable>"
    if not _log_truncate_enabled():
        return s
    lim = _log_max_chars() if limit is None else int(limit)
    if len(s) <= lim:
        return s
    return s[:lim] + f"... <truncated {len(s) - lim} chars>"


def _sanitize_payload(payload: Any) -> Any:
    """Best-effort payload sanitizer for logs.

    - Redacts secret headers elsewhere
    - Truncates long message contents (essay text) to keep logs readable
    """
    if payload is None:
        return {}
    if isinstance(payload, dict):
        out: Dict[str, Any] = {}
        for k, v in payload.items():
            if k == "messages" and isinstance(v, list):
                msgs: List[Any] = []
                for item in v:
                    if isinstance(item, dict):
                        m2 = dict(item)
                        role = m2.get("role")
                        content = m2.get("content")
                        if isinstance(content, str):
                            m2["content_length"] = len(content)

                            include = False
                            if role == "system" and _log_include_system():
                                include = True
                            elif role != "system" and _log_include_user():
                                include = True

                            m2["content"] = _truncate_str(content) if include else "<<omitted>>" 
                        msgs.append(m2)
                    else:
                        msgs.append(item)
                out[k] = msgs
            else:
                out[k] = v
        return out
    return payload


def _summarize_payload_for_logs(payload: Any) -> Any:
    """Prepare request/response payloads for logs.

    - Truncates long strings and hides full essay content.
    - For response payloads, also truncates assistant message content if it is huge.
    - Must never raise; logging should not break request handling.
    """
    try:
        safe = _sanitize_payload(payload)
        if isinstance(safe, dict):
            # Response shape: { choices: [ { message: { content: "..." } } ] }
            choices = safe.get("choices")
            if isinstance(choices, list):
                new_choices: List[Any] = []
                for ch in choices:
                    if isinstance(ch, dict):
                        ch2 = dict(ch)
                        msg = ch2.get("message")
                        if isinstance(msg, dict):
                            msg2 = dict(msg)
                            content = msg2.get("content")
                            if isinstance(content, str):
                                msg2["content_length"] = len(content)
                                # Avoid logging duplicate content previews; store truncated content directly.
                                msg2["content"] = _truncate_str(content)
                            ch2["message"] = msg2
                        new_choices.append(ch2)
                    else:
                        new_choices.append(ch)
                safe["choices"] = new_choices
        return safe
    except Exception:
        # Absolutely never fail because of logging.
        try:
            return {"_log_summarize_error": True, "payload_preview": _truncate_str(payload, 1000)}
        except Exception:
            return {"_log_summarize_error": True}


def _log_request(
    *,
    debug: bool,
    label: str,
    url: str,
    params: Any = None,
    headers: Optional[Dict[str, str]] = None,
    payload: Any = None,
) -> None:
    if not debug:
        return

    # Redact secrets from headers before logging.
    safe_headers = _redact_headers(headers or {})
    safe_payload = _summarize_payload_for_logs(payload)

    logger.info("Azure OpenAI request [%s]", label)
    logger.info("url=%s", url)
    logger.info("params=%s", _json_dumps_full(params or {}))
    logger.info("headers=%s", _json_dumps_full(safe_headers or {}))

    payload_dump = _json_dumps_full(safe_payload)
    for i, line in enumerate(payload_dump.splitlines()):
        prefix = "payload=" if i == 0 else "       "
        logger.info("%s%s", prefix, line)



def _log_response(*, debug: bool, label: str, payload: Any) -> None:
    if not debug:
        return

    safe_payload = _summarize_payload_for_logs(payload)

    logger.info("Azure OpenAI response [%s]", label)
    payload_dump = _json_dumps_full(safe_payload)
    for i, line in enumerate(payload_dump.splitlines()):
        prefix = "payload=" if i == 0 else "       "
        logger.info("%s%s", prefix, line)



def _prefer_token_param(name_hint: str) -> str:
    """Pick token-limit parameter name.

    `max_tokens` is deprecated and not compatible with some newer model families (notably o-series).
    Prefer `max_completion_tokens` and fall back when the server or SDK doesn't accept it.
    """
    # For now we prefer max_completion_tokens universally; fallback logic handles older models/SDKs.
    return "max_completion_tokens"


# ----------------------------- provider -----------------------------


@dataclass(frozen=True)
class _Target:
    kind: str  # "deployments"
    name: str  # model id OR deployment name


class AzureOpenAIProvider(AIProvider):
    """Essay analysis provider backed by Azure OpenAI."""

    def __init__(self) -> None:
        self.endpoint: str = (settings.azure_openai_endpoint or "").rstrip("/")
        self.api_key: str = settings.azure_openai_api_key or ""
        self.api_version: str = settings.azure_openai_api_version or "2024-10-21"

        # Backwards-compat: existing env var is AZURE_OPENAI_DEPLOYMENT.
        self.deployment: str = getattr(settings, "azure_openai_deployment", "") or ""
        # deployments (only)
        self.mode: str = (getattr(settings, "azure_openai_mode", "deployments") or "deployments").lower()

        # Extra verbose logging for request/response payloads.
        # We accept both Settings value and a direct env var to avoid "it's in .env but not applied" confusion
        # when containers weren't recreated.
        import os
        raw_debug = os.getenv("AZURE_OPENAI_DEBUG")
        env_debug = False
        if raw_debug is not None:
            env_debug = str(raw_debug).strip().lower() in ("1", "true", "yes", "on")

        self.debug: bool = bool(getattr(settings, "azure_openai_debug", False)) or env_debug

        # Reasoning models can spend a lot of the completion budget on internal reasoning.
        # Keep effort low so we still get a full JSON result.
        self.max_completion_tokens: int = int(getattr(settings, "azure_openai_max_completion_tokens", 2500) or 2500)
        self.reasoning_effort: str = str(getattr(settings, "azure_openai_reasoning_effort", "minimal") or "minimal").strip()
        self.json_mode: bool = bool(getattr(settings, "azure_openai_json_mode", True))
        if self.debug:
            logger.info("Azure OpenAI debug logging ENABLED (AZURE_OPENAI_DEBUG=%r)", raw_debug)

        if not self.endpoint:
            raise RuntimeError("AZURE_OPENAI_ENDPOINT is not set")
        if not self.api_key:
            raise RuntimeError("AZURE_OPENAI_API_KEY is not set")
    # ----------- target selection -----------

    def _select_target(self) -> _Target:
        """
        We only support the Azure AI Foundry deployments endpoint:
        /openai/deployments/{deployment}/chat/completions

        """
        if not self.deployment:
            raise RuntimeError("AZURE_OPENAI_DEPLOYMENT must be set")
        if self.mode not in ("deployments", "auto", ""):
            logger.warning("AZURE_OPENAI_MODE=%s is no longer supported; using deployments", self.mode)
        return _Target("deployments", self.deployment)

    # ----------- prompt/messages -----------

    def _build_messages(
        self,
        *,
        text: str,
        version_id: str,
        prompt_context: Optional[Dict[str, Any]],
        output_language: Optional[str] = None,
    ) -> List[Dict[str, str]]:
        """Build provider-agnostic prompt messages via the prompt-builder interfaces."""

        return build_essay_analysis_messages(
            text=text,
            version_id=version_id,
            prompt_context=prompt_context or {},
            output_language=output_language,
        )

    # ----------- SDK-first calls -----------
    async def _sdk_deployments_chat(self, *, deployment: str, messages: List[Dict[str, str]]) -> Dict[str, Any]:
        """Use OpenAI Python SDK Azure client against /openai/deployments/<deployment> endpoints."""
        try:
            from openai import AsyncAzureOpenAI  # type: ignore
        except Exception as ex:
            raise RuntimeError("OpenAI SDK not installed") from ex

        client = AsyncAzureOpenAI(
            api_key=self.api_key,
            api_version=self.api_version,
            azure_endpoint=self.endpoint,
            timeout=60,
        )

        token_key = _prefer_token_param(deployment)
        kwargs: Dict[str, Any] = {
            "model": deployment,  # IMPORTANT: model == deployment name in deployments API
            "messages": messages,
        }
        # If azure_openai_max_completion_tokens is unset, don't send a token limit at all.
        if self.max_completion_tokens is not None:
            kwargs[token_key] = int(self.max_completion_tokens)

        if self.reasoning_effort:
            kwargs["reasoning_effort"] = self.reasoning_effort
        if self.json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        _log_request(debug=self.debug, label=f"deployments/sdk deployment={deployment}", url=f"{self.endpoint}/openai/deployments/{deployment}/chat/completions", params={"api-version": self.api_version}, headers={"api-key": self.api_key}, payload=kwargs)
        try:
            resp = await client.chat.completions.create(**kwargs)
        except TypeError:
            # Only relevant when we attempted to send a token limit.
            if self.max_completion_tokens is None:
                raise
            kwargs.pop(token_key, None)
            kwargs["max_tokens"] = int(self.max_completion_tokens)
            resp = await client.chat.completions.create(**kwargs)
        except Exception as ex:
            _code, param, msg = _extract_openai_error(ex)
            if param == token_key and ("max_tokens" in msg or "max_completion_tokens" in msg):
                if self.max_completion_tokens is None:
                    raise
                alt = "max_tokens" if token_key == "max_completion_tokens" else "max_completion_tokens"
                kwargs.pop(token_key, None)
                kwargs[alt] = int(self.max_completion_tokens)
                resp = await client.chat.completions.create(**kwargs)
            else:
                raise

        try:
            data = resp.model_dump()  # type: ignore[attr-defined]
        except Exception:
            data = json.loads(resp.json())  # type: ignore

        _log_response(debug=self.debug, label=f"deployments/sdk deployment={deployment}", payload=data)
        return data

    # ----------- direct httpx fallbacks -----------
    async def _httpx_deployments_chat(self, *, deployment: str, messages: List[Dict[str, str]]) -> Dict[str, Any]:
        url = f"{self.endpoint}/openai/deployments/{deployment}/chat/completions"
        params = {"api-version": self.api_version}
        token_key = _prefer_token_param(deployment)
        payload: Dict[str, Any] = {
            'model': deployment,  # deployment name
            'messages': messages,
        }

        # Optional: don't send any token limit unless explicitly configured.
        if self.max_completion_tokens is not None:
            payload[token_key] = int(self.max_completion_tokens)

        if self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort
        if self.json_mode:
            payload["response_format"] = {"type": "json_object"}
        _log_request(debug=self.debug, label=f"deployments/httpx deployment={deployment}", url=url, params=params, headers={"api-key": self.api_key, "Content-Type": "application/json"}, payload=payload)

        async with httpx.AsyncClient(timeout=60) as client:
            r = await client.post(
                url,
                params=params,
                headers={"api-key": self.api_key, "Content-Type": "application/json"},
                json=payload,
            )

            if r.status_code >= 400:
                err = None
                try:
                    err = (r.json() or {}).get("error")
                except Exception:
                    err = None

                if r.status_code == 400 and isinstance(err, dict) and err.get("code") == "unsupported_parameter":
                    param = err.get("param")
                    msg = str(err.get("message") or "")
                    if (
                        self.max_completion_tokens is not None
                        and param in {"max_tokens", "max_completion_tokens"}
                        and ("max_tokens" in msg or "max_completion_tokens" in msg)
                    ):
                        alt = "max_completion_tokens" if param == "max_tokens" else "max_tokens"
                        payload.pop(param, None)
                        payload[alt] = int(self.max_completion_tokens)
                        r2 = await client.post(
                            url,
                            params=params,
                            headers={"api-key": self.api_key, "Content-Type": "application/json"},
                            json=payload,
                        )
                        if r2.status_code < 400:
                            data2 = r2.json()
                            _log_response(debug=self.debug, label=f"deployments/httpx deployment={deployment} (retry)", payload=data2)
                            return data2

                        _log_http_error("Azure OpenAI error (deployments)", r2)
                        r2.raise_for_status()

                _log_http_error("Azure OpenAI error (deployments)", r)
                r.raise_for_status()

            data = r.json()
            _log_response(debug=self.debug, label=f"deployments/httpx deployment={deployment}", payload=data)
            return data

    # ----------- response normalization -----------

    @staticmethod
    def _extract_text_from_chat(payload: Dict[str, Any]) -> str:
        return extract_chat_message_content(payload)

    def _normalize(self, raw_payload: Dict[str, Any], meta: Dict[str, Any]) -> Dict[str, Any]:
        """Normalize provider output to the canonical exampleapp.analysis.v2 schema.

        NOTE: Provider-agnostic normalization lives in essay_analysis_pipeline; this
        method is a thin wrapper kept for backward compatibility.
        """

        text = (self._extract_text_from_chat(raw_payload) or '').strip()
        out_lang = (meta.get('output_language') or 'en').strip().lower()

        def _log_preview(s: str) -> None:
            if self.debug:
                logger.warning(
                    'Azure OpenAI returned non-canonical content; using skeleton. content_preview=%s',
                    _truncate_str(s, 3000),
                )

        return normalize_model_output(
            content_text=text,
            output_language=out_lang,
            debug=bool(self.debug),
            log_preview=_log_preview,
        )

    # ----------- main entrypoint (implements AIProvider) -----------

    def _sanitize_result(self, result: dict, essay_text: str) -> dict:
        """Conservative cleanup so spans/counts are safe for UI highlighting.

        NOTE: Provider-agnostic sanitation lives in essay_analysis_pipeline; this
        method is a thin wrapper kept for backward compatibility.
        """

        try:
            def _log_info(msg: str, *args):
                if self.debug:
                    logger.info(msg, *args)

            return sanitize_result_for_ui(
                result=result,
                essay_text=essay_text,
                debug=bool(self.debug),
                log_info=_log_info,
            )
        except Exception:
            # Never fail analysis because of sanitizer
            logger.exception("Azure OpenAI: sanitizer failed; returning raw normalized output")
            return result


    async def analyze(
        self,
        *,
        text: str,
        version_id: str,
        prompt_context: Optional[Dict[str, Any]] = None,
        output_language: Optional[str] = None,
    ) -> Dict[str, Any]:
        target = self._select_target()
        messages = self._build_messages(
            text=text,
            version_id=version_id,
            prompt_context=prompt_context or {},
            output_language=output_language,
        )
        out_lang = output_language or (prompt_context or {}).get('output_language') or 'en'

        deployment = target.name
        try:
            payload = await self._sdk_deployments_chat(deployment=deployment, messages=messages)
            normalized = self._normalize(
                raw_payload=payload,
                meta={
                    'endpoint': 'deployments',
                    'deployment': deployment,
                    'model': deployment,
                    'via': 'sdk',
                    'output_language': out_lang,
                    'api_version': self.api_version,
                },
            )
            return self._sanitize_result(normalized, text)
        except Exception:
            logger.exception('Azure OpenAI SDK (deployments) failed; falling back to httpx. deployment=%s', deployment)
            payload = await self._httpx_deployments_chat(deployment=deployment, messages=messages)
            normalized = self._normalize(
                raw_payload=payload,
                meta={
                    'endpoint': 'deployments',
                    'deployment': deployment,
                    'model': deployment,
                    'via': 'httpx',
                    'output_language': out_lang,
                    'api_version': self.api_version,
                },
            )
            return self._sanitize_result(normalized, text)