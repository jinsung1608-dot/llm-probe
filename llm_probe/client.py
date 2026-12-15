"""HTTP client helpers for probing OpenAI-compatible LLM endpoints."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any


@dataclass
class ProbeResult:
    base_url: str
    models_ok: bool
    models: list[str]
    models_latency_ms: float | None
    chat_ok: bool | None = None
    chat_latency_ms: float | None = None
    completion_tokens: int | None = None
    tokens_per_sec: float | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "base_url": self.base_url,
            "models_ok": self.models_ok,
            "models": self.models,
            "models_latency_ms": self.models_latency_ms,
            "chat_ok": self.chat_ok,
            "chat_latency_ms": self.chat_latency_ms,
            "completion_tokens": self.completion_tokens,
            "tokens_per_sec": self.tokens_per_sec,
            "error": self.error,
        }


def _request_json(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    api_key: str | None = None,
    timeout: float = 10.0,
) -> tuple[dict[str, Any], float]:
    headers = {"Accept": "application/json"}
    data: bytes | None = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload).encode("utf-8")
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    start = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return json.loads(raw), elapsed_ms


def probe_endpoint(
    base_url: str,
    *,
    model: str | None = None,
    prompt: str | None = None,
    api_key: str | None = None,
    timeout: float = 10.0,
) -> ProbeResult:
    normalized = base_url.rstrip("/")
    try:
        models_data, models_ms = _request_json(
            f"{normalized}/models", api_key=api_key, timeout=timeout
        )
        models = [
            str(item["id"])
            for item in models_data.get("data", [])
            if isinstance(item, dict) and "id" in item
        ]
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, ValueError) as exc:
        return ProbeResult(
            base_url=normalized,
            models_ok=False,
            models=[],
            models_latency_ms=None,
            error=str(exc),
        )

    result = ProbeResult(
        base_url=normalized,
        models_ok=True,
        models=models,
        models_latency_ms=round(models_ms, 2),
    )

    target_model = model or (models[0] if prompt and models else None)
    if prompt and target_model:
        try:
            chat_data, chat_ms = _request_json(
                f"{normalized}/chat/completions",
                method="POST",
                payload={
                    "model": target_model,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 64,
                },
                api_key=api_key,
                timeout=timeout,
            )
            usage = chat_data.get("usage") or {}
            comp_tokens = usage.get("completion_tokens")
            tps = (
                round(comp_tokens / (chat_ms / 1000.0), 2)
                if isinstance(comp_tokens, int) and chat_ms > 0
                else None
            )
            result.chat_ok = True
            result.chat_latency_ms = round(chat_ms, 2)
            result.completion_tokens = comp_tokens if isinstance(comp_tokens, int) else None
            result.tokens_per_sec = tps
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, ValueError) as exc:
            result.chat_ok = False
            result.error = str(exc)

    return result
