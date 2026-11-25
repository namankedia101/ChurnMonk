"""Provider-agnostic LLM client with retry, prompt versioning, and telemetry.

Supports:
  - gemini : Google Gemini REST API (uses GEMINI_API_KEY)
  - openai : OpenAI Chat Completions REST API (uses OPENAI_API_KEY)
  - groq   : Groq OpenAI-compatible REST API (uses GROQ_API_KEY)
  - mock   : Deterministic local grounded fallback (zero API cost; CI-safe)

Logs prompt version, token counts, latency, and estimated USD cost per call
into `artifacts/genai_telemetry.jsonl` for GenAI observability.
"""

from __future__ import annotations

import json
import logging
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from churnmonk.config import AppConfig, get_config

logger = logging.getLogger("churnmonk.genai.client")

# Approximate public pricing in USD per 1M tokens (used for cost monitoring estimates)
_PRICE_PER_1M_TOKENS: dict[str, tuple[float, float]] = {
    "gemini": (0.15, 0.60),
    "openai": (0.15, 0.60),
    "groq": (0.05, 0.08),
    "mock": (0.0, 0.0),
}


@dataclass(frozen=True)
class LLMResponse:
    """Standardized response payload with full observability metadata."""

    text: str
    provider: str
    model_name: str
    prompt_version: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    estimated_cost_usd: float
    used_fallback: bool
    timestamp_utc: str


def _estimate_tokens(text: str) -> int:
    return max(1, int(round(len(text) / 4.0)))


def _estimate_cost(provider: str, in_tokens: int, out_tokens: int) -> float:
    in_rate, out_rate = _PRICE_PER_1M_TOKENS.get(provider, (0.0, 0.0))
    return round((in_tokens * in_rate + out_tokens * out_rate) / 1_000_000.0, 7)


def _post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout_sec: int = 30,
    max_retries: int = 2,
) -> dict[str, Any]:
    """Perform an HTTPS JSON POST with exponential backoff on transient errors."""
    body = json.dumps(payload).encode("utf-8")
    last_err: Exception | None = None

    for attempt in range(max_retries + 1):
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as exc:
            last_err = exc
            if isinstance(exc, urllib.error.HTTPError) and exc.code in (400, 401, 403, 404):
                raise
            if attempt < max_retries:
                time.sleep(1.5 * (attempt + 1))

    assert last_err is not None
    raise last_err


class LLMClient:
    """Configurable LLM client with structured-JSON support and JSONL telemetry."""

    def __init__(
        self,
        config: AppConfig | None = None,
        provider_override: str | None = None,
        telemetry_path: Path | None = None,
    ) -> None:
        self.cfg = config or get_config()
        self.provider = (provider_override or self.cfg.genai.provider).lower()
        self.model_name = self.cfg.genai.model_name
        self.temperature = self.cfg.genai.temperature
        self.max_tokens = self.cfg.genai.max_tokens
        self.telemetry_path = telemetry_path or (
            self.cfg.paths.artifacts_dir / "genai_telemetry.jsonl"
        )

    def _get_api_key(self) -> str | None:
        secret = None
        if self.provider == "gemini":
            secret = self.cfg.env.gemini_api_key
        elif self.provider == "openai":
            secret = self.cfg.env.openai_api_key
        elif self.provider == "groq":
            secret = self.cfg.env.groq_api_key

        if secret is None:
            return None
        val = secret.get_secret_value().strip()
        if not val or val.startswith("your_") or val.endswith("_here"):
            return None
        return val

    def has_live_credentials(self) -> bool:
        return self.provider in ("gemini", "openai", "groq") and self._get_api_key() is not None

    def _call_gemini(
        self,
        api_key: str,
        system_prompt: str,
        user_prompt: str,
        json_mode: bool,
    ) -> tuple[str, int, int]:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model_name}:generateContent?key={api_key}"
        )
        gen_cfg: dict[str, Any] = {
            "temperature": self.temperature,
            "maxOutputTokens": self.max_tokens,
        }
        if json_mode:
            gen_cfg["responseMimeType"] = "application/json"

        payload: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": gen_cfg,
        }
        data = _post_json(url, payload, headers={"Content-Type": "application/json"})
        text = data["candidates"][0]["content"]["parts"][0]["text"]
        usage = data.get("usageMetadata", {})
        in_tok = int(usage.get("promptTokenCount", _estimate_tokens(system_prompt + user_prompt)))
        out_tok = int(usage.get("candidatesTokenCount", _estimate_tokens(text)))
        return text, in_tok, out_tok

    def _call_openai_compatible(
        self,
        endpoint: str,
        api_key: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
        json_mode: bool,
    ) -> tuple[str, int, int]:
        payload: dict[str, Any] = {
            "model": model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        }
        data = _post_json(endpoint, payload, headers=headers)
        text = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        in_tok = int(usage.get("prompt_tokens", _estimate_tokens(system_prompt + user_prompt)))
        out_tok = int(usage.get("completion_tokens", _estimate_tokens(text)))
        return text, in_tok, out_tok

    def _record_telemetry(self, resp: LLMResponse, task_name: str) -> None:
        try:
            self.telemetry_path.parent.mkdir(parents=True, exist_ok=True)
            entry = asdict(resp)
            entry.pop("text", None)
            entry["task_name"] = task_name
            with self.telemetry_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry) + "\n")
        except Exception as exc:
            logger.warning("Failed to append GenAI telemetry: %s", exc)

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        prompt_version: str,
        task_name: str,
        fallback_text: str,
        json_mode: bool = False,
    ) -> LLMResponse:
        """Generate text from configured provider, falling back cleanly if offline/unconfigured."""
        t0 = time.perf_counter()
        api_key = self._get_api_key()
        used_fallback = False
        active_provider = self.provider
        active_model = self.model_name

        if self.provider == "mock" or api_key is None:
            if self.provider != "mock":
                logger.info(
                    "No live API key for provider=%s; using deterministic grounded fallback.",
                    self.provider,
                )
            text = fallback_text
            in_tok = _estimate_tokens(system_prompt + user_prompt)
            out_tok = _estimate_tokens(text)
            used_fallback = True
            active_provider = "mock"
            active_model = "grounded-local-fallback"
        else:
            try:
                if self.provider == "gemini":
                    text, in_tok, out_tok = self._call_gemini(
                        api_key, system_prompt, user_prompt, json_mode
                    )
                elif self.provider == "openai":
                    text, in_tok, out_tok = self._call_openai_compatible(
                        "https://api.openai.com/v1/chat/completions",
                        api_key,
                        self.model_name,
                        system_prompt,
                        user_prompt,
                        json_mode,
                    )
                elif self.provider == "groq":
                    text, in_tok, out_tok = self._call_openai_compatible(
                        "https://api.groq.com/openai/v1/chat/completions",
                        api_key,
                        self.model_name,
                        system_prompt,
                        user_prompt,
                        json_mode,
                    )
                else:
                    raise ValueError(f"Unsupported provider: {self.provider}")
            except Exception as exc:
                logger.warning(
                    "Live LLM call failed (%s); falling back to grounded local response.", exc
                )
                text = fallback_text
                in_tok = _estimate_tokens(system_prompt + user_prompt)
                out_tok = _estimate_tokens(text)
                used_fallback = True
                active_provider = "mock"
                active_model = "grounded-local-fallback"

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        resp = LLMResponse(
            text=text,
            provider=active_provider,
            model_name=active_model,
            prompt_version=prompt_version,
            input_tokens=in_tok,
            output_tokens=out_tok,
            latency_ms=latency_ms,
            estimated_cost_usd=_estimate_cost(active_provider, in_tok, out_tok),
            used_fallback=used_fallback,
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
        )
        self._record_telemetry(resp, task_name=task_name)
        return resp
