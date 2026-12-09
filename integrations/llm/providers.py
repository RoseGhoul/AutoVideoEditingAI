"""Zero-SDK HTTP/JSON adapters for local Ollama, Gemini, OpenAI-compatible, and Anthropic APIs."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any
from urllib.parse import urlparse

from pydantic import BaseModel, Field

from core.config import StoryDirectorConfig
from integrations.llm.base import LlmError, LlmProvider, LlmResponse, extract_json_object


class OllamaStatus(BaseModel):
    running: bool = False
    base_url: str = "http://127.0.0.1:11434"
    models: list[str] = Field(default_factory=list)
    error: str | None = None


def _is_localhost_url(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host in ("127.0.0.1", "localhost", "::1")


def _http_post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout_seconds: int = 90,
) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url=url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw)
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")[:300]
        raise LlmError(f"HTTP {exc.code} from LLM endpoint: {err_body}") from exc
    except urllib.error.URLError as exc:
        raise LlmError(f"Network error contacting LLM endpoint: {exc.reason}") from exc
    except json.JSONDecodeError as exc:
        raise LlmError(f"Non-JSON response from LLM endpoint: {exc}") from exc


def probe_ollama(base_url: str = "http://127.0.0.1:11434", timeout_seconds: int = 3) -> OllamaStatus:
    """Check whether a local Ollama server is reachable and list pulled models."""
    cleaned = base_url.rstrip("/")
    url = f"{cleaned}/api/tags"
    req = urllib.request.Request(url=url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        models = [
            str(m.get("name") or "")
            for m in (data.get("models") or [])
            if isinstance(m, dict) and m.get("name")
        ]
        return OllamaStatus(running=True, base_url=cleaned, models=models, error=None)
    except Exception as exc:
        return OllamaStatus(
            running=False,
            base_url=cleaned,
            models=[],
            error=f"Ollama not reachable at {cleaned}: {exc}",
        )


class OllamaProvider(LlmProvider):
    """100% local LLM provider via Ollama native `/api/chat` JSON mode (allowed in `local_only`)."""

    name = "ollama"
    is_local = True

    def __init__(
        self,
        model: str = "qwen2.5:3b",
        base_url: str = "http://127.0.0.1:11434",
        timeout_seconds: int = 120,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.is_local = _is_localhost_url(self.base_url)

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
    ) -> LlmResponse:
        payload = {
            "model": self.model,
            "format": "json",
            "stream": False,
            "options": {"temperature": temperature},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        data = _http_post_json(
            url=f"{self.base_url}/api/chat",
            payload=payload,
            headers={"Content-Type": "application/json"},
            timeout_seconds=self.timeout_seconds,
        )
        text = str((data.get("message") or {}).get("content") or "")
        return LlmResponse(
            provider=self.name,
            model=self.model,
            is_local=self.is_local,
            raw_text=text,
            parsed_json=extract_json_object(text),
        )


class GeminiProvider(LlmProvider):
    """Google Gemini REST API adapter (uses `GEMINI_API_KEY`; never logs credentials)."""

    name = "gemini"
    is_local = False

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-2.5-flash",
        timeout_seconds: int = 90,
    ) -> None:
        self._api_key = api_key
        self.model = model
        self.timeout_seconds = timeout_seconds

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
    ) -> LlmResponse:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent"
        )
        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": temperature,
                "responseMimeType": "application/json",
            },
        }
        data = _http_post_json(
            url=url,
            payload=payload,
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": self._api_key,
            },
            timeout_seconds=self.timeout_seconds,
        )
        candidates = data.get("candidates") or []
        parts = ((candidates[0].get("content") or {}).get("parts") or []) if candidates else []
        text = str(parts[0].get("text") or "") if parts else ""
        return LlmResponse(
            provider=self.name,
            model=self.model,
            is_local=False,
            raw_text=text,
            parsed_json=extract_json_object(text),
        )


class OpenAICompatibleProvider(LlmProvider):
    """OpenAI (or OpenAI-compatible local/cloud endpoint) JSON-mode adapter."""

    name = "openai"

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
        timeout_seconds: int = 90,
    ) -> None:
        self._api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.is_local = _is_localhost_url(self.base_url)

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
    ) -> LlmResponse:
        payload = {
            "model": self.model,
            "temperature": temperature,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        data = _http_post_json(
            url=f"{self.base_url}/chat/completions",
            payload=payload,
            headers=headers,
            timeout_seconds=self.timeout_seconds,
        )
        choices = data.get("choices") or []
        text = str((choices[0].get("message") or {}).get("content") or "") if choices else ""
        return LlmResponse(
            provider=self.name,
            model=self.model,
            is_local=self.is_local,
            raw_text=text,
            parsed_json=extract_json_object(text),
        )


class AnthropicProvider(LlmProvider):
    """Anthropic Messages API adapter (uses `ANTHROPIC_API_KEY`; never logs credentials)."""

    name = "anthropic"
    is_local = False

    def __init__(
        self,
        api_key: str,
        model: str = "claude-3-5-haiku-latest",
        timeout_seconds: int = 90,
    ) -> None:
        self._api_key = api_key
        self.model = model
        self.timeout_seconds = timeout_seconds

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
    ) -> LlmResponse:
        payload = {
            "model": self.model,
            "max_tokens": 4096,
            "temperature": temperature,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
        }
        data = _http_post_json(
            url="https://api.anthropic.com/v1/messages",
            payload=payload,
            headers={
                "Content-Type": "application/json",
                "x-api-key": self._api_key,
                "anthropic-version": "2023-06-01",
            },
            timeout_seconds=self.timeout_seconds,
        )
        content = data.get("content") or []
        text = str(content[0].get("text") or "") if content else ""
        return LlmResponse(
            provider=self.name,
            model=self.model,
            is_local=False,
            raw_text=text,
            parsed_json=extract_json_object(text),
        )


def create_llm_provider(
    cfg: StoryDirectorConfig,
    privacy_mode: str,
    provider_override: str | None = None,
    model_override: str | None = None,
    env: dict[str, str] | None = None,
    ollama_status_override: OllamaStatus | None = None,
) -> tuple[LlmProvider | None, str | None]:
    """Instantiate the requested LLM provider while enforcing privacy and availability guardrails.

    Returns `(provider, fallback_notice)`. When `provider` is `None`, the caller uses the
    deterministic offline Story Director cleanly.
    """
    source_env = dict(os.environ) if env is None else dict(env)
    provider_name = (provider_override or cfg.provider or "offline").strip().lower()
    requested_model = (model_override or cfg.model or "").strip()

    if provider_name == "offline":
        return None, None

    if provider_name == "ollama":
        base_url = cfg.ollama_base_url
        if not _is_localhost_url(base_url) and privacy_mode == "local_only":
            return (
                None,
                f"Remote Ollama endpoint '{base_url}' blocked by privacy policy (data_egress_mode='local_only'); "
                "using deterministic offline Story Director.",
            )
        status = (
            ollama_status_override
            if ollama_status_override is not None
            else probe_ollama(base_url)
        )
        if not status.running:
            return (
                None,
                f"Local Ollama server not reachable at {base_url}. Install/start Ollama "
                f"and run `ollama pull {requested_model or cfg.ollama_default_model}` "
                "(tip: set `OLLAMA_MODELS=D:\\OllamaModels` to keep C: free). "
                "Falling back to deterministic offline Story Director.",
            )
        chosen_model = requested_model or cfg.ollama_default_model
        if status.models and chosen_model not in status.models:
            # Match prefix (e.g., qwen2.5:3b vs qwen2.5:3b-instruct) or fall back to first local model
            prefix_match = next((m for m in status.models if m.startswith(chosen_model)), None)
            chosen_model = prefix_match or status.models[0]
        elif not status.models:
            return (
                None,
                f"Ollama is running at {base_url} but no models are pulled yet "
                f"(run `ollama pull {chosen_model}`). Falling back to deterministic offline Story Director.",
            )
        return (
            OllamaProvider(
                model=chosen_model,
                base_url=base_url,
                timeout_seconds=cfg.timeout_seconds,
            ),
            None,
        )

    # Cloud providers require explicit opt-in privacy mode (localhost OpenAI-compatible servers are local)
    is_local_openai = provider_name == "openai" and _is_localhost_url(cfg.openai_base_url)
    if privacy_mode == "local_only" and not is_local_openai:
        return (
            None,
            f"Cloud LLM provider '{provider_name}' blocked by privacy policy "
            "(data_egress_mode='local_only'). Set privacy.data_egress_mode='transcript_only' "
            "or use `--provider ollama` for 100% local LLM directing. "
            "Falling back to deterministic offline Story Director.",
        )

    if provider_name == "gemini":
        key = source_env.get("GEMINI_API_KEY", "").strip()
        if not key:
            return None, "GEMINI_API_KEY not set; falling back to deterministic offline Story Director."
        return (
            GeminiProvider(
                api_key=key,
                model=requested_model or "gemini-2.5-flash",
                timeout_seconds=cfg.timeout_seconds,
            ),
            None,
        )

    if provider_name == "openai":
        key = source_env.get("OPENAI_API_KEY", "").strip()
        if not key and not _is_localhost_url(cfg.openai_base_url):
            return None, "OPENAI_API_KEY not set; falling back to deterministic offline Story Director."
        return (
            OpenAICompatibleProvider(
                api_key=key,
                model=requested_model or "gpt-4o-mini",
                base_url=cfg.openai_base_url,
                timeout_seconds=cfg.timeout_seconds,
            ),
            None,
        )

    if provider_name == "anthropic":
        key = source_env.get("ANTHROPIC_API_KEY", "").strip()
        if not key:
            return None, "ANTHROPIC_API_KEY not set; falling back to deterministic offline Story Director."
        return (
            AnthropicProvider(
                api_key=key,
                model=requested_model or "claude-3-5-haiku-latest",
                timeout_seconds=cfg.timeout_seconds,
            ),
            None,
        )

    return None, f"Unknown LLM provider '{provider_name}'; falling back to deterministic offline Story Director."
