"""Base LLM provider protocol and safe JSON extraction utilities."""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, Field


class LlmError(RuntimeError):
    """Raised when an LLM provider request fails or returns unparseable output."""


class LlmResponse(BaseModel):
    provider: str
    model: str
    is_local: bool = False
    raw_text: str
    parsed_json: dict[str, Any] = Field(default_factory=dict)


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Extract a JSON object from raw LLM text, tolerating Markdown code fences."""
    cleaned = (raw_text or "").strip()
    if not cleaned:
        raise LlmError("LLM returned empty response.")

    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL | re.IGNORECASE)
    candidate = fence_match.group(1) if fence_match else cleaned

    if not candidate.startswith("{"):
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start != -1 and end > start:
            candidate = candidate[start : end + 1]

    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise LlmError(f"LLM returned invalid JSON: {exc}") from exc

    if not isinstance(parsed, dict):
        raise LlmError("Expected a JSON object from LLM response.")
    return parsed


class LlmProvider(ABC):
    """Model-agnostic structured JSON completion interface."""

    name: str = "base"
    model: str = ""
    is_local: bool = False

    @abstractmethod
    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
    ) -> LlmResponse:
        """Send prompts and return a validated JSON object response."""
