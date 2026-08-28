from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import requests


@dataclass(frozen=True)
class ModelResult:
    content: str
    finish_reason: str | None
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    raw_response: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class OpenAICompatibleClient:
    """Minimal client for a local OpenAI-compatible /chat/completions endpoint."""

    def __init__(
        self,
        server_url: str,
        *,
        timeout_seconds: int = 300,
        api_key: str | None = None,
    ) -> None:
        self.server_url = server_url
        self.timeout_seconds = timeout_seconds
        self.api_key = api_key

    def chat(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
    ) -> ModelResult:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        response = requests.post(
            self.server_url,
            headers=headers,
            json=payload,
            timeout=self.timeout_seconds,
        )
        response.raise_for_status()
        data = response.json()

        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError(f"Model response contained no choices: {data}")

        choice = choices[0]
        message = choice.get("message") or {}
        content = message.get("content")
        if content is None:
            content = ""

        usage = data.get("usage") or {}
        return ModelResult(
            content=str(content),
            finish_reason=choice.get("finish_reason"),
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            total_tokens=usage.get("total_tokens"),
            raw_response=data,
        )
