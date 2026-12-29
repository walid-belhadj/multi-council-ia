import time
from typing import Any

import httpx

from config.settings import get_settings
from providers.base import BaseProvider
from providers.exceptions import (
    AuthenticationError,
    InvalidProviderRequestError,
    ProviderResponseError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    RateLimitError,
)
from providers.schemas import ChatRequest, ChatResponse, TokenUsage
from security.redaction import redact_text
from security.secrets import get_provider_secret


class OpenAIProvider(BaseProvider):
    """Adaptateur OpenAI utilisant HTTPX asynchrone."""

    API_URL = "https://api.openai.com/v1/chat/completions"

    def __init__(
        self,
        api_key: str | None = None,
        *,
        timeout: float | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        settings = get_settings()

        self._api_key = api_key or get_provider_secret("openai")
        self._timeout = timeout or settings.request_timeout_seconds
        self._client = client
        self._owns_client = client is None

    @property
    def provider_id(self) -> str:
        return "openai"

    async def generate(self, request: ChatRequest) -> ChatResponse:
        if not self._api_key:
            raise AuthenticationError(
                "Clé API OpenAI absente.",
                self.provider_id,
            )

        payload: dict[str, Any] = {
            "model": request.model or "gpt-4.1-mini",
            "messages": [message.model_dump() for message in request.messages],
        }

        if request.temperature is not None:
            payload["temperature"] = request.temperature

        if request.max_output_tokens is not None:
            payload["max_completion_tokens"] = request.max_output_tokens

        start = time.perf_counter()

        try:
            if self._client is None:
                async with httpx.AsyncClient(timeout=self._timeout) as client:
                    response = await client.post(
                        self.API_URL,
                        headers={
                            "Authorization": f"Bearer {self._api_key}",
                            "Content-Type": "application/json",
                        },
                        json=payload,
                    )
            else:
                response = await self._client.post(
                    self.API_URL,
                    headers={
                        "Authorization": f"Bearer {self._api_key}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                )

            self._raise_for_status(response)
            data = response.json()

        except httpx.TimeoutException as exc:
            raise ProviderTimeoutError(
                "Délai d'attente OpenAI dépassé.",
                self.provider_id,
            ) from exc

        except httpx.RequestError as exc:
            raise ProviderUnavailableError(
                "Communication avec OpenAI impossible.",
                self.provider_id,
            ) from exc

        except ValueError as exc:
            raise ProviderResponseError(
                "Réponse JSON OpenAI invalide.",
                self.provider_id,
            ) from exc

        latency_ms = (time.perf_counter() - start) * 1000

        try:
            choice = data["choices"][0]
            message = choice["message"]
            content = message["content"]

            if not isinstance(content, str):
                raise TypeError("Contenu de réponse invalide.")

            usage_data = data.get("usage")
            usage = None

            if usage_data is not None:
                usage = TokenUsage(
                    input_tokens=usage_data.get("prompt_tokens"),
                    output_tokens=usage_data.get("completion_tokens"),
                    total_tokens=usage_data.get("total_tokens"),
                )

            return ChatResponse(
                provider=self.provider_id,
                model=data["model"],
                content=content,
                usage=usage,
                latency_ms=latency_ms,
                finish_reason=choice.get("finish_reason"),
                request_id=response.headers.get("x-request-id"),
            )

        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise ProviderResponseError(
                "Structure de réponse OpenAI inexploitable.",
                self.provider_id,
            ) from exc

    def _raise_for_status(self, response: httpx.Response) -> None:
        status = response.status_code

        if status == 401:
            raise AuthenticationError(
                "Authentification OpenAI refusée.",
                self.provider_id,
                status_code=status,
            )

        if status == 429:
            retry_after = response.headers.get("retry-after")

            try:
                retry_seconds = float(retry_after) if retry_after else None
            except ValueError:
                retry_seconds = None

            raise RateLimitError(
                "Limite de consommation ou de requêtes OpenAI atteinte.",
                self.provider_id,
                retry_after_seconds=retry_seconds,
            )

        if status >= 500:
            raise ProviderUnavailableError(
                f"OpenAI indisponible (HTTP {status}).",
                self.provider_id,
                status_code=status,
            )

        if status >= 400:
            raise InvalidProviderRequestError(
                redact_text(f"Requête OpenAI refusée (HTTP {status})."),
                self.provider_id,
                status_code=status,
            )

    async def close(self) -> None:
        if self._owns_client and self._client is not None:
            await self._client.aclose()
            self._client = None
