import time
from typing import Any
from urllib.parse import quote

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
from security.secrets import get_provider_secret


class GeminiProvider(BaseProvider):
    """Adaptateur Google Gemini utilisant HTTPX asynchrone."""

    API_URL = "https://generativelanguage.googleapis.com/v1beta/models"

    DEFAULT_MODEL = "gemini-2.5-flash"

    def __init__(
        self,
        api_key: str | None = None,
        *,
        timeout: float | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        settings = get_settings()

        self._api_key = api_key or get_provider_secret("gemini")
        self._timeout = timeout or settings.request_timeout_seconds
        self._client = client

    @property
    def provider_id(self) -> str:
        return "gemini"

    async def generate(self, request: ChatRequest) -> ChatResponse:
        if not self._api_key:
            raise AuthenticationError(
                "Clé API Gemini absente.",
                self.provider_id,
            )

        model = request.model or self.DEFAULT_MODEL
        encoded_model = quote(model, safe="-._")
        url = f"{self.API_URL}/{encoded_model}:generateContent"

        contents: list[dict[str, Any]] = []
        system_messages: list[str] = []

        for message in request.messages:
            if message.role == "system":
                system_messages.append(message.content)
                continue

            role = "model" if message.role == "assistant" else "user"

            contents.append(
                {
                    "role": role,
                    "parts": [{"text": message.content}],
                }
            )

        if not contents:
            raise InvalidProviderRequestError(
                "La requête Gemini doit contenir au moins un message utilisateur ou assistant.",
                self.provider_id,
            )

        payload: dict[str, Any] = {
            "contents": contents,
        }

        if system_messages:
            payload["systemInstruction"] = {
                "parts": [{"text": "\n\n".join(system_messages)}],
            }

        generation_config: dict[str, Any] = {}

        if request.temperature is not None:
            generation_config["temperature"] = request.temperature

        if request.max_output_tokens is not None:
            generation_config["maxOutputTokens"] = request.max_output_tokens

        if generation_config:
            payload["generationConfig"] = generation_config

        headers = {
            "x-goog-api-key": self._api_key,
            "Content-Type": "application/json",
        }

        start = time.perf_counter()

        try:
            if self._client is None:
                async with httpx.AsyncClient(timeout=self._timeout) as client:
                    response = await client.post(
                        url,
                        headers=headers,
                        json=payload,
                    )
            else:
                response = await self._client.post(
                    url,
                    headers=headers,
                    json=payload,
                )

            self._raise_for_status(response)
            data = response.json()

        except httpx.TimeoutException as exc:
            raise ProviderTimeoutError(
                "Délai d'attente Gemini dépassé.",
                self.provider_id,
            ) from exc

        except httpx.RequestError as exc:
            raise ProviderUnavailableError(
                "Communication avec Gemini impossible.",
                self.provider_id,
            ) from exc

        except ValueError as exc:
            raise ProviderResponseError(
                "Réponse JSON Gemini invalide.",
                self.provider_id,
            ) from exc

        latency_ms = (time.perf_counter() - start) * 1000

        try:
            if not isinstance(data, dict):
                raise TypeError("Réponse Gemini invalide.")

            candidates = data["candidates"]
            candidate = candidates[0]
            response_content = candidate["content"]
            parts = response_content["parts"]

            text_parts = [
                part["text"]
                for part in parts
                if isinstance(part, dict) and isinstance(part.get("text"), str)
            ]

            if not text_parts:
                raise TypeError("Aucun contenu textuel dans la réponse Gemini.")

            content = "".join(text_parts)

            usage_data = data.get("usageMetadata")
            usage = None

            if usage_data is not None:
                usage = TokenUsage(
                    input_tokens=usage_data.get("promptTokenCount"),
                    output_tokens=usage_data.get("candidatesTokenCount"),
                    total_tokens=usage_data.get("totalTokenCount"),
                )

            return ChatResponse(
                provider=self.provider_id,
                model=data.get("modelVersion", model),
                content=content,
                usage=usage,
                latency_ms=latency_ms,
                finish_reason=candidate.get("finishReason"),
                request_id=(
                    response.headers.get("x-goog-request-id")
                    or response.headers.get("x-request-id")
                ),
            )

        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise ProviderResponseError(
                "Structure de réponse Gemini inexploitable.",
                self.provider_id,
            ) from exc

    def _raise_for_status(self, response: httpx.Response) -> None:
        status = response.status_code

        if status in (401, 403):
            raise AuthenticationError(
                "Authentification Gemini refusée.",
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
                "Limite de consommation ou de requêtes Gemini atteinte.",
                self.provider_id,
                retry_after_seconds=retry_seconds,
            )

        if status >= 500:
            raise ProviderUnavailableError(
                f"Gemini indisponible (HTTP {status}).",
                self.provider_id,
                status_code=status,
            )

        if status >= 400:
            raise InvalidProviderRequestError(
                f"Requête Gemini refusée (HTTP {status}).",
                self.provider_id,
                status_code=status,
            )
