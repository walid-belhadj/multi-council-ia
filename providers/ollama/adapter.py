import time
from typing import Any

import httpx

from config.settings import get_settings
from providers.base import BaseProvider
from providers.exceptions import (
    InvalidProviderRequestError,
    ProviderResponseError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    RateLimitError,
)
from providers.schemas import ChatRequest, ChatResponse, TokenUsage


class OllamaProvider(BaseProvider):
    """Adaptateur Ollama utilisant HTTPX asynchrone."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        model: str | None = None,
        timeout: float | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        settings = get_settings()

        self._base_url = (base_url or settings.ollama_base_url).rstrip("/")
        self._model = model or settings.ollama_default_model
        self._timeout = timeout or settings.ollama_timeout_seconds
        self._client = client
        self._owns_client = client is None

    @property
    def provider_id(self) -> str:
        return "ollama"

    async def generate(self, request: ChatRequest) -> ChatResponse:
        payload: dict[str, Any] = {
            "model": request.model or self._model,
            "messages": [message.model_dump() for message in request.messages],
            "stream": False,
        }

        options: dict[str, Any] = {}

        if request.temperature is not None:
            options["temperature"] = request.temperature

        if request.max_output_tokens is not None:
            options["num_predict"] = request.max_output_tokens

        if options:
            payload["options"] = options

        start = time.perf_counter()

        try:
            if self._client is None:
                async with httpx.AsyncClient(timeout=self._timeout) as client:
                    response = await client.post(
                        f"{self._base_url}/api/chat",
                        json=payload,
                    )
            else:
                response = await self._client.post(
                    f"{self._base_url}/api/chat",
                    json=payload,
                )

            self._raise_for_status(response)
            data = response.json()

        except httpx.TimeoutException as exc:
            raise ProviderTimeoutError(
                "Délai d'attente Ollama dépassé.",
                self.provider_id,
            ) from exc

        except httpx.RequestError as exc:
            raise ProviderUnavailableError(
                "Communication avec Ollama impossible.",
                self.provider_id,
            ) from exc

        except ValueError as exc:
            raise ProviderResponseError(
                "Réponse JSON Ollama invalide.",
                self.provider_id,
            ) from exc

        latency_ms = (time.perf_counter() - start) * 1000

        try:
            message = data["message"]
            content = message["content"]

            if not isinstance(content, str):
                raise TypeError("Contenu de réponse invalide.")

            usage = None

            if data.get("prompt_eval_count") is not None or data.get("eval_count") is not None:
                input_tokens = data.get("prompt_eval_count")
                output_tokens = data.get("eval_count")

                usage = TokenUsage(
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    total_tokens=(
                        input_tokens + output_tokens
                        if input_tokens is not None and output_tokens is not None
                        else None
                    ),
                )

            return ChatResponse(
                provider=self.provider_id,
                model=data.get("model", payload["model"]),
                content=content,
                usage=usage,
                latency_ms=latency_ms,
                finish_reason=data.get("done_reason"),
            )

        except (KeyError, TypeError, ValueError) as exc:
            raise ProviderResponseError(
                "Structure de réponse Ollama inexploitable.",
                self.provider_id,
            ) from exc

    def _raise_for_status(self, response: httpx.Response) -> None:
        status = response.status_code

        if status == 429:
            raise RateLimitError(
                "Limite de requêtes Ollama atteinte.",
                self.provider_id,
            )

        if status >= 500:
            raise ProviderUnavailableError(
                f"Ollama indisponible (HTTP {status}).",
                self.provider_id,
                status_code=status,
            )

        if status >= 400:
            raise InvalidProviderRequestError(
                f"Requête Ollama refusée (HTTP {status}).",
                self.provider_id,
                status_code=status,
            )

    async def close(self) -> None:
        if self._owns_client and self._client is not None:
            await self._client.aclose()
            self._client = None
