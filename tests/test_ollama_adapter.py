import json

import httpx
import pytest

from providers.exceptions import (
    InvalidProviderRequestError,
    ProviderResponseError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    RateLimitError,
)
from providers.ollama import OllamaProvider
from providers.schemas import ChatMessage, ChatRequest


def make_request() -> ChatRequest:
    return ChatRequest(
        messages=[
            ChatMessage(role="system", content="Tu es un assistant technique."),
            ChatMessage(role="user", content="Explique OpenStack."),
        ]
    )


def success_handler(request: httpx.Request) -> httpx.Response:
    assert str(request.url) == "http://localhost:11434/api/chat"

    return httpx.Response(
        200,
        json={
            "model": "qwen2.5:3b",
            "message": {
                "role": "assistant",
                "content": "OpenStack est une plateforme de cloud.",
            },
            "done": True,
            "done_reason": "stop",
            "prompt_eval_count": 25,
            "eval_count": 12,
        },
    )


@pytest.mark.asyncio
async def test_ollama_success_response():
    transport = httpx.MockTransport(success_handler)

    async with httpx.AsyncClient(transport=transport) as client:
        provider = OllamaProvider(
            base_url="http://localhost:11434",
            model="qwen2.5:3b",
            client=client,
        )
        response = await provider.generate(make_request())

    assert response.provider == "ollama"
    assert response.model == "qwen2.5:3b"
    assert response.content == "OpenStack est une plateforme de cloud."
    assert response.usage.input_tokens == 25
    assert response.usage.output_tokens == 12
    assert response.usage.total_tokens == 37
    assert response.finish_reason == "stop"
    assert response.latency_ms >= 0


@pytest.mark.asyncio
async def test_ollama_sends_expected_payload():
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)

        assert payload["model"] == "qwen2.5:3b"
        assert payload["stream"] is False
        assert payload["messages"] == [
            {
                "role": "system",
                "content": "Tu es un assistant technique.",
            },
            {
                "role": "user",
                "content": "Explique OpenStack.",
            },
        ]

        return httpx.Response(
            200,
            json={
                "model": "qwen2.5:3b",
                "message": {"content": "OK"},
                "done": True,
            },
        )

    transport = httpx.MockTransport(handler)

    async with httpx.AsyncClient(transport=transport) as client:
        provider = OllamaProvider(client=client)
        response = await provider.generate(make_request())

    assert response.content == "OK"


@pytest.mark.asyncio
async def test_ollama_custom_generation_options():
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)

        assert payload["model"] == "llama3.2:3b"
        assert payload["options"]["temperature"] == 0.2
        assert payload["options"]["num_predict"] == 150

        return httpx.Response(
            200,
            json={
                "model": "llama3.2:3b",
                "message": {"content": "OK"},
                "done": True,
            },
        )

    transport = httpx.MockTransport(handler)

    async with httpx.AsyncClient(transport=transport) as client:
        provider = OllamaProvider(client=client)
        request = ChatRequest(
            messages=[ChatMessage(role="user", content="Bonjour")],
            model="llama3.2:3b",
            temperature=0.2,
            max_output_tokens=150,
        )
        response = await provider.generate(request)

    assert response.model == "llama3.2:3b"


@pytest.mark.asyncio
async def test_ollama_http_429():
    transport = httpx.MockTransport(lambda request: httpx.Response(429))

    async with httpx.AsyncClient(transport=transport) as client:
        provider = OllamaProvider(client=client)

        with pytest.raises(RateLimitError):
            await provider.generate(make_request())


@pytest.mark.asyncio
async def test_ollama_http_500():
    transport = httpx.MockTransport(lambda request: httpx.Response(500))

    async with httpx.AsyncClient(transport=transport) as client:
        provider = OllamaProvider(client=client)

        with pytest.raises(ProviderUnavailableError):
            await provider.generate(make_request())


@pytest.mark.asyncio
async def test_ollama_http_400():
    transport = httpx.MockTransport(lambda request: httpx.Response(400))

    async with httpx.AsyncClient(transport=transport) as client:
        provider = OllamaProvider(client=client)

        with pytest.raises(InvalidProviderRequestError):
            await provider.generate(make_request())


@pytest.mark.asyncio
async def test_ollama_invalid_json_response():
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            content=b"invalid-json",
        )
    )

    async with httpx.AsyncClient(transport=transport) as client:
        provider = OllamaProvider(client=client)

        with pytest.raises(ProviderResponseError):
            await provider.generate(make_request())


@pytest.mark.asyncio
async def test_ollama_invalid_response_structure():
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            json={"model": "qwen2.5:3b", "done": True},
        )
    )

    async with httpx.AsyncClient(transport=transport) as client:
        provider = OllamaProvider(client=client)

        with pytest.raises(ProviderResponseError):
            await provider.generate(make_request())


@pytest.mark.asyncio
async def test_ollama_timeout():
    async def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("Simulated timeout", request=request)

    transport = httpx.MockTransport(timeout_handler)

    async with httpx.AsyncClient(transport=transport) as client:
        provider = OllamaProvider(client=client)

        with pytest.raises(ProviderTimeoutError):
            await provider.generate(make_request())


@pytest.mark.asyncio
async def test_ollama_connection_error():
    async def error_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Simulated connection error", request=request)

    transport = httpx.MockTransport(error_handler)

    async with httpx.AsyncClient(transport=transport) as client:
        provider = OllamaProvider(client=client)

        with pytest.raises(ProviderUnavailableError):
            await provider.generate(make_request())


def test_ollama_provider_identifier():
    provider = OllamaProvider()

    assert provider.provider_id == "ollama"


@pytest.mark.asyncio
async def test_ollama_does_not_close_injected_client():
    transport = httpx.MockTransport(success_handler)

    async with httpx.AsyncClient(transport=transport) as client:
        provider = OllamaProvider(client=client)

        await provider.close()

        assert not client.is_closed
