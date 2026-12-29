import json

import httpx
import pytest

from providers.exceptions import (
    AuthenticationError,
    InvalidProviderRequestError,
    ProviderResponseError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    RateLimitError,
)
from providers.gemini.adapter import GeminiProvider
from providers.schemas import ChatMessage, ChatRequest

FAKE_API_KEY = "FAUSSE_CLE_GEMINI_TEST"


def make_request(**kwargs) -> ChatRequest:
    defaults = {
        "messages": [
            ChatMessage(role="user", content="Bonjour"),
        ],
    }
    defaults.update(kwargs)
    return ChatRequest(**defaults)


def success_handler(request: httpx.Request) -> httpx.Response:
    assert request.headers["x-goog-api-key"] == FAKE_API_KEY
    assert request.url.path.endswith(":generateContent")

    return httpx.Response(
        200,
        headers={"x-goog-request-id": "gemini-test-123"},
        json={
            "modelVersion": "gemini-2.5-flash",
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [{"text": "Bonjour !"}],
                    },
                    "finishReason": "STOP",
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 10,
                "candidatesTokenCount": 5,
                "totalTokenCount": 15,
            },
        },
    )


@pytest.mark.asyncio
async def test_gemini_success_response():
    transport = httpx.MockTransport(success_handler)

    async with httpx.AsyncClient(transport=transport) as client:
        provider = GeminiProvider(
            api_key=FAKE_API_KEY,
            client=client,
        )
        response = await provider.generate(make_request())

    assert response.provider == "gemini"
    assert response.model == "gemini-2.5-flash"
    assert response.content == "Bonjour !"
    assert response.usage.input_tokens == 10
    assert response.usage.output_tokens == 5
    assert response.usage.total_tokens == 15
    assert response.request_id == "gemini-test-123"
    assert response.finish_reason == "STOP"


@pytest.mark.asyncio
async def test_gemini_missing_api_key():
    provider = GeminiProvider(api_key=None)

    with pytest.raises(AuthenticationError):
        await provider.generate(make_request())


def test_gemini_provider_identifier():
    provider = GeminiProvider(api_key=FAKE_API_KEY)

    assert provider.provider_id == "gemini"


@pytest.mark.asyncio
async def test_gemini_sends_expected_payload():
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)

        assert payload["contents"] == [
            {
                "role": "user",
                "parts": [{"text": "Bonjour"}],
            }
        ]

        return httpx.Response(
            200,
            json={
                "modelVersion": "gemini-2.5-flash",
                "candidates": [
                    {
                        "content": {
                            "parts": [{"text": "OK"}],
                        },
                    }
                ],
            },
        )

    transport = httpx.MockTransport(handler)

    async with httpx.AsyncClient(transport=transport) as client:
        provider = GeminiProvider(api_key=FAKE_API_KEY, client=client)
        response = await provider.generate(make_request())

    assert response.content == "OK"


@pytest.mark.asyncio
async def test_gemini_converts_system_and_assistant_messages():
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)

        assert payload["systemInstruction"] == {
            "parts": [{"text": "Tu es un assistant."}],
        }

        assert payload["contents"] == [
            {
                "role": "user",
                "parts": [{"text": "Bonjour"}],
            },
            {
                "role": "model",
                "parts": [{"text": "Bonjour, comment allez-vous ?"}],
            },
            {
                "role": "user",
                "parts": [{"text": "Très bien."}],
            },
        ]

        return httpx.Response(
            200,
            json={
                "modelVersion": "gemini-2.5-flash",
                "candidates": [
                    {
                        "content": {
                            "parts": [{"text": "Merci !"}],
                        },
                    }
                ],
            },
        )

    request = make_request(
        messages=[
            ChatMessage(role="system", content="Tu es un assistant."),
            ChatMessage(role="user", content="Bonjour"),
            ChatMessage(role="assistant", content="Bonjour, comment allez-vous ?"),
            ChatMessage(role="user", content="Très bien."),
        ]
    )

    transport = httpx.MockTransport(handler)

    async with httpx.AsyncClient(transport=transport) as client:
        provider = GeminiProvider(api_key=FAKE_API_KEY, client=client)
        await provider.generate(request)


@pytest.mark.asyncio
async def test_gemini_sends_generation_configuration():
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)

        assert payload["generationConfig"] == {
            "temperature": 0.4,
            "maxOutputTokens": 256,
        }

        return httpx.Response(
            200,
            json={
                "modelVersion": "gemini-2.5-flash",
                "candidates": [
                    {
                        "content": {
                            "parts": [{"text": "OK"}],
                        },
                    }
                ],
            },
        )

    transport = httpx.MockTransport(handler)

    async with httpx.AsyncClient(transport=transport) as client:
        provider = GeminiProvider(api_key=FAKE_API_KEY, client=client)

        request = make_request(
            temperature=0.4,
            max_output_tokens=256,
        )

        await provider.generate(request)


@pytest.mark.asyncio
async def test_gemini_uses_requested_model():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/models/gemini-test:generateContent")

        return httpx.Response(
            200,
            json={
                "modelVersion": "gemini-test",
                "candidates": [
                    {
                        "content": {
                            "parts": [{"text": "OK"}],
                        },
                    }
                ],
            },
        )

    transport = httpx.MockTransport(handler)

    async with httpx.AsyncClient(transport=transport) as client:
        provider = GeminiProvider(api_key=FAKE_API_KEY, client=client)
        response = await provider.generate(make_request(model="gemini-test"))

    assert response.model == "gemini-test"


@pytest.mark.asyncio
async def test_gemini_http_401():
    transport = httpx.MockTransport(lambda request: httpx.Response(401))

    async with httpx.AsyncClient(transport=transport) as client:
        provider = GeminiProvider(api_key=FAKE_API_KEY, client=client)

        with pytest.raises(AuthenticationError):
            await provider.generate(make_request())


@pytest.mark.asyncio
async def test_gemini_http_429():
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            429,
            headers={"retry-after": "30"},
        )
    )

    async with httpx.AsyncClient(transport=transport) as client:
        provider = GeminiProvider(api_key=FAKE_API_KEY, client=client)

        with pytest.raises(RateLimitError) as error:
            await provider.generate(make_request())

    assert error.value.retry_after_seconds == 30


@pytest.mark.asyncio
async def test_gemini_http_500():
    transport = httpx.MockTransport(lambda request: httpx.Response(500))

    async with httpx.AsyncClient(transport=transport) as client:
        provider = GeminiProvider(api_key=FAKE_API_KEY, client=client)

        with pytest.raises(ProviderUnavailableError):
            await provider.generate(make_request())


@pytest.mark.asyncio
async def test_gemini_invalid_request_http_400():
    transport = httpx.MockTransport(lambda request: httpx.Response(400))

    async with httpx.AsyncClient(transport=transport) as client:
        provider = GeminiProvider(api_key=FAKE_API_KEY, client=client)

        with pytest.raises(InvalidProviderRequestError):
            await provider.generate(make_request())


@pytest.mark.asyncio
async def test_gemini_invalid_json_response():
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            content=b"invalid-json",
        )
    )

    async with httpx.AsyncClient(transport=transport) as client:
        provider = GeminiProvider(api_key=FAKE_API_KEY, client=client)

        with pytest.raises(ProviderResponseError):
            await provider.generate(make_request())


@pytest.mark.asyncio
async def test_gemini_invalid_response_structure():
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            json={"unexpected": "structure"},
        )
    )

    async with httpx.AsyncClient(transport=transport) as client:
        provider = GeminiProvider(api_key=FAKE_API_KEY, client=client)

        with pytest.raises(ProviderResponseError):
            await provider.generate(make_request())


@pytest.mark.asyncio
async def test_gemini_timeout():
    async def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("Simulated timeout", request=request)

    transport = httpx.MockTransport(timeout_handler)

    async with httpx.AsyncClient(transport=transport) as client:
        provider = GeminiProvider(api_key=FAKE_API_KEY, client=client)

        with pytest.raises(ProviderTimeoutError):
            await provider.generate(make_request())


@pytest.mark.asyncio
async def test_gemini_rejects_system_only_request():
    request = make_request(
        messages=[
            ChatMessage(role="system", content="Tu es un assistant."),
        ]
    )

    provider = GeminiProvider(api_key=FAKE_API_KEY)

    with pytest.raises(InvalidProviderRequestError):
        await provider.generate(request)
