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
from providers.openai import OpenAIProvider
from providers.schemas import ChatMessage, ChatRequest


def make_request() -> ChatRequest:
    return ChatRequest(messages=[ChatMessage(role="user", content="Bonjour")])


def success_handler(request: httpx.Request) -> httpx.Response:
    assert request.headers["authorization"] == "Bearer FAUSSE_CLE_TEST"
    return httpx.Response(
        200,
        headers={"x-request-id": "req-test-123"},
        json={
            "id": "chatcmpl-test",
            "model": "gpt-4.1-mini",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "Bonjour !",
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
            },
        },
    )


@pytest.mark.asyncio
async def test_openai_success_response():
    transport = httpx.MockTransport(success_handler)

    async with httpx.AsyncClient(transport=transport) as client:
        provider = OpenAIProvider(
            api_key="FAUSSE_CLE_TEST",
            client=client,
        )
        response = await provider.generate(make_request())

    assert response.provider == "openai"
    assert response.model == "gpt-4.1-mini"
    assert response.content == "Bonjour !"
    assert response.usage.total_tokens == 15
    assert response.request_id == "req-test-123"
    assert response.finish_reason == "stop"


@pytest.mark.asyncio
async def test_openai_missing_api_key():
    provider = OpenAIProvider(api_key=None)

    with pytest.raises(AuthenticationError):
        await provider.generate(make_request())


@pytest.mark.asyncio
async def test_openai_http_401():
    transport = httpx.MockTransport(lambda request: httpx.Response(401))

    async with httpx.AsyncClient(transport=transport) as client:
        provider = OpenAIProvider(
            api_key="FAUSSE_CLE_TEST",
            client=client,
        )

        with pytest.raises(AuthenticationError):
            await provider.generate(make_request())


@pytest.mark.asyncio
async def test_openai_http_429():
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            429,
            headers={"retry-after": "30"},
        )
    )

    async with httpx.AsyncClient(transport=transport) as client:
        provider = OpenAIProvider(
            api_key="FAUSSE_CLE_TEST",
            client=client,
        )

        with pytest.raises(RateLimitError) as error:
            await provider.generate(make_request())

    assert error.value.retry_after_seconds == 30


@pytest.mark.asyncio
async def test_openai_http_500():
    transport = httpx.MockTransport(lambda request: httpx.Response(500))

    async with httpx.AsyncClient(transport=transport) as client:
        provider = OpenAIProvider(
            api_key="FAUSSE_CLE_TEST",
            client=client,
        )

        with pytest.raises(ProviderUnavailableError):
            await provider.generate(make_request())


@pytest.mark.asyncio
async def test_openai_invalid_request_http_400():
    transport = httpx.MockTransport(lambda request: httpx.Response(400))

    async with httpx.AsyncClient(transport=transport) as client:
        provider = OpenAIProvider(
            api_key="FAUSSE_CLE_TEST",
            client=client,
        )

        with pytest.raises(InvalidProviderRequestError):
            await provider.generate(make_request())


@pytest.mark.asyncio
async def test_openai_invalid_json_response():
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            content=b"invalid-json",
        )
    )

    async with httpx.AsyncClient(transport=transport) as client:
        provider = OpenAIProvider(
            api_key="FAUSSE_CLE_TEST",
            client=client,
        )

        with pytest.raises(ProviderResponseError):
            await provider.generate(make_request())


@pytest.mark.asyncio
async def test_openai_timeout():
    async def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("Simulated timeout", request=request)

    transport = httpx.MockTransport(timeout_handler)

    async with httpx.AsyncClient(transport=transport) as client:
        provider = OpenAIProvider(
            api_key="FAUSSE_CLE_TEST",
            client=client,
        )

        with pytest.raises(ProviderTimeoutError):
            await provider.generate(make_request())


def test_openai_provider_identifier():
    provider = OpenAIProvider(api_key="FAUSSE_CLE_TEST")

    assert provider.provider_id == "openai"


@pytest.mark.asyncio
async def test_openai_sends_expected_payload():
    def handler(request: httpx.Request) -> httpx.Response:
        import json

        payload = json.loads(request.content)

        assert payload["model"] == "gpt-4.1-mini"
        assert payload["messages"] == [{"role": "user", "content": "Bonjour"}]

        return httpx.Response(
            200,
            json={
                "model": "gpt-4.1-mini",
                "choices": [
                    {
                        "message": {"content": "OK"},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    transport = httpx.MockTransport(handler)

    async with httpx.AsyncClient(transport=transport) as client:
        provider = OpenAIProvider(
            api_key="FAUSSE_CLE_TEST",
            client=client,
        )
        response = await provider.generate(make_request())

    assert response.content == "OK"
