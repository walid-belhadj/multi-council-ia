import pytest
from pydantic import ValidationError

from providers.base import BaseProvider
from providers.exceptions import (
    AuthenticationError,
    ProviderError,
    ProviderTimeoutError,
    RateLimitError,
)
from providers.schemas import (
    ChatMessage,
    ChatRequest,
    ChatResponse,
    TokenUsage,
)


def test_chat_message_accepts_supported_roles():
    for role in ("system", "user", "assistant"):
        message = ChatMessage(role=role, content="Test")
        assert message.role == role


def test_chat_message_rejects_unknown_role():
    with pytest.raises(ValidationError):
        ChatMessage(role="developer", content="Test")


def test_chat_request_requires_at_least_one_message():
    with pytest.raises(ValidationError):
        ChatRequest(messages=[])


def test_chat_request_validates_generation_parameters():
    with pytest.raises(ValidationError):
        ChatRequest(
            messages=[ChatMessage(role="user", content="Hello")],
            temperature=3,
        )

    with pytest.raises(ValidationError):
        ChatRequest(
            messages=[ChatMessage(role="user", content="Hello")],
            max_output_tokens=0,
        )


def test_chat_request_has_safe_defaults():
    request = ChatRequest(messages=[ChatMessage(role="user", content="Hello")])

    assert request.model is None
    assert request.temperature is None
    assert request.max_output_tokens is None
    assert request.metadata == {}


def test_chat_response_supports_optional_usage():
    response = ChatResponse(
        provider="openai",
        model="test-model",
        content="Hello",
        latency_ms=125.5,
        usage=TokenUsage(
            input_tokens=10,
            output_tokens=20,
            total_tokens=30,
        ),
    )

    assert response.usage is not None
    assert response.usage.total_tokens == 30


def test_chat_response_can_omit_usage():
    response = ChatResponse(
        provider="gemini",
        model="test-model",
        content="Hello",
        latency_ms=100,
    )

    assert response.usage is None


def test_provider_interface_requires_implementation():
    with pytest.raises(TypeError):
        BaseProvider()


def test_provider_interface_accepts_concrete_implementation():
    class FakeProvider(BaseProvider):
        @property
        def provider_id(self) -> str:
            return "fake"

        async def generate(self, request: ChatRequest) -> ChatResponse:
            return ChatResponse(
                provider=self.provider_id,
                model=request.model or "fake-model",
                content="Test response",
                latency_ms=1,
            )

    provider = FakeProvider()

    assert provider.provider_id == "fake"


def test_provider_error_exposes_normalized_attributes():
    error = ProviderError(
        "Test error",
        "openai",
        retryable=True,
        status_code=503,
    )

    assert error.provider == "openai"
    assert error.retryable is True
    assert error.status_code == 503


def test_specialized_provider_errors():
    auth_error = AuthenticationError("Invalid credentials", "claude")
    timeout_error = ProviderTimeoutError("Timeout", "gemini")
    rate_error = RateLimitError(
        "Quota exceeded",
        "openai",
        retry_after_seconds=30,
    )

    assert auth_error.retryable is False
    assert timeout_error.retryable is True
    assert rate_error.retryable is True
    assert rate_error.retry_after_seconds == 30
