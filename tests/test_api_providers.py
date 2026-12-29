from fastapi.testclient import TestClient

from app.main import create_app
from config.settings import Settings
from providers.exceptions import ProviderTimeoutError
from providers.schemas import ChatResponse, TokenUsage


def test_providers_endpoint_returns_six_providers(monkeypatch):
    for name in (
        "GEMINI_API_KEY",
        "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY",
        "XAI_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)

    application = create_app()
    application.state.settings = Settings()

    with TestClient(application) as client:
        response = client.get("/api/v1/providers")

    assert response.status_code == 200

    providers = response.json()
    assert len(providers) == 6
    assert {provider["id"] for provider in providers} == {
        "ollama",
        "gemini",
        "claude",
        "openai",
        "grok",
        "microsoft",
    }

    for provider in providers:
        assert set(provider) == {"id", "name", "authentication", "status"}


def test_providers_endpoint_never_exposes_api_keys(monkeypatch):
    fake_secret = "FAUSSE_CLE_OPENAI_API_TEST"
    monkeypatch.setenv("OPENAI_API_KEY", fake_secret)

    application = create_app()
    application.state.settings = Settings()

    with TestClient(application) as client:
        response = client.get("/api/v1/providers")

    assert response.status_code == 200
    assert fake_secret not in response.text

    openai = next(provider for provider in response.json() if provider["id"] == "openai")
    assert openai["status"] == "configured"


class FakeProvider:
    provider_id = "openai"

    def __init__(self, error=None):
        self.error = error
        self.closed = False
        self.received_request = None

    async def generate(self, request):
        self.received_request = request

        if self.error is not None:
            raise self.error

        return ChatResponse(
            provider="openai",
            model="gpt-4.1-mini",
            content="Réponse simulée.",
            usage=TokenUsage(
                input_tokens=10,
                output_tokens=20,
                total_tokens=30,
            ),
            latency_ms=125.5,
            finish_reason="stop",
            request_id="test-request-id",
        )

    async def close(self):
        self.closed = True


def test_chat_endpoint_returns_normalized_response(monkeypatch):
    fake_provider = FakeProvider()

    monkeypatch.setattr(
        "app.api.providers.create_provider",
        lambda provider_id, settings=None: fake_provider,
    )

    application = create_app()

    with TestClient(application) as client:
        response = client.post(
            "/api/v1/chat/openai",
            json={"messages": [{"role": "user", "content": "Bonjour"}]},
        )

    assert response.status_code == 200
    assert response.json()["provider"] == "openai"
    assert response.json()["content"] == "Réponse simulée."
    assert response.json()["usage"]["total_tokens"] == 30
    assert fake_provider.closed is True


def test_chat_endpoint_rejects_unknown_provider():
    application = create_app()

    with TestClient(application) as client:
        response = client.post(
            "/api/v1/chat/unknown",
            json={"messages": [{"role": "user", "content": "Bonjour"}]},
        )

    assert response.status_code == 404
    assert response.json()["detail"] == "Fournisseur inconnu."


def test_chat_endpoint_returns_504_on_provider_timeout(monkeypatch):
    fake_provider = FakeProvider(
        error=ProviderTimeoutError(
            "Erreur interne de test.",
            "openai",
        )
    )

    monkeypatch.setattr(
        "app.api.providers.create_provider",
        lambda provider_id, settings=None: fake_provider,
    )

    application = create_app()

    with TestClient(application) as client:
        response = client.post(
            "/api/v1/chat/openai",
            json={"messages": [{"role": "user", "content": "Bonjour"}]},
        )

    assert response.status_code == 504
    assert response.json()["detail"] == "Délai d'attente du fournisseur dépassé."
    assert "Erreur interne de test." not in response.text
    assert fake_provider.closed is True


def test_chat_endpoint_rejects_invalid_payload():
    application = create_app()

    with TestClient(application) as client:
        response = client.post(
            "/api/v1/chat/openai",
            json={"messages": []},
        )

    assert response.status_code == 422
