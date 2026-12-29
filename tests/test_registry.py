from config.settings import Settings
from providers.registry import (
    PROVIDER_DEFINITIONS,
    ProviderStatus,
    get_provider_status,
    list_providers,
)


def test_disabled_provider_has_disabled_status():
    settings = Settings(enable_openai=False)
    definition = next(item for item in PROVIDER_DEFINITIONS if item.identifier == "openai")

    assert get_provider_status(definition, settings) == ProviderStatus.DISABLED


def test_provider_without_secret_name_is_not_configured():
    settings = Settings(enable_microsoft=True)
    definition = next(item for item in PROVIDER_DEFINITIONS if item.identifier == "microsoft")

    assert get_provider_status(definition, settings) == ProviderStatus.NOT_CONFIGURED


def test_configured_provider_is_detected(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "FAUSSE_CLE_TEST")
    settings = Settings(enable_openai=True)
    definition = next(item for item in PROVIDER_DEFINITIONS if item.identifier == "openai")

    assert get_provider_status(definition, settings) == ProviderStatus.CONFIGURED


def test_ollama_without_api_key_is_configured():
    settings = Settings(enable_ollama=True)
    definition = next(item for item in PROVIDER_DEFINITIONS if item.identifier == "ollama")

    assert definition.secret_name is None
    assert definition.authentication_type == "none"
    assert get_provider_status(definition, settings) == ProviderStatus.CONFIGURED


def test_disabled_ollama_has_disabled_status():
    settings = Settings(enable_ollama=False)
    definition = next(item for item in PROVIDER_DEFINITIONS if item.identifier == "ollama")

    assert get_provider_status(definition, settings) == ProviderStatus.DISABLED


def test_list_providers_returns_six_providers(monkeypatch):
    for name in (
        "GEMINI_API_KEY",
        "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY",
        "XAI_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)

    settings = Settings()
    results = list_providers(settings)

    assert len(results) == 6
    assert {item["id"] for item in results} == {
        "ollama",
        "gemini",
        "claude",
        "openai",
        "grok",
        "microsoft",
    }

    ollama = next(item for item in results if item["id"] == "ollama")
    assert ollama["status"] == ProviderStatus.CONFIGURED
    assert ollama["authentication"] == "none"
