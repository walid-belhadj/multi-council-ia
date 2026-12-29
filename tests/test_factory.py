import pytest

from config.settings import Settings
from providers.base import BaseProvider
from providers.factory import create_provider
from providers.gemini import GeminiProvider
from providers.ollama import OllamaProvider
from providers.openai import OpenAIProvider


def test_factory_creates_ollama_provider():
    provider = create_provider(
        "ollama",
        settings=Settings(enable_ollama=True),
    )

    assert isinstance(provider, OllamaProvider)
    assert isinstance(provider, BaseProvider)
    assert provider.provider_id == "ollama"


def test_factory_accepts_uppercase_ollama_identifier():
    provider = create_provider(
        "OLLAMA",
        settings=Settings(enable_ollama=True),
    )

    assert provider.provider_id == "ollama"


def test_factory_rejects_disabled_ollama():
    settings = Settings(enable_ollama=False)

    with pytest.raises(RuntimeError, match="désactivé"):
        create_provider("ollama", settings=settings)


def test_factory_creates_openai_provider(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "FAUSSE_CLE_TEST")

    settings = Settings(enable_openai=True)

    provider = create_provider("openai", settings=settings)

    assert isinstance(provider, OpenAIProvider)
    assert isinstance(provider, BaseProvider)
    assert provider.provider_id == "openai"


def test_factory_accepts_uppercase_identifier(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "FAUSSE_CLE_TEST")

    provider = create_provider(
        "OPENAI",
        settings=Settings(enable_openai=True),
    )

    assert provider.provider_id == "openai"


def test_factory_rejects_unknown_provider():
    with pytest.raises(ValueError, match="inconnu"):
        create_provider("unknown")


def test_factory_rejects_disabled_provider():
    settings = Settings(enable_openai=False)

    with pytest.raises(RuntimeError, match="désactivé"):
        create_provider("openai", settings=settings)


def test_factory_rejects_unconfigured_provider(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    settings = Settings(enable_openai=True)

    with pytest.raises(RuntimeError, match="non configuré"):
        create_provider("openai", settings=settings)


def test_factory_creates_gemini_provider(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "FAUSSE_CLE_TEST")

    settings = Settings(enable_gemini=True)

    provider = create_provider("gemini", settings=settings)

    assert isinstance(provider, GeminiProvider)
    assert isinstance(provider, BaseProvider)
    assert provider.provider_id == "gemini"


def test_factory_rejects_disabled_gemini(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "FAUSSE_CLE_TEST")

    settings = Settings(enable_gemini=False)

    with pytest.raises(RuntimeError, match="désactivé"):
        create_provider("gemini", settings=settings)


def test_factory_rejects_unconfigured_gemini(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    settings = Settings(enable_gemini=True)

    with pytest.raises(RuntimeError, match="non configuré"):
        create_provider("gemini", settings=settings)
