from security.validation import (
    validate_all_providers,
    validate_provider_config,
)


def test_provider_is_not_configured_when_key_missing(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    result = validate_provider_config("openai")

    assert result["status"] == "not_configured"
    assert result["configured"] is False


def test_provider_is_configured_when_key_exists(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "FAUSSE_CLE_TEST")

    result = validate_provider_config("openai")

    assert result["status"] == "configured"
    assert result["configured"] is True
    assert "FAUSSE_CLE_TEST" not in str(result)


def test_unknown_provider_is_unsupported():
    result = validate_provider_config("inconnu")

    assert result["status"] == "unsupported"
    assert result["configured"] is False


def test_validate_all_providers_returns_four_providers():
    results = validate_all_providers()

    assert set(results) == {"gemini", "claude", "openai", "grok"}
