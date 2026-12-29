import os

import pytest

from security.secrets import (
    get_provider_secret,
    get_secret,
    load_local_env,
)


def test_get_secret_returns_none_when_missing(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    assert get_secret("OPENAI_API_KEY") is None


def test_get_secret_returns_value(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "FAUSSE_CLE_TEST")

    assert get_secret("OPENAI_API_KEY") == "FAUSSE_CLE_TEST"


def test_get_provider_secret(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "FAUSSE_CLE_GEMINI")

    assert get_provider_secret("gemini") == "FAUSSE_CLE_GEMINI"


def test_unknown_provider_raises_value_error():
    with pytest.raises(ValueError):
        get_provider_secret("inconnu")


def test_load_local_env_preserves_system_variables(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "GEMINI_API_KEY=FAUSSE_CLE_FICHIER\nOPENAI_API_KEY=FAUSSE_CLE_FICHIER\n",
        encoding="utf-8",
    )

    monkeypatch.setattr("security.secrets.ENV_FILE", env_file)
    monkeypatch.setenv("OPENAI_API_KEY", "FAUSSE_CLE_SYSTEME")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    assert load_local_env() is True
    assert os.getenv("GEMINI_API_KEY") == "FAUSSE_CLE_FICHIER"
    assert os.getenv("OPENAI_API_KEY") == "FAUSSE_CLE_SYSTEME"


def test_load_local_env_returns_false_when_file_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "security.secrets.ENV_FILE",
        tmp_path / "absent.env",
    )

    assert load_local_env() is False
