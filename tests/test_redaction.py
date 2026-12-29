from security.redaction import redact_text


def test_redacts_known_environment_secret(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "FAUSSE_CLE_123")

    result = redact_text("Erreur : FAUSSE_CLE_123")

    assert "FAUSSE_CLE_123" not in result
    assert "[SECRET_MASQUE]" in result


def test_redacts_secret_assignment():
    result = redact_text("OPENAI_API_KEY=FAUSSE_CLE_456")

    assert "FAUSSE_CLE_456" not in result
    assert "[SECRET_MASQUE]" in result


def test_redacts_multiple_secret_assignments():
    result = redact_text("OPENAI_API_KEY=FAUSSE_OPENAI GEMINI_API_KEY=FAUSSE_GEMINI")

    assert "FAUSSE_OPENAI" not in result
    assert "FAUSSE_GEMINI" not in result


def test_handles_none_and_empty_values():
    assert redact_text(None) == ""
    assert redact_text("") == ""
