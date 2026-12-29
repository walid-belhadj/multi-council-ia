import os
import re

SECRET_ENV_NAMES = (
    "GEMINI_API_KEY",
    "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY",
    "XAI_API_KEY",
    "AZURE_CLIENT_SECRET",
)

REDACTED = "[SECRET_MASQUE]"


def redact_text(value: object) -> str:
    """Masque les secrets connus et les valeurs de variables sensibles."""
    if value is None:
        return ""

    text = str(value)

    for name in SECRET_ENV_NAMES:
        secret = os.getenv(name)
        if secret:
            text = text.replace(secret, REDACTED)

    pattern = re.compile(
        r"""(?i)\b("""
        r"GEMINI_API_KEY|ANTHROPIC_API_KEY|OPENAI_API_KEY|"
        r"XAI_API_KEY|AZURE_CLIENT_SECRET"
        r""")(\s*[:=]\s*)(?:"[^"]*"|'[^']*'|[^\s,;]+)"""
    )

    return pattern.sub(lambda match: match.group(1) + match.group(2) + REDACTED, text)
