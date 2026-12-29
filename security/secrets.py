import os

from dotenv import load_dotenv

from config.settings import PROJECT_ROOT

ENV_FILE = PROJECT_ROOT / ".env"

PROVIDER_SECRET_NAMES = {
    "gemini": "GEMINI_API_KEY",
    "claude": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "grok": "XAI_API_KEY",
}


def load_local_env() -> bool:
    """Charge le fichier .env sans écraser les variables système."""
    if not ENV_FILE.is_file():
        return False

    load_dotenv(
        dotenv_path=ENV_FILE,
        encoding="utf-8",
        override=False,
    )
    return True


def get_secret(name: str) -> str | None:
    """Retourne un secret sans l'afficher ni le journaliser."""
    value = os.getenv(name)
    return value.strip() if value and value.strip() else None


def get_provider_secret(provider: str) -> str | None:
    name = PROVIDER_SECRET_NAMES.get(provider.lower())

    if name is None:
        raise ValueError(f"Fournisseur inconnu : {provider}")

    return get_secret(name)
