from security.secrets import (
    PROVIDER_SECRET_NAMES,
    get_provider_secret,
)


def validate_provider_config(provider: str) -> dict[str, object]:
    """Vérifie la présence d'une clé, sans tester sa validité distante."""
    name = provider.lower()

    if name not in PROVIDER_SECRET_NAMES:
        return {
            "provider": name,
            "status": "unsupported",
            "configured": False,
        }

    configured = get_provider_secret(name) is not None

    return {
        "provider": name,
        "status": "configured" if configured else "not_configured",
        "configured": configured,
    }


def validate_all_providers() -> dict[str, dict[str, object]]:
    return {provider: validate_provider_config(provider) for provider in PROVIDER_SECRET_NAMES}
