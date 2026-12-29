from config.settings import Settings, get_settings
from providers.base import BaseProvider
from providers.gemini import GeminiProvider
from providers.ollama import OllamaProvider
from providers.openai import OpenAIProvider
from providers.registry import PROVIDER_DEFINITIONS, ProviderStatus, get_provider_status

IMPLEMENTED_PROVIDERS = {
    "ollama": OllamaProvider,
    "openai": OpenAIProvider,
    "gemini": GeminiProvider,
}


def create_provider(
    provider_id: str,
    *,
    settings: Settings | None = None,
) -> BaseProvider:
    """Construit un adaptateur disponible et correctement configuré."""

    identifier = provider_id.strip().lower()

    definition = next(
        (item for item in PROVIDER_DEFINITIONS if item.identifier == identifier),
        None,
    )

    if definition is None:
        raise ValueError(f"Fournisseur inconnu : {identifier}")

    active_settings = settings or get_settings()
    status = get_provider_status(definition, active_settings)

    if status == ProviderStatus.DISABLED:
        raise RuntimeError(f"Fournisseur désactivé : {identifier}")

    if status == ProviderStatus.NOT_CONFIGURED:
        raise RuntimeError(f"Fournisseur non configuré : {identifier}")

    provider_class = IMPLEMENTED_PROVIDERS.get(identifier)

    if provider_class is None:
        raise NotImplementedError(f"Adaptateur non implémenté : {identifier}")

    return provider_class()
