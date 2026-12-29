from dataclasses import dataclass
from enum import StrEnum

from config.settings import Settings, get_settings


class ProviderStatus(StrEnum):
    DISABLED = "disabled"
    NOT_CONFIGURED = "not_configured"
    CONFIGURED = "configured"
    VERIFIED = "verified"
    ERROR = "error"


@dataclass(frozen=True)
class ProviderDefinition:
    identifier: str
    display_name: str
    secret_name: str | None
    enabled_setting: str
    authentication_type: str


PROVIDER_DEFINITIONS = (
    ProviderDefinition(
        identifier="ollama",
        display_name="Ollama Local",
        secret_name=None,
        enabled_setting="enable_ollama",
        authentication_type="none",
    ),
    ProviderDefinition(
        identifier="gemini",
        display_name="Google Gemini",
        secret_name="GEMINI_API_KEY",
        enabled_setting="enable_gemini",
        authentication_type="api_key",
    ),
    ProviderDefinition(
        identifier="claude",
        display_name="Anthropic Claude",
        secret_name="ANTHROPIC_API_KEY",
        enabled_setting="enable_claude",
        authentication_type="api_key",
    ),
    ProviderDefinition(
        identifier="openai",
        display_name="OpenAI ChatGPT",
        secret_name="OPENAI_API_KEY",
        enabled_setting="enable_openai",
        authentication_type="api_key",
    ),
    ProviderDefinition(
        identifier="grok",
        display_name="xAI Grok",
        secret_name="XAI_API_KEY",
        enabled_setting="enable_grok",
        authentication_type="api_key",
    ),
    ProviderDefinition(
        identifier="microsoft",
        display_name="Microsoft 365 Copilot",
        secret_name=None,
        enabled_setting="enable_microsoft",
        authentication_type="entra_oauth",
    ),
)


def get_provider_status(
    definition: ProviderDefinition,
    settings: Settings,
) -> ProviderStatus:
    if not getattr(settings, definition.enabled_setting):
        return ProviderStatus.DISABLED

    if definition.identifier == "ollama":
        return ProviderStatus.CONFIGURED

    if definition.secret_name is None:
        return ProviderStatus.NOT_CONFIGURED

    from security.secrets import get_secret

    if get_secret(definition.secret_name) is None:
        return ProviderStatus.NOT_CONFIGURED

    return ProviderStatus.CONFIGURED


def list_providers(settings: Settings | None = None) -> list[dict[str, str]]:
    active_settings = settings or get_settings()
    results = []

    for definition in PROVIDER_DEFINITIONS:
        results.append(
            {
                "id": definition.identifier,
                "name": definition.display_name,
                "authentication": definition.authentication_type,
                "status": get_provider_status(definition, active_settings).value,
            }
        )

    return results
