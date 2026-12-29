from abc import ABC, abstractmethod

from providers.schemas import ChatRequest, ChatResponse


class BaseProvider(ABC):
    """Contrat commun pour tous les adaptateurs de fournisseurs IA."""

    @property
    @abstractmethod
    def provider_id(self) -> str:
        """Identifiant stable du fournisseur."""

    @abstractmethod
    async def generate(self, request: ChatRequest) -> ChatResponse:
        """Envoie une requête et retourne une réponse normalisée."""

    async def close(self) -> None:
        """Libère les ressources du fournisseur si nécessaire."""
        return None
