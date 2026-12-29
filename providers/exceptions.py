class ProviderError(Exception):
    """Erreur normalisée provenant d'un fournisseur IA."""

    def __init__(
        self,
        message: str,
        provider: str,
        *,
        retryable: bool = False,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.provider = provider
        self.retryable = retryable
        self.status_code = status_code


class AuthenticationError(ProviderError):
    """Authentification refusée par le fournisseur."""


class RateLimitError(ProviderError):
    """Limite de requêtes ou de consommation atteinte."""

    def __init__(
        self,
        message: str,
        provider: str,
        *,
        retry_after_seconds: float | None = None,
        status_code: int | None = 429,
    ) -> None:
        super().__init__(
            message,
            provider,
            retryable=True,
            status_code=status_code,
        )
        self.retry_after_seconds = retry_after_seconds


class ProviderTimeoutError(ProviderError):
    """Délai maximal d'attente dépassé."""

    def __init__(self, message: str, provider: str) -> None:
        super().__init__(message, provider, retryable=True)


class ProviderUnavailableError(ProviderError):
    """Fournisseur temporairement indisponible."""

    def __init__(
        self,
        message: str,
        provider: str,
        *,
        status_code: int | None = None,
    ) -> None:
        super().__init__(
            message,
            provider,
            retryable=True,
            status_code=status_code,
        )


class InvalidProviderRequestError(ProviderError):
    """Requête incompatible avec les capacités du fournisseur."""


class ProviderResponseError(ProviderError):
    """Réponse du fournisseur invalide ou inexploitable."""
