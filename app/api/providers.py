from fastapi import APIRouter, HTTPException, Request, status

from providers.exceptions import (
    AuthenticationError,
    InvalidProviderRequestError,
    ProviderError,
    ProviderResponseError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    RateLimitError,
)
from providers.factory import create_provider
from providers.registry import list_providers
from providers.schemas import ChatRequest, ChatResponse

router = APIRouter(prefix="/api/v1", tags=["providers"])


@router.get("/providers", response_model=list[dict[str, str]])
async def get_providers(request: Request) -> list[dict[str, str]]:
    """Expose l'état des fournisseurs sans révéler leurs secrets."""
    return list_providers(request.app.state.settings)


@router.post("/chat/{provider_id}", response_model=ChatResponse)
async def chat(
    provider_id: str,
    chat_request: ChatRequest,
    request: Request,
) -> ChatResponse:
    """Envoie une requête à un fournisseur IA et normalise sa réponse."""

    try:
        provider = create_provider(
            provider_id,
            settings=request.app.state.settings,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Fournisseur inconnu.",
        ) from exc
    except NotImplementedError as exc:
        raise HTTPException(
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            detail="Adaptateur fournisseur non implémenté.",
        ) from exc
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Fournisseur désactivé ou non configuré.",
        ) from exc

    try:
        return await provider.generate(chat_request)

    except RateLimitError as exc:
        headers = {}
        if exc.retry_after_seconds is not None:
            headers["Retry-After"] = str(exc.retry_after_seconds)

        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Limite du fournisseur atteinte.",
            headers=headers,
        ) from exc

    except ProviderTimeoutError as exc:
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="Délai d'attente du fournisseur dépassé.",
        ) from exc

    except ProviderUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Fournisseur temporairement indisponible.",
        ) from exc

    except AuthenticationError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Authentification auprès du fournisseur refusée.",
        ) from exc

    except InvalidProviderRequestError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Requête refusée par le fournisseur.",
        ) from exc

    except ProviderResponseError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Réponse du fournisseur inexploitable.",
        ) from exc

    except ProviderError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Erreur de communication avec le fournisseur.",
        ) from exc

    finally:
        await provider.close()
