from fastapi import FastAPI

from app.api.providers import router as providers_router
from config.settings import get_settings
from security.secrets import load_local_env


def create_app() -> FastAPI:
    """Construit l'application après chargement de la configuration locale."""
    load_local_env()
    settings = get_settings()

    application = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        debug=settings.app_debug,
    )

    application.state.settings = settings

    application.include_router(providers_router)

    @application.get("/health", tags=["health"])
    async def health() -> dict[str, str]:
        return {
            "status": "ok",
            "application": settings.app_name,
            "version": settings.app_version,
        }

    return application
