from unittest.mock import patch

from fastapi.testclient import TestClient

from app.main import create_app
from config.settings import get_settings


def test_create_app_loads_local_environment_before_settings():
    with (
        patch("app.main.load_local_env") as load_env,
        patch("app.main.get_settings", wraps=get_settings) as settings_loader,
    ):
        application = create_app()

        load_env.assert_called_once_with()
        settings_loader.assert_called_once_with()

        assert application.title == "Multi-AI Council"


def test_health_endpoint():
    application = create_app()

    with TestClient(application) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "application": "Multi-AI Council",
        "version": "0.1.0",
    }
