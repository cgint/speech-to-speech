"""Focused offline tests for Omni backend preset selection."""

import pytest
from fastapi.testclient import TestClient

import server


@pytest.fixture(autouse=True)
def clear_backend_environment(monkeypatch):
    monkeypatch.delenv("OMNI_BACKEND", raising=False)
    monkeypatch.delenv("OMNI_BACKEND_URL", raising=False)


def _health_backend_url(app) -> str:
    with TestClient(app) as client:
        return client.get("/health").json()["omni_backend_url"]


def test_backend_defaults_to_sparkz():
    assert _health_backend_url(server.create_app()) == server.DEFAULT_OMNI_BACKEND_URL


@pytest.mark.parametrize(
    ("preset", "expected"),
    [
        ("sparkz", server.SPARKZ_OMNI_BACKEND_URL),
        ("local", server.LOCAL_OMNI_BACKEND_URL),
    ],
)
def test_backend_presets(monkeypatch, preset, expected):
    monkeypatch.setenv("OMNI_BACKEND", preset)
    assert _health_backend_url(server.create_app()) == expected


def test_backend_url_overrides_preset(monkeypatch):
    monkeypatch.setenv("OMNI_BACKEND", "local")
    monkeypatch.setenv("OMNI_BACKEND_URL", "  ws://override.example:19095/backend  ")
    assert _health_backend_url(server.create_app()) == "ws://override.example:19095/backend"


def test_explicit_app_url_overrides_environment(monkeypatch):
    monkeypatch.setenv("OMNI_BACKEND", "local")
    monkeypatch.setenv("OMNI_BACKEND_URL", "ws://environment.example:19095/backend")
    app = server.create_app(omni_backend_url="  ws://argument.example:19095/backend  ")
    assert _health_backend_url(app) == "ws://argument.example:19095/backend"


def test_empty_backend_url_remains_an_explicit_override(monkeypatch):
    monkeypatch.setenv("OMNI_BACKEND", "local")
    monkeypatch.setenv("OMNI_BACKEND_URL", "")
    assert _health_backend_url(server.create_app()) == ""


@pytest.mark.parametrize("preset", ["", "   ", "remote"])
def test_invalid_or_empty_backend_preset_is_clear(monkeypatch, preset):
    monkeypatch.setenv("OMNI_BACKEND", preset)
    with pytest.raises(ValueError, match="OMNI_BACKEND"):
        server.create_app()


def test_explicit_url_bypasses_invalid_preset(monkeypatch):
    monkeypatch.setenv("OMNI_BACKEND", "invalid")
    monkeypatch.setenv("OMNI_BACKEND_URL", "ws://override.example:19095/backend")
    assert _health_backend_url(server.create_app()) == "ws://override.example:19095/backend"
