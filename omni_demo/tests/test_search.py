"""Tests for the POST /search Serper proxy in omni_demo/server.py."""

import httpx
import pytest
from fastapi.testclient import TestClient

import server


@pytest.fixture
def client():
    with TestClient(server.create_app()) as test_client:
        yield test_client


def test_search_returns_503_when_api_key_unset(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("SERPER_API_KEY", raising=False)
    assert client.get("/config").json()["searchEnabled"] is False
    resp = client.post("/search", json={"query": "minicpm-o"})
    assert resp.status_code == 503


def test_search_empty_query_returns_400(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("SERPER_API_KEY", "secret-key")
    resp = client.post("/search", json={"query": "   "})
    assert resp.status_code == 400


def test_search_success_with_answer_box_and_capped_results(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("SERPER_API_KEY", "secret-key")
    assert client.get("/config").json()["searchEnabled"] is True
    captured = {}

    async def fake_post(self, url, *, headers=None, json=None, **kwargs):
        captured["url"] = url
        captured["headers"] = headers
        captured["json"] = json
        organic = [
            {"title": f"Title {i}", "snippet": f"Snippet {i}", "link": f"https://example.com/{i}"} for i in range(8)
        ]
        return httpx.Response(
            200,
            json={
                "answerBox": {"answer": "42"},
                "organic": organic,
            },
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)
    resp = client.post("/search", json={"query": "meaning of life"})
    assert resp.status_code == 200
    assert captured == {
        "url": "https://google.serper.dev/search",
        "headers": {"X-API-KEY": "secret-key", "Content-Type": "application/json"},
        "json": {"q": "meaning of life", "num": 5},
    }
    body = resp.json()
    assert body["query"] == "meaning of life"
    assert body["answer"] == "42"
    assert len(body["results"]) == 5
    assert body["results"][0] == {
        "title": "Title 0",
        "snippet": "Snippet 0",
        "url": "https://example.com/0",
    }


def test_search_uses_knowledge_graph_when_no_answer_box(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("SERPER_API_KEY", "secret-key")

    async def fake_post(self, url, **kwargs):
        return httpx.Response(
            200,
            json={
                "knowledgeGraph": {"description": "Open-source web framework"},
                "organic": [],
            },
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)
    resp = client.post("/search", json={"query": "fastapi"})
    assert resp.status_code == 200
    assert resp.json() == {
        "query": "fastapi",
        "answer": "Open-source web framework",
        "results": [],
    }


def test_search_upstream_error_returns_502(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("SERPER_API_KEY", "secret-key")

    async def fake_post(self, url, **kwargs):
        return httpx.Response(403, json={"message": "Invalid API key"})

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)
    resp = client.post("/search", json={"query": "hello"})
    assert resp.status_code == 502
    assert "403" in resp.json()["detail"]
    assert "Invalid API key" in resp.json()["detail"]
    assert "secret-key" not in resp.text


def test_search_network_failure_returns_502(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("SERPER_API_KEY", "secret-key")

    async def fake_post(self, url, **kwargs):
        raise httpx.ConnectError("network down")

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)
    resp = client.post("/search", json={"query": "hello"})
    assert resp.status_code == 502
