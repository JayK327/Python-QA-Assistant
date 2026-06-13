import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from fastapi.testclient import TestClient

from app.main import app
from app.models.schemas import AskResponse, HealthResponse, SourceDoc


@pytest.fixture
def client():
    with patch("app.services.rag_service.rag_service") as mock_svc:
        mock_svc.is_ready.return_value = True
        mock_svc.doc_count.return_value = 12500
        mock_svc.initialize = AsyncMock(return_value=None)

        mock_svc.ask = AsyncMock(
            return_value=AskResponse(
                question="How do I read a file in Python?",
                answer="Use `open()` with a context manager: `with open('file.txt', 'r') as f: content = f.read()`",
                sources=[
                    SourceDoc(question_id="123", title="Read file Python", score=0.91)
                ],
                model="llama-3.1-8b-instant",
            )
        )

        with TestClient(app, raise_server_exceptions=False) as c:
            yield c, mock_svc


def test_health_ok(client):
    c, _ = client
    resp = c.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["index_ready"] is True
    assert data["doc_count"] == 12500


def test_ask_valid_question(client):
    c, mock_svc = client
    payload = {"question": "How do I read a file in Python?"}
    resp = c.post("/ask", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["question"] == payload["question"]
    assert len(data["answer"]) > 0
    assert isinstance(data["sources"], list)
    assert data["model"] == "llama-3.1-8b-instant"
    mock_svc.ask.assert_awaited_once()


def test_ask_with_custom_top_k(client):
    c, mock_svc = client
    payload = {"question": "What is a list comprehension?", "top_k": 8}
    resp = c.post("/ask", json=payload)
    assert resp.status_code == 200
    _, call_kwargs = mock_svc.ask.call_args
    assert call_kwargs.get("top_k") == 8


def test_ask_question_too_short(client):
    c, _ = client
    resp = c.post("/ask", json={"question": "Hi"})
    assert resp.status_code == 422


def test_ask_question_too_long(client):
    c, _ = client
    resp = c.post("/ask", json={"question": "x" * 1001})
    assert resp.status_code == 422


def test_ask_missing_question(client):
    c, _ = client
    resp = c.post("/ask", json={})
    assert resp.status_code == 422


def test_ask_top_k_out_of_range(client):
    c, _ = client
    resp = c.post("/ask", json={"question": "How to sort a list?", "top_k": 25})
    assert resp.status_code == 422


def test_ask_service_not_ready():
    with patch("app.services.rag_service.rag_service") as mock_svc:
        mock_svc.is_ready.return_value = False
        mock_svc.doc_count.return_value = 0
        mock_svc.initialize = AsyncMock(return_value=None)
        with TestClient(app, raise_server_exceptions=False) as c:
            resp = c.post("/ask", json={"question": "How to open a file in Python?"})
            assert resp.status_code == 503


def test_ask_service_error(client):
    c, mock_svc = client
    mock_svc.ask = AsyncMock(side_effect=Exception("LLM failure"))
    resp = c.post("/ask", json={"question": "What is a Python generator?"})
    assert resp.status_code == 500


def test_health_when_not_ready():
    with patch("app.services.rag_service.rag_service") as mock_svc:
        mock_svc.is_ready.return_value = False
        mock_svc.doc_count.return_value = 0
        mock_svc.initialize = AsyncMock(return_value=None)
        with TestClient(app, raise_server_exceptions=False) as c:
            resp = c.get("/health")
            assert resp.status_code == 200
            assert resp.json()["status"] == "initializing"


def test_ask_empty_sources(client):
    c, mock_svc = client
    mock_svc.ask = AsyncMock(
        return_value=AskResponse(
            question="What is Python?",
            answer="Python is a high-level programming language.",
            sources=[],
            model="llama-3.1-8b-instant",
        )
    )
    resp = c.post("/ask", json={"question": "What is Python language?"})
    assert resp.status_code == 200
    assert resp.json()["sources"] == []
