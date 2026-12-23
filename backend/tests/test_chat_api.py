
from fastapi import FastAPI
from fastapi.testclient import TestClient

import api.chat as chat_module


app = FastAPI()
app.include_router(chat_module.router)

client = TestClient(app)


def test_chat_successfully_uses_refreshed_vector_store(monkeypatch):
    fake_store = object()
    captured = {}

    def fake_refresh():
        return fake_store

    def fake_answer_question(
        retriever,
        question,
        top_k,
        workspace_id,
    ):
        captured["retriever"] = retriever
        captured["question"] = question
        captured["top_k"] = top_k
        captured["workspace_id"] = workspace_id

        return {
            "answer": "Normalization reduces data redundancy.",
            "sources": [],
        }

    monkeypatch.setattr(
        chat_module,
        "refresh_vector_store",
        fake_refresh,
    )

    monkeypatch.setattr(
        chat_module,
        "answer_question",
        fake_answer_question,
    )

    response = client.post(
        "/chat",
        json={
            "question": "What is normalization?",
            "top_k": 3,
            "workspace_id": 1,
        },
    )

    assert response.status_code == 200
    assert response.json()["answer"] == (
        "Normalization reduces data redundancy."
    )

    assert captured["question"] == "What is normalization?"
    assert captured["top_k"] == 3
    assert captured["workspace_id"] == 1

    assert isinstance(
        captured["retriever"],
        chat_module.Retriever,
    )

    assert captured["retriever"].vector_store is fake_store


def test_chat_returns_error_when_no_vector_store_exists(monkeypatch):
    monkeypatch.setattr(
        chat_module,
        "refresh_vector_store",
        lambda: None,
    )

    response = client.post(
        "/chat",
        json={"question": "What is normalization?"},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == (
        "No documents have been uploaded yet"
    )


def test_chat_uses_default_top_k(monkeypatch):
    fake_store = object()
    captured = {}

    monkeypatch.setattr(
        chat_module,
        "refresh_vector_store",
        lambda: fake_store,
    )

    def fake_answer_question(
        retriever,
        question,
        top_k,
        workspace_id,
    ):
        captured["top_k"] = top_k
        return {"answer": "Test answer", "sources": []}

    monkeypatch.setattr(
        chat_module,
        "answer_question",
        fake_answer_question,
    )

    response = client.post(
        "/chat",
        json={"question": "Explain indexing"},
    )

    assert response.status_code == 200
    assert captured["top_k"] == 5
