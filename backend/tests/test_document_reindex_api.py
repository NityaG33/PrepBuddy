from contextlib import contextmanager

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

import api.documents as documents_api
from core.index_config import EMBEDDING_DIMENSION, INDEX_VERSION
from db.database import Base, get_db
from db.models import Document, Workspace
from services.document_version_service import (
    get_current_processing_versions,
    is_document_stale,
)
from services.hash_service import calculate_file_hash
from vectorstore.faiss_store import FAISSStore


class FakeTokenCountService:
    def count_tokens(self, text: str) -> int:
        return len(text.split())

    def get_last_tokens(self, text: str, num_tokens: int) -> str:
        return " ".join(text.split()[-num_tokens:])

    def split_text(self, text: str, max_tokens: int) -> list[str]:
        words = text.split()
        return [
            " ".join(words[i:i + max_tokens])
            for i in range(0, len(words), max_tokens)
        ]


class FakePipeline:
    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error
        self.calls = []

    def process(self, file_path: str):
        self.calls.append(file_path)
        if self.error is not None:
            raise self.error
        return self.result


def make_basis_vectors(count: int, offset: int = 0) -> np.ndarray:
    """Create deterministic unit vectors matching EMBEDDING_DIMENSION."""
    vectors = np.zeros((count, EMBEDDING_DIMENSION), dtype="float32")
    for idx in range(count):
        vectors[idx, (idx + offset) % EMBEDDING_DIMENSION] = 1.0
    return vectors


def sample_normalized_document():
    return {
        "pages": [
            {
                "page_number": 1,
                "blocks": [
                    {
                        "text": "Overview",
                        "block_type": "heading",
                        "heading_level": 1,
                    },
                    {
                        "text": "Freshly reindexed content on page one.",
                        "block_type": "paragraph",
                        "heading_level": None,
                    },
                ],
            },
            {
                "page_number": 2,
                "blocks": [
                    {
                        "text": "Summary",
                        "block_type": "heading",
                        "heading_level": 1,
                    },
                    {
                        "text": "Updated summary content on page two.",
                        "block_type": "paragraph",
                        "heading_level": None,
                    },
                ],
            },
        ]
    }


@pytest.fixture
def test_env(monkeypatch):
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    TestingSession = sessionmaker(bind=engine)
    session = TestingSession()

    store = FAISSStore(dimension=EMBEDDING_DIMENSION)
    write_calls = 0

    @contextmanager
    def fake_vector_store_write():
        nonlocal write_calls
        write_calls += 1
        yield store

    monkeypatch.setattr(
        documents_api,
        "vector_store_write",
        fake_vector_store_write,
    )
    monkeypatch.setattr(
        documents_api,
        "token_count_service",
        FakeTokenCountService(),
    )

    app = FastAPI()
    app.include_router(documents_api.router)

    def override_get_db():
        yield session

    app.dependency_overrides[get_db] = override_get_db
    client = TestClient(app)

    yield {
        "client": client,
        "db": session,
        "store": store,
        "get_write_calls": lambda: write_calls,
    }

    session.close()
    engine.dispose()


def seed_workspace_and_document(
    db,
    file_path: str,
    *,
    status: str = "indexed",
    document_version: int = 1,
    error_message: str | None = None,
    **version_overrides,
):
    workspace = Workspace(name="Test Workspace")
    db.add(workspace)
    db.flush()

    versions = get_current_processing_versions()
    versions.update(version_overrides)

    document = Document(
        workspace_id=workspace.id,
        filename="study-notes.pdf",
        file_path=file_path,
        status=status,
        page_count=1,
        chunk_count=1,
        document_version=document_version,
        error_message=error_message,
        **versions,
    )
    db.add(document)
    db.commit()
    db.refresh(document)

    return workspace, document


def test_reindex_stale_document_updates_versions_and_replaces_vectors(
    test_env,
    tmp_path,
    monkeypatch,
):
    pdf_path = tmp_path / "study-notes.pdf"
    pdf_path.write_bytes(b"%PDF-1.7\nstudy notes")

    workspace, document = seed_workspace_and_document(
        test_env["db"],
        str(pdf_path),
        status="indexed",
        document_version=1,
        chunker_version="old-chunker-v0",
        error_message="previous transient failure",
    )

    store = test_env["store"]
    store.add(
        make_basis_vectors(2),
        [
            {"document_id": document.id, "text": "Old stale chunk"},
            {"document_id": 999, "text": "Other document chunk"},
        ],
    )

    pipeline = FakePipeline(result=sample_normalized_document())
    monkeypatch.setattr(
        documents_api,
        "document_processing_pipeline",
        pipeline,
    )
    monkeypatch.setattr(
        documents_api,
        "generate_embeddings",
        lambda texts: make_basis_vectors(len(texts), offset=10),
    )

    response = test_env["client"].post(f"/documents/{document.id}/reindex")

    assert response.status_code == 200
    body = response.json()
    assert body == {
        "document_id": document.id,
        "workspace_id": workspace.id,
        "filename": "study-notes.pdf",
        "status": "indexed",
        "document_version": 1,
        "total_pages": 2,
        "total_chunks": 2,
        "removed_chunks": 1,
        "index_version": INDEX_VERSION,
        "message": "Document re-indexed successfully",
    }

    test_env["db"].refresh(document)
    assert document.status == "indexed"
    assert document.document_version == 1
    assert document.page_count == 2
    assert document.chunk_count == 2
    assert document.content_hash == calculate_file_hash(str(pdf_path))
    assert document.error_message is None
    assert is_document_stale(document) is False

    for component, current_version in get_current_processing_versions().items():
        assert getattr(document, component) == current_version

    # Confirm the workspace listing now reports the document as current.
    list_response = test_env["client"].get(
        f"/documents/workspace/{workspace.id}"
    )
    assert list_response.status_code == 200
    listed_doc = list_response.json()["documents"][0]
    assert listed_doc["version_status"] == "current"
    assert listed_doc["is_stale"] is False

    # Confirm only the target document's chunks were replaced.
    assert store.index.ntotal == 3
    assert [doc["text"] for doc in store.documents] == [
        "Other document chunk",
        "Freshly reindexed content on page one.",
        "Updated summary content on page two.",
    ]
    assert test_env["get_write_calls"]() == 1


def test_reindex_missing_document_returns_404(test_env):
    response = test_env["client"].post("/documents/999/reindex")

    assert response.status_code == 404
    assert response.json()["detail"] == "Document not found"
    assert test_env["get_write_calls"]() == 0


@pytest.mark.parametrize("status", ["processing", "uploaded", "failed"])
def test_reindex_invalid_document_state_returns_409(
    test_env,
    tmp_path,
    monkeypatch,
    status,
):
    pdf_path = tmp_path / "study-notes.pdf"
    pdf_path.write_bytes(b"%PDF-1.7\n")

    _, document = seed_workspace_and_document(
        test_env["db"],
        str(pdf_path),
        status=status,
    )

    pipeline = FakePipeline(result=sample_normalized_document())
    monkeypatch.setattr(
        documents_api,
        "document_processing_pipeline",
        pipeline,
    )

    response = test_env["client"].post(f"/documents/{document.id}/reindex")

    assert response.status_code == 409
    assert status in response.json()["detail"]
    assert pipeline.calls == []
    assert test_env["get_write_calls"]() == 0

    test_env["db"].refresh(document)
    assert document.status == status


def test_reindex_missing_pdf_file_returns_404_and_preserves_working_index(
    test_env,
    tmp_path,
    monkeypatch,
):
    missing_path = tmp_path / "deleted.pdf"
    _, document = seed_workspace_and_document(
        test_env["db"],
        str(missing_path),
        status="indexed",
        chunker_version="old-chunker-v0",
    )

    store = test_env["store"]
    store.add(
        make_basis_vectors(1),
        [{"document_id": document.id, "text": "Existing working chunk"}],
    )

    pipeline = FakePipeline(result=sample_normalized_document())
    monkeypatch.setattr(
        documents_api,
        "document_processing_pipeline",
        pipeline,
    )

    response = test_env["client"].post(f"/documents/{document.id}/reindex")

    assert response.status_code == 404
    assert response.json()["detail"] == "Source PDF file not found"
    assert pipeline.calls == []
    assert test_env["get_write_calls"]() == 0

    test_env["db"].refresh(document)
    assert document.status == "indexed"
    assert document.chunker_version == "old-chunker-v0"
    assert "PDF file not found" in document.error_message
    assert [doc["text"] for doc in store.documents] == [
        "Existing working chunk"
    ]


def test_reindex_empty_pdf_returns_422_and_preserves_working_index(
    test_env,
    tmp_path,
    monkeypatch,
):
    pdf_path = tmp_path / "empty.pdf"
    pdf_path.write_bytes(b"%PDF-1.7\n")

    _, document = seed_workspace_and_document(
        test_env["db"],
        str(pdf_path),
        status="indexed",
        chunker_version="old-chunker-v0",
    )

    store = test_env["store"]
    store.add(
        make_basis_vectors(1),
        [{"document_id": document.id, "text": "Existing working chunk"}],
    )

    monkeypatch.setattr(
        documents_api,
        "document_processing_pipeline",
        FakePipeline(result={"pages": [{"page_number": 1, "blocks": []}]}),
    )

    response = test_env["client"].post(f"/documents/{document.id}/reindex")

    assert response.status_code == 422
    assert "No text could be extracted" in response.json()["detail"]
    assert test_env["get_write_calls"]() == 0

    test_env["db"].refresh(document)
    assert document.status == "indexed"
    assert document.chunker_version == "old-chunker-v0"
    assert "No text could be extracted" in document.error_message
    assert [doc["text"] for doc in store.documents] == [
        "Existing working chunk"
    ]


def test_reindex_processing_failure_returns_500_without_leaking_details(
    test_env,
    tmp_path,
    monkeypatch,
):
    pdf_path = tmp_path / "corrupt.pdf"
    pdf_path.write_bytes(b"%PDF-1.7\n")

    _, document = seed_workspace_and_document(
        test_env["db"],
        str(pdf_path),
        status="indexed",
        chunker_version="old-chunker-v0",
    )

    store = test_env["store"]
    store.add(
        make_basis_vectors(1),
        [{"document_id": document.id, "text": "Existing working chunk"}],
    )

    monkeypatch.setattr(
        documents_api,
        "document_processing_pipeline",
        FakePipeline(error=RuntimeError("secret internal parser traceback")),
    )

    response = test_env["client"].post(f"/documents/{document.id}/reindex")

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "An unexpected error occurred while re-indexing the document"
    )
    assert "secret internal parser traceback" not in response.json()["detail"]
    assert test_env["get_write_calls"]() == 0

    test_env["db"].refresh(document)
    assert document.status == "indexed"
    assert document.chunker_version == "old-chunker-v0"
    assert "secret internal parser traceback" in document.error_message
    assert [doc["text"] for doc in store.documents] == [
        "Existing working chunk"
    ]


def test_reindex_embedding_failure_returns_500_and_preserves_working_index(
    test_env,
    tmp_path,
    monkeypatch,
):
    pdf_path = tmp_path / "notes.pdf"
    pdf_path.write_bytes(b"%PDF-1.7\n")

    _, document = seed_workspace_and_document(
        test_env["db"],
        str(pdf_path),
        status="indexed",
        chunker_version="old-chunker-v0",
    )

    store = test_env["store"]
    store.add(
        make_basis_vectors(1),
        [{"document_id": document.id, "text": "Existing working chunk"}],
    )

    monkeypatch.setattr(
        documents_api,
        "document_processing_pipeline",
        FakePipeline(result=sample_normalized_document()),
    )

    def failing_embeddings(_texts):
        raise RuntimeError("embedding model out of memory")

    monkeypatch.setattr(
        documents_api,
        "generate_embeddings",
        failing_embeddings,
    )

    response = test_env["client"].post(f"/documents/{document.id}/reindex")

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "An unexpected error occurred while re-indexing the document"
    )
    assert "embedding model out of memory" not in response.json()["detail"]
    assert test_env["get_write_calls"]() == 0

    test_env["db"].refresh(document)
    assert document.status == "indexed"
    assert document.chunker_version == "old-chunker-v0"
    assert "embedding model out of memory" in document.error_message
    assert [doc["text"] for doc in store.documents] == [
        "Existing working chunk"
    ]
