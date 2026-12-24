from pathlib import Path

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from filelock import FileLock
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

import api.documents as documents_api
import vectorstore.generation_manager as generation_manager
import vectorstore.store as store_module
from core.index_config import EMBEDDING_DIMENSION
from db.database import Base, get_db
from db.models import Document, Workspace
from services.document_version_service import (
    get_current_processing_versions,
    is_document_stale,
)
from services.hash_service import calculate_file_hash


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
    def __init__(self, pages: list[dict]):
        self.pages = pages

    def process(self, _file_path: str) -> dict:
        return {"pages": self.pages}


def make_unit_vector(dim_index: int) -> np.ndarray:
    vector = np.zeros(EMBEDDING_DIMENSION, dtype="float32")
    vector[dim_index % EMBEDDING_DIMENSION] = 1.0
    return vector


@pytest.fixture
def lifecycle_env(tmp_path, monkeypatch):
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    vector_root = tmp_path / "vector_store"

    monkeypatch.setattr(documents_api, "UPLOAD_DIR", upload_dir)
    monkeypatch.setattr(generation_manager, "VECTOR_STORE_ROOT", vector_root)
    monkeypatch.setattr(
        generation_manager,
        "GENERATIONS_DIR",
        vector_root / "generations",
    )
    monkeypatch.setattr(
        generation_manager,
        "CURRENT_FILE",
        vector_root / "CURRENT",
    )
    monkeypatch.setattr(
        generation_manager,
        "PREVIOUS_FILE",
        vector_root / "PREVIOUS",
    )
    monkeypatch.setattr(
        generation_manager,
        "_GENERATION_FILE_LOCK",
        FileLock(str(vector_root / ".generation.lock")),
    )
    monkeypatch.setattr(
        documents_api,
        "token_count_service",
        FakeTokenCountService(),
    )

    store_module.vector_store = None
    store_module.loaded_generation_id = None

    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    TestingSession = sessionmaker(bind=engine)
    session = TestingSession()

    app = FastAPI()
    app.include_router(documents_api.router)

    def override_get_db():
        yield session

    app.dependency_overrides[get_db] = override_get_db
    client = TestClient(app)

    yield {
        "client": client,
        "db": session,
    }

    session.close()
    engine.dispose()
    store_module.vector_store = None
    store_module.loaded_generation_id = None


def test_full_document_lifecycle_end_to_end(lifecycle_env, monkeypatch):
    client = lifecycle_env["client"]
    db = lifecycle_env["db"]

    workspace = Workspace(name="Interview Prep")
    db.add(workspace)
    db.commit()
    db.refresh(workspace)

    # 1. Upload -> process -> chunk -> embed -> index.
    initial_pages = [
        {
            "page_number": 1,
            "blocks": [
                {
                    "text": "Binary Search",
                    "block_type": "heading",
                    "heading_level": 1,
                },
                {
                    "text": "Binary search runs in logarithmic time.",
                    "block_type": "paragraph",
                    "heading_level": None,
                },
            ],
        }
    ]
    monkeypatch.setattr(
        documents_api,
        "document_processing_pipeline",
        FakePipeline(initial_pages),
    )
    monkeypatch.setattr(
        documents_api,
        "generate_embeddings",
        lambda texts: np.vstack(
            [make_unit_vector(i) for i in range(len(texts))]
        ),
    )

    upload_response = client.post(
        "/documents/upload",
        data={"workspace_id": str(workspace.id)},
        files={
            "file": (
                "algorithms.pdf",
                b"%PDF-1.7\nalgorithms study guide",
                "application/pdf",
            )
        },
    )
    assert upload_response.status_code == 200
    uploaded = upload_response.json()
    doc_id = uploaded["document_id"]
    assert uploaded["status"] == "indexed"
    assert uploaded["total_pages"] == 1
    assert uploaded["total_chunks"] == 1

    document = db.get(Document, doc_id)
    assert document is not None
    assert document.document_version == 1
    assert Path(document.file_path).is_file()
    expected_hash = calculate_file_hash(document.file_path)
    assert document.content_hash == expected_hash
    assert is_document_stale(document) is False

    # 2. Version detection reports the freshly indexed document as current.
    list_current = client.get(f"/documents/workspace/{workspace.id}")
    assert list_current.status_code == 200
    doc_entry = list_current.json()["documents"][0]
    assert doc_entry["version_status"] == "current"
    assert doc_entry["is_stale"] is False
    assert doc_entry["outdated_components"] == []

    # 3. Stale detection triggers when a processing version falls behind.
    document.chunker_version = "structure-aware-v0"
    db.commit()
    db.refresh(document)
    assert is_document_stale(document) is True

    list_stale = client.get(f"/documents/workspace/{workspace.id}")
    assert list_stale.status_code == 200
    stale_entry = list_stale.json()["documents"][0]
    assert stale_entry["version_status"] == "outdated"
    assert stale_entry["is_stale"] is True
    assert stale_entry["outdated_components"][0]["component"] == (
        "chunker_version"
    )

    # 4. Re-index using updated pipeline output (1 chunk -> 2 chunks).
    upgraded_pages = [
        {
            "page_number": 1,
            "blocks": [
                {
                    "text": "Binary Search",
                    "block_type": "heading",
                    "heading_level": 1,
                },
                {
                    "text": "Binary search divides the search space in half.",
                    "block_type": "paragraph",
                    "heading_level": None,
                },
            ],
        },
        {
            "page_number": 2,
            "blocks": [
                {
                    "text": "Complexity",
                    "block_type": "heading",
                    "heading_level": 1,
                },
                {
                    "text": "Time complexity is O(log n) and space is O(1).",
                    "block_type": "paragraph",
                    "heading_level": None,
                },
            ],
        },
    ]
    monkeypatch.setattr(
        documents_api,
        "document_processing_pipeline",
        FakePipeline(upgraded_pages),
    )
    monkeypatch.setattr(
        documents_api,
        "generate_embeddings",
        lambda texts: np.vstack(
            [make_unit_vector(40 + i) for i in range(len(texts))]
        ),
    )

    reindex_first = client.post(f"/documents/{doc_id}/reindex")
    assert reindex_first.status_code == 200
    body_first = reindex_first.json()
    assert body_first["removed_chunks"] == 1
    assert body_first["total_chunks"] == 2
    assert body_first["total_pages"] == 2
    assert body_first["document_version"] == 1

    # Confirm document is current again and persisted chunks match traceability.
    db.refresh(document)
    assert document.document_version == 1
    assert is_document_stale(document) is False

    reloaded = generation_manager.load_current_generation()
    assert reloaded.index.ntotal == 2
    current_versions = get_current_processing_versions()
    for chunk in reloaded.documents:
        assert chunk["document_id"] == doc_id
        assert chunk["workspace_id"] == workspace.id
        assert chunk["content_hash"] == expected_hash
        for key, value in current_versions.items():
            assert chunk[key] == value

    # 5. Re-index a second time -> idempotent, zero duplicates.
    reindex_second = client.post(f"/documents/{doc_id}/reindex")
    assert reindex_second.status_code == 200
    assert reindex_second.json()["removed_chunks"] == 2
    assert reindex_second.json()["total_chunks"] == 2
    assert reindex_second.json()["document_version"] == 1

    reloaded_after_second = generation_manager.load_current_generation()
    assert reloaded_after_second.index.ntotal == 2

    # 6. Delete document -> vectors, DB row, and PDF file are all removed.
    stored_file_path = Path(document.file_path)
    delete_response = client.delete(f"/documents/{doc_id}")
    assert delete_response.status_code == 200
    assert delete_response.json()["removed_chunks"] == 2
    assert db.get(Document, doc_id) is None
    assert not stored_file_path.exists()

    reloaded_after_delete = generation_manager.load_current_generation()
    assert reloaded_after_delete.index.ntotal == 0
    assert reloaded_after_delete.documents == []
