from contextlib import contextmanager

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
from core.config import BASE_DIR
from core.index_config import EMBEDDING_DIMENSION
from db.database import Base, get_db
from db.models import Document, Workspace
from services.document_version_service import get_current_processing_versions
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
    def __init__(self, result):
        self.result = result

    def process(self, _file_path: str):
        return self.result


def make_unit_vector(dim_index: int) -> np.ndarray:
    vector = np.zeros(EMBEDDING_DIMENSION, dtype="float32")
    vector[dim_index % EMBEDDING_DIMENSION] = 1.0
    return vector


def sample_doc(text: str) -> dict:
    return {
        "pages": [
            {
                "page_number": 1,
                "blocks": [
                    {
                        "text": "Heading",
                        "block_type": "heading",
                        "heading_level": 1,
                    },
                    {
                        "text": text,
                        "block_type": "paragraph",
                        "heading_level": None,
                    },
                ],
            }
        ]
    }


@pytest.fixture
def consistency_env(tmp_path, monkeypatch):
    vector_root = tmp_path / "vector_store"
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
        "tmp_path": tmp_path,
    }

    session.close()
    engine.dispose()
    store_module.vector_store = None
    store_module.loaded_generation_id = None


def seed_stale_document(db, tmp_path, name="doc.pdf"):
    workspace = Workspace(name="Workspace")
    db.add(workspace)
    db.flush()

    pdf_path = tmp_path / name
    pdf_path.write_bytes(b"%PDF-1.7\nconsistent content")

    versions = get_current_processing_versions()
    versions["chunker_version"] = "old-chunker-v0"

    document = Document(
        workspace_id=workspace.id,
        filename=name,
        file_path=str(pdf_path),
        status="indexed",
        page_count=1,
        chunk_count=1,
        document_version=1,
        **versions,
    )
    db.add(document)
    db.commit()
    db.refresh(document)

    with store_module.vector_store_write() as store:
        store.add(
            np.vstack([make_unit_vector(0)]),
            [
                {
                    "document_id": document.id,
                    "workspace_id": workspace.id,
                    "filename": name,
                    "text": "Old indexed chunk",
                }
            ],
        )

    return workspace, document, pdf_path


def test_vector_store_write_failure_preserves_db_and_previous_generation(
    consistency_env,
    monkeypatch,
):
    db = consistency_env["db"]
    client = consistency_env["client"]
    _, document, _ = seed_stale_document(db, consistency_env["tmp_path"])
    original_gen_id = generation_manager.get_current_generation()

    monkeypatch.setattr(
        documents_api,
        "document_processing_pipeline",
        FakePipeline(sample_doc("New text that will not persist.")),
    )
    monkeypatch.setattr(
        documents_api,
        "generate_embeddings",
        lambda texts: np.vstack([make_unit_vector(5) for _ in texts]),
    )

    @contextmanager
    def failing_write():
        raise RuntimeError("disk full while saving generation")
        yield

    monkeypatch.setattr(documents_api, "vector_store_write", failing_write)

    response = client.post(f"/documents/{document.id}/reindex")

    assert response.status_code == 500
    assert "disk full" not in response.json()["detail"]

    db.refresh(document)
    assert document.status == "indexed"
    assert document.chunker_version == "old-chunker-v0"
    assert "disk full while saving generation" in document.error_message

    assert generation_manager.get_current_generation() == original_gen_id
    reloaded = generation_manager.load_current_generation()
    assert [doc["text"] for doc in reloaded.documents] == ["Old indexed chunk"]


def test_db_commit_failure_after_faiss_write_rolls_back_generation(
    consistency_env,
    monkeypatch,
):
    db = consistency_env["db"]
    client = consistency_env["client"]
    _, document, _ = seed_stale_document(db, consistency_env["tmp_path"])
    original_gen_id = generation_manager.get_current_generation()

    monkeypatch.setattr(
        documents_api,
        "document_processing_pipeline",
        FakePipeline(sample_doc("New text that must be rolled back.")),
    )
    monkeypatch.setattr(
        documents_api,
        "generate_embeddings",
        lambda texts: np.vstack([make_unit_vector(12) for _ in texts]),
    )

    real_commit = db.commit
    attempts = {"count": 0}

    def fail_first_commit():
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise RuntimeError("database deadlock on commit")
        return real_commit()

    monkeypatch.setattr(db, "commit", fail_first_commit)

    response = client.post(f"/documents/{document.id}/reindex")

    assert response.status_code == 500
    assert "deadlock" not in response.json()["detail"]

    # Both disk pointer and in-memory store rolled back to the prior generation.
    assert generation_manager.get_current_generation() == original_gen_id
    reloaded = generation_manager.load_current_generation()
    assert [doc["text"] for doc in reloaded.documents] == ["Old indexed chunk"]
    assert [
        doc["text"] for doc in store_module.get_vector_store().documents
    ] == ["Old indexed chunk"]
    assert store_module.loaded_generation_id == original_gen_id

    # DB kept the old version and recorded the failure.
    db.refresh(document)
    assert document.status == "indexed"
    assert document.chunker_version == "old-chunker-v0"
    assert "database deadlock on commit" in document.error_message


def test_traceability_links_document_and_indexed_chunks(
    consistency_env,
    monkeypatch,
):
    db = consistency_env["db"]
    client = consistency_env["client"]
    workspace, document, pdf_path = seed_stale_document(
        db,
        consistency_env["tmp_path"],
    )

    monkeypatch.setattr(
        documents_api,
        "document_processing_pipeline",
        FakePipeline(sample_doc("Traceable reindexed content.")),
    )
    monkeypatch.setattr(
        documents_api,
        "generate_embeddings",
        lambda texts: np.vstack([make_unit_vector(21) for _ in texts]),
    )

    response = client.post(f"/documents/{document.id}/reindex")
    assert response.status_code == 200

    db.refresh(document)
    expected_hash = calculate_file_hash(str(pdf_path))
    assert document.content_hash == expected_hash

    reloaded = generation_manager.load_current_generation()
    assert len(reloaded.documents) == 1
    chunk = reloaded.documents[0]

    assert chunk["document_id"] == document.id
    assert chunk["workspace_id"] == workspace.id
    assert chunk["filename"] == document.filename
    assert chunk["content_hash"] == document.content_hash

    for component in get_current_processing_versions():
        assert chunk[component] == getattr(document, component)


def test_vector_store_root_is_anchored_to_base_dir():
    # Access via module attribute from import (unpatched in this test).
    import importlib
    import vectorstore.generation_manager as gm

    importlib.reload(gm)
    assert gm.VECTOR_STORE_ROOT.is_absolute()
    assert gm.VECTOR_STORE_ROOT == BASE_DIR / "data" / "vector_store"


def test_rollback_to_none_clears_current_pointer(tmp_path, monkeypatch):
    vector_root = tmp_path / "vs"
    vector_root.mkdir()
    current_file = vector_root / "CURRENT"
    current_file.write_text("gen_abc123", encoding="utf-8")

    monkeypatch.setattr(generation_manager, "VECTOR_STORE_ROOT", vector_root)
    monkeypatch.setattr(generation_manager, "CURRENT_FILE", current_file)
    monkeypatch.setattr(
        generation_manager,
        "_GENERATION_FILE_LOCK",
        FileLock(str(vector_root / ".generation.lock")),
    )

    generation_manager.rollback_to_generation(None)
    assert not current_file.exists()
