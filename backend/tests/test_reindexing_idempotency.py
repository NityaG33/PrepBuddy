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
from services.document_version_service import get_current_processing_versions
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
    def __init__(self, handler):
        self.handler = handler

    def process(self, file_path: str):
        return self.handler(file_path)


def make_unit_vector(dim_index: int) -> np.ndarray:
    vector = np.zeros(EMBEDDING_DIMENSION, dtype="float32")
    vector[dim_index % EMBEDDING_DIMENSION] = 1.0
    return vector


def make_doc_with_paragraphs(paragraphs: list[str]) -> dict:
    return {
        "pages": [
            {
                "page_number": idx + 1,
                "blocks": [
                    {
                        "text": f"Section {idx + 1}",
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
            for idx, text in enumerate(paragraphs)
        ]
    }


def extract_document_vectors(store: FAISSStore, document_id: int) -> list[tuple[dict, np.ndarray]]:
    return [
        (doc.copy(), store.index.reconstruct(idx).copy())
        for idx, doc in enumerate(store.documents)
        if doc.get("document_id") == document_id
    ]


@pytest.fixture
def persisted_env(tmp_path, monkeypatch):
    # Redirect generation manager storage to an isolated temp directory.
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


def create_indexed_doc(db, workspace, tmp_path, name: str, **version_overrides):
    pdf_path = tmp_path / name
    pdf_path.write_bytes(f"%PDF-1.7\n{name}".encode("utf-8"))

    versions = get_current_processing_versions()
    versions.update(version_overrides)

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
    return document


def test_repeated_reindex_is_idempotent_across_disk_generations(
    persisted_env,
    monkeypatch,
):
    db = persisted_env["db"]
    tmp_path = persisted_env["tmp_path"]
    client = persisted_env["client"]

    ws1 = Workspace(name="Workspace One")
    ws2 = Workspace(name="Workspace Two")
    db.add_all([ws1, ws2])
    db.commit()
    db.refresh(ws1)
    db.refresh(ws2)

    doc1 = create_indexed_doc(
        db, ws1, tmp_path, "target.pdf", chunker_version="old-chunker-v0"
    )
    doc2 = create_indexed_doc(db, ws1, tmp_path, "peer-same-ws.pdf")
    doc3 = create_indexed_doc(db, ws2, tmp_path, "other-ws.pdf")

    vec_doc1_old = make_unit_vector(0)
    vec_doc2 = make_unit_vector(50)
    vec_doc3 = make_unit_vector(100)

    with store_module.vector_store_write() as store:
        store.add(
            np.vstack([vec_doc1_old, vec_doc2, vec_doc3]),
            [
                {
                    "document_id": doc1.id,
                    "workspace_id": ws1.id,
                    "filename": doc1.filename,
                    "text": "Stale target text",
                },
                {
                    "document_id": doc2.id,
                    "workspace_id": ws1.id,
                    "filename": doc2.filename,
                    "text": "Untouched peer document",
                },
                {
                    "document_id": doc3.id,
                    "workspace_id": ws2.id,
                    "filename": doc3.filename,
                    "text": "Untouched other workspace document",
                },
            ],
        )

    new_paragraphs = [
        "Updated target paragraph one.",
        "Updated target paragraph two.",
    ]
    monkeypatch.setattr(
        documents_api,
        "document_processing_pipeline",
        FakePipeline(lambda _path: make_doc_with_paragraphs(new_paragraphs)),
    )
    monkeypatch.setattr(
        documents_api,
        "generate_embeddings",
        lambda texts: np.vstack(
            [make_unit_vector(200 + i) for i in range(len(texts))]
        ),
    )

    seen_generations = []
    expected_removed_counts = [1, 2, 2]

    for expected_removed in expected_removed_counts:
        response = client.post(f"/documents/{doc1.id}/reindex")
        assert response.status_code == 200
        body = response.json()
        assert body["removed_chunks"] == expected_removed
        assert body["total_chunks"] == 2
        assert body["document_version"] == 1
        seen_generations.append(generation_manager.get_current_generation())

    # Each write created a new verified generation and rotated PREVIOUS.
    assert len(set(seen_generations)) == 3
    assert generation_manager.get_previous_generation() == seen_generations[-2]

    # Reload from disk (verifying manifest + metadata + index integrity).
    reloaded = generation_manager.load_current_generation()
    assert reloaded.index.ntotal == 4
    assert len(reloaded.documents) == 4

    doc1_entries = extract_document_vectors(reloaded, doc1.id)
    assert len(doc1_entries) == 2
    assert {entry[0]["chunk_id"] for entry in doc1_entries} == {
        f"{doc1.id}_chunk_0",
        f"{doc1.id}_chunk_1",
    }
    assert [entry[0]["text"] for entry in doc1_entries] == new_paragraphs

    # Other documents' metadata and exact embedding vectors are untouched.
    doc2_entries = extract_document_vectors(reloaded, doc2.id)
    doc3_entries = extract_document_vectors(reloaded, doc3.id)
    assert len(doc2_entries) == 1
    assert doc2_entries[0][0]["text"] == "Untouched peer document"
    assert np.array_equal(doc2_entries[0][1], vec_doc2)

    assert len(doc3_entries) == 1
    assert doc3_entries[0][0]["text"] == "Untouched other workspace document"
    assert np.array_equal(doc3_entries[0][1], vec_doc3)

    # Workspace-filtered search returns exact match inside each workspace.
    ws1_hits = reloaded.search(vec_doc2, top_k=2, workspace_id=ws1.id)
    assert ws1_hits[0]["document"]["document_id"] == doc2.id
    assert np.isclose(ws1_hits[0]["score"], 1.0)
    assert all(hit["document"]["workspace_id"] == ws1.id for hit in ws1_hits)

    ws2_hits = reloaded.search(vec_doc3, top_k=2, workspace_id=ws2.id)
    assert len(ws2_hits) == 1
    assert ws2_hits[0]["document"]["document_id"] == doc3.id
    assert np.isclose(ws2_hits[0]["score"], 1.0)

    # Database row stayed consistent with document_version unchanged.
    db.refresh(doc1)
    assert doc1.document_version == 1
    assert doc1.chunk_count == 2
    assert doc1.page_count == 2


def test_reindex_handles_growing_and_shrinking_chunk_counts(
    persisted_env,
    monkeypatch,
):
    db = persisted_env["db"]
    tmp_path = persisted_env["tmp_path"]
    client = persisted_env["client"]

    ws = Workspace(name="Workspace")
    db.add(ws)
    db.commit()
    db.refresh(ws)

    doc1 = create_indexed_doc(db, ws, tmp_path, "evolving.pdf")
    doc2 = create_indexed_doc(db, ws, tmp_path, "stable.pdf")
    vec_doc2 = make_unit_vector(77)

    with store_module.vector_store_write() as store:
        store.add(
            np.vstack([make_unit_vector(1), vec_doc2]),
            [
                {"document_id": doc1.id, "workspace_id": ws.id, "text": "v0"},
                {
                    "document_id": doc2.id,
                    "workspace_id": ws.id,
                    "text": "Stable doc",
                },
            ],
        )

    chunk_plans = [
        (["a", "b", "c"], 1),  # 1 -> 3 (grow)
        (["only one"], 3),     # 3 -> 1 (shrink)
        (["x", "y"], 1),       # 1 -> 2 (grow again)
    ]

    for step_idx, (paragraphs, expected_removed) in enumerate(chunk_plans):
        monkeypatch.setattr(
            documents_api,
            "document_processing_pipeline",
            FakePipeline(
                lambda _path, p=paragraphs: make_doc_with_paragraphs(p)
            ),
        )
        monkeypatch.setattr(
            documents_api,
            "generate_embeddings",
            lambda texts, offset=step_idx * 10: np.vstack(
                [make_unit_vector(offset + i) for i in range(len(texts))]
            ),
        )

        response = client.post(f"/documents/{doc1.id}/reindex")
        assert response.status_code == 200
        body = response.json()
        assert body["removed_chunks"] == expected_removed
        assert body["total_chunks"] == len(paragraphs)

        reloaded = generation_manager.load_current_generation()
        assert reloaded.index.ntotal == len(paragraphs) + 1
        assert [
            doc["text"]
            for doc, _ in extract_document_vectors(reloaded, doc1.id)
        ] == paragraphs

        doc2_entries = extract_document_vectors(reloaded, doc2.id)
        assert len(doc2_entries) == 1
        assert np.array_equal(doc2_entries[0][1], vec_doc2)


def test_reindex_restores_missing_vectors_without_duplicating_on_retry(
    persisted_env,
    monkeypatch,
):
    db = persisted_env["db"]
    tmp_path = persisted_env["tmp_path"]
    client = persisted_env["client"]

    ws = Workspace(name="Workspace")
    db.add(ws)
    db.commit()
    db.refresh(ws)

    doc1 = create_indexed_doc(db, ws, tmp_path, "missing-vectors.pdf")
    doc2 = create_indexed_doc(db, ws, tmp_path, "healthy.pdf")
    vec_doc2 = make_unit_vector(33)

    # Seed only doc2 in FAISS (simulating missing vectors for doc1).
    with store_module.vector_store_write() as store:
        store.add(
            np.vstack([vec_doc2]),
            [
                {
                    "document_id": doc2.id,
                    "workspace_id": ws.id,
                    "text": "Healthy doc",
                }
            ],
        )

    paragraphs = ["Restored chunk one.", "Restored chunk two."]
    monkeypatch.setattr(
        documents_api,
        "document_processing_pipeline",
        FakePipeline(lambda _path: make_doc_with_paragraphs(paragraphs)),
    )
    monkeypatch.setattr(
        documents_api,
        "generate_embeddings",
        lambda texts: np.vstack(
            [make_unit_vector(150 + i) for i in range(len(texts))]
        ),
    )

    first = client.post(f"/documents/{doc1.id}/reindex")
    assert first.status_code == 200
    assert first.json()["removed_chunks"] == 0
    assert first.json()["total_chunks"] == 2

    second = client.post(f"/documents/{doc1.id}/reindex")
    assert second.status_code == 200
    assert second.json()["removed_chunks"] == 2
    assert second.json()["total_chunks"] == 2

    reloaded = generation_manager.load_current_generation()
    assert reloaded.index.ntotal == 3
    assert len(extract_document_vectors(reloaded, doc1.id)) == 2
    assert np.array_equal(
        extract_document_vectors(reloaded, doc2.id)[0][1],
        vec_doc2,
    )


def test_failed_reindex_keeps_previous_good_generation_active(
    persisted_env,
    monkeypatch,
):
    db = persisted_env["db"]
    tmp_path = persisted_env["tmp_path"]
    client = persisted_env["client"]

    ws = Workspace(name="Workspace")
    db.add(ws)
    db.commit()
    db.refresh(ws)

    doc = create_indexed_doc(db, ws, tmp_path, "notes.pdf")

    with store_module.vector_store_write() as store:
        store.add(
            np.vstack([make_unit_vector(0)]),
            [
                {
                    "document_id": doc.id,
                    "workspace_id": ws.id,
                    "text": "Initial chunk",
                }
            ],
        )

    good_paragraphs = ["Good reindexed chunk."]
    monkeypatch.setattr(
        documents_api,
        "document_processing_pipeline",
        FakePipeline(lambda _path: make_doc_with_paragraphs(good_paragraphs)),
    )
    monkeypatch.setattr(
        documents_api,
        "generate_embeddings",
        lambda texts: np.vstack(
            [make_unit_vector(20 + i) for i in range(len(texts))]
        ),
    )

    first = client.post(f"/documents/{doc.id}/reindex")
    assert first.status_code == 200
    good_generation_id = generation_manager.get_current_generation()

    def failing_handler(_path):
        raise RuntimeError("transient parser crash")

    monkeypatch.setattr(
        documents_api,
        "document_processing_pipeline",
        FakePipeline(failing_handler),
    )

    failed = client.post(f"/documents/{doc.id}/reindex")
    assert failed.status_code == 500
    assert generation_manager.get_current_generation() == good_generation_id

    reloaded = generation_manager.load_current_generation()
    assert [
        chunk["text"] for chunk, _ in extract_document_vectors(reloaded, doc.id)
    ] == good_paragraphs

    # Recovery run succeeds cleanly from the untouched good generation.
    monkeypatch.setattr(
        documents_api,
        "document_processing_pipeline",
        FakePipeline(lambda _path: make_doc_with_paragraphs(good_paragraphs)),
    )
    recovered = client.post(f"/documents/{doc.id}/reindex")
    assert recovered.status_code == 200
    assert recovered.json()["removed_chunks"] == 1

    db.refresh(doc)
    assert doc.error_message is None
    assert doc.status == "indexed"
