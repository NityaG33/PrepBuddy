from contextlib import contextmanager
from unittest.mock import patch

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from api import documents, workspaces
from db.database import Base
from db.models import Document, Workspace


class FakeVectorStore:
    def __init__(self):
        self.removed_document_ids = []

    def remove_document(self, document_id):
        self.removed_document_ids.append(document_id)
        return 2

    def remove_documents(self, document_ids):
        self.removed_document_ids.extend(sorted(document_ids))
        return 3


def fake_vector_store_write(vector_store):
    @contextmanager
    def write():
        yield vector_store

    return write


def create_session():
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    session = sessionmaker(bind=engine)()
    return engine, session


def test_delete_document_removes_vectors_record_and_upload(tmp_path):
    engine, db = create_session()
    try:
        workspace = Workspace(name="Test workspace")
        db.add(workspace)
        db.flush()

        file_path = tmp_path / "document.pdf"
        file_path.write_bytes(b"%PDF-1.7")
        document = Document(
            workspace_id=workspace.id,
            filename="document.pdf",
            file_path=str(file_path),
            status="indexed",
        )
        db.add(document)
        db.commit()
        document_id = document.id
        vector_store = FakeVectorStore()

        with patch.object(
            documents,
            "vector_store_write",
            fake_vector_store_write(vector_store),
        ):
            result = documents.delete_document(document_id, db)

        assert result["removed_chunks"] == 2
        assert vector_store.removed_document_ids == [document_id]
        assert db.get(Document, document_id) is None
        assert not file_path.exists()
    finally:
        db.close()
        engine.dispose()


def test_delete_document_preserves_record_when_vector_update_fails(tmp_path):
    engine, db = create_session()
    try:
        workspace = Workspace(name="Test workspace")
        db.add(workspace)
        db.flush()

        file_path = tmp_path / "document.pdf"
        file_path.write_bytes(b"%PDF-1.7")
        document = Document(
            workspace_id=workspace.id,
            filename="document.pdf",
            file_path=str(file_path),
            status="indexed",
        )
        db.add(document)
        db.commit()
        document_id = document.id

        @contextmanager
        def failing_write():
            raise RuntimeError("Vector store update failed")
            yield

        with patch.object(
            documents,
            "vector_store_write",
            failing_write,
        ):
            with pytest.raises(
                RuntimeError,
                match="Vector store update failed",
            ):
                documents.delete_document(document_id, db)

        assert db.get(Document, document_id) is not None
        assert file_path.exists()
    finally:
        db.close()
        engine.dispose()


def test_delete_workspace_documents_removes_vectors_and_uploads(tmp_path):
    engine, db = create_session()
    try:
        workspace = Workspace(name="Test workspace")
        db.add(workspace)
        db.flush()

        file_paths = [tmp_path / "first.pdf", tmp_path / "second.pdf"]
        documents_to_delete = []
        for index, file_path in enumerate(file_paths):
            file_path.write_bytes(b"%PDF-1.7")
            documents_to_delete.append(
                Document(
                    workspace_id=workspace.id,
                    filename=f"document-{index}.pdf",
                    file_path=str(file_path),
                    status="indexed",
                )
            )
        db.add_all(documents_to_delete)
        db.commit()
        document_ids = sorted(
            document.id for document in documents_to_delete
        )
        workspace_id = workspace.id
        vector_store = FakeVectorStore()

        with patch.object(
            workspaces,
            "vector_store_write",
            fake_vector_store_write(vector_store),
        ):
            result = workspaces.delete_workspace_documents(workspace_id, db)

        assert result["deleted_documents"] == 2
        assert result["removed_chunks"] == 3
        assert vector_store.removed_document_ids == document_ids
        assert db.query(Document).filter_by(
            workspace_id=workspace_id
        ).count() == 0
        assert all(not file_path.exists() for file_path in file_paths)
    finally:
        db.close()
        engine.dispose()
