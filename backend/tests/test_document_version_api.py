
import pytest

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from api.documents import list_workspace_documents
from db.database import Base
from db.models import Document, Workspace

from core.index_config import INDEX_VERSION
from core.processing_versions import (
    PROCESSOR_VERSION,
    NORMALIZER_VERSION,
    CHUNKER_VERSION,
    EMBEDDING_VERSION,
)


@pytest.fixture
def db_session():
    engine = create_engine("sqlite://")

    Base.metadata.create_all(engine)

    TestingSession = sessionmaker(bind=engine)
    session = TestingSession()

    yield session

    session.close()
    engine.dispose()


def create_indexed_document(db, workspace, **overrides):

    versions = {
        "processor_version": PROCESSOR_VERSION,
        "normalizer_version": NORMALIZER_VERSION,
        "chunker_version": CHUNKER_VERSION,
        "embedding_version": EMBEDDING_VERSION,
        "index_version": INDEX_VERSION,
    }

    versions.update(overrides)

    document = Document(
        workspace_id=workspace.id,
        filename="test.pdf",
        file_path="test.pdf",
        status="indexed",
        page_count=10,
        chunk_count=20,
        **versions,
    )

    db.add(document)
    db.commit()
    db.refresh(document)

    return document


def test_current_document_is_reported_as_current(db_session):

    workspace = Workspace(name="Test workspace")

    db_session.add(workspace)
    db_session.commit()
    db_session.refresh(workspace)

    create_indexed_document(db_session, workspace)

    response = list_workspace_documents(
        workspace.id,
        db_session,
    )

    document = response["documents"][0]

    assert document["version_status"] == "current"
    assert document["is_stale"] is False
    assert document["outdated_components"] == []


def test_outdated_document_is_reported_correctly(db_session):

    workspace = Workspace(name="Test workspace")

    db_session.add(workspace)
    db_session.commit()
    db_session.refresh(workspace)

    create_indexed_document(
        db_session,
        workspace,
        chunker_version="old-chunker-v0",
    )

    response = list_workspace_documents(
        workspace.id,
        db_session,
    )

    document = response["documents"][0]

    assert document["version_status"] == "outdated"
    assert document["is_stale"] is True

    assert document["outdated_components"] == [
        {
            "component": "chunker_version",
            "stored_version": "old-chunker-v0",
            "current_version": CHUNKER_VERSION,
        }
    ]


def test_legacy_document_with_missing_versions_is_outdated(db_session):

    workspace = Workspace(name="Test workspace")

    db_session.add(workspace)
    db_session.commit()
    db_session.refresh(workspace)

    create_indexed_document(
        db_session,
        workspace,
        processor_version=None,
        normalizer_version=None,
        chunker_version=None,
        embedding_version=None,
        index_version=None,
    )

    response = list_workspace_documents(
        workspace.id,
        db_session,
    )

    document = response["documents"][0]

    assert document["version_status"] == "outdated"
    assert document["is_stale"] is True
    assert len(document["outdated_components"]) == 5


def test_failed_document_has_not_applicable_version_status(db_session):

    workspace = Workspace(name="Test workspace")

    db_session.add(workspace)
    db_session.commit()
    db_session.refresh(workspace)

    document = Document(
        workspace_id=workspace.id,
        filename="failed.pdf",
        file_path="failed.pdf",
        status="failed",
    )

    db_session.add(document)
    db_session.commit()

    response = list_workspace_documents(
        workspace.id,
        db_session,
    )

    result = response["documents"][0]

    assert result["version_status"] == "not_applicable"
    assert result["is_stale"] is False
    assert result["outdated_components"] == []


def test_nonexistent_workspace_returns_404(db_session):

    from fastapi import HTTPException

    with pytest.raises(HTTPException) as error:

        list_workspace_documents(999, db_session)

    assert error.value.status_code == 404
