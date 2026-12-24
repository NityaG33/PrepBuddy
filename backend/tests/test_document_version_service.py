
from types import SimpleNamespace

from core.index_config import INDEX_VERSION
from core.processing_versions import (
    PROCESSOR_VERSION,
    NORMALIZER_VERSION,
    CHUNKER_VERSION,
    EMBEDDING_VERSION,
)

from services.document_version_service import (
    get_current_processing_versions,
    get_document_version_status,
    is_document_stale,
)


def create_document(**overrides):
    """
    Create a lightweight document object for testing.
    """

    versions = get_current_processing_versions()

    versions.update(overrides)

    return SimpleNamespace(**versions)


def test_current_document_is_not_stale():
    document = create_document()

    result = get_document_version_status(document)

    assert result["is_stale"] is False
    assert result["is_current"] is True
    assert result["outdated_components"] == []


def test_outdated_chunker_version_is_detected():
    document = create_document(
        chunker_version="structure-aware-v0"
    )

    result = get_document_version_status(document)

    assert result["is_stale"] is True
    assert result["is_current"] is False

    assert result["outdated_components"] == [
        {
            "component": "chunker_version",
            "stored_version": "structure-aware-v0",
            "current_version": CHUNKER_VERSION,
        }
    ]


def test_outdated_embedding_version_is_detected():
    document = create_document(
        embedding_version="old-embedding-v0"
    )

    assert is_document_stale(document) is True


def test_missing_versions_are_treated_as_stale():
    document = SimpleNamespace(
        processor_version=None,
        normalizer_version=None,
        chunker_version=None,
        embedding_version=None,
        index_version=None,
    )

    result = get_document_version_status(document)

    assert result["is_stale"] is True
    assert len(result["outdated_components"]) == 5


def test_multiple_outdated_versions_are_detected():
    document = create_document(
        processor_version="old-processor",
        chunker_version="old-chunker",
    )

    result = get_document_version_status(document)

    assert result["is_stale"] is True

    outdated_names = {
        item["component"]
        for item in result["outdated_components"]
    }

    assert outdated_names == {
        "processor_version",
        "chunker_version",
    }


def test_current_versions_match_expected_constants():
    versions = get_current_processing_versions()

    assert versions["processor_version"] == PROCESSOR_VERSION
    assert versions["normalizer_version"] == NORMALIZER_VERSION
    assert versions["chunker_version"] == CHUNKER_VERSION
    assert versions["embedding_version"] == EMBEDDING_VERSION
    assert versions["index_version"] == INDEX_VERSION
