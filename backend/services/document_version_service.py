
from core.index_config import INDEX_VERSION
from core.processing_versions import (
    PROCESSOR_VERSION,
    NORMALIZER_VERSION,
    CHUNKER_VERSION,
    EMBEDDING_VERSION,
)


def get_current_processing_versions() -> dict:
    """
    Return the versions currently used by PrepBuddy.
    """

    return {
        "processor_version": PROCESSOR_VERSION,
        "normalizer_version": NORMALIZER_VERSION,
        "chunker_version": CHUNKER_VERSION,
        "embedding_version": EMBEDDING_VERSION,
        "index_version": INDEX_VERSION,
    }


def get_document_version_status(document) -> dict:
    """
    Compare a document's stored versions with current versions.

    Missing or mismatched versions mean the document is stale.
    """

    current_versions = get_current_processing_versions()

    outdated_components = []

    for component, current_version in current_versions.items():
        stored_version = getattr(document, component, None)

        if stored_version != current_version:
            outdated_components.append({
                "component": component,
                "stored_version": stored_version,
                "current_version": current_version,
            })

    is_stale = len(outdated_components) > 0

    return {
        "is_stale": is_stale,
        "is_current": not is_stale,
        "outdated_components": outdated_components,
    }


def is_document_stale(document) -> bool:
    """
    Convenience helper to check whether a document needs re-indexing.
    """

    return get_document_version_status(document)["is_stale"]
