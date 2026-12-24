from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from core.index_config import EMBEDDING_DIMENSION
from services.document_processing.errors import (
    DocumentProcessingValidationError,
)
from services.document_processing.pipeline import (
    DocumentProcessingPipeline,
    create_default_document_processing_pipeline,
)
from services.document_version_service import get_current_processing_versions
from services.embedding_service import generate_embeddings
from services.hash_service import calculate_file_hash
from services.intelligent_chunking_service import (
    assemble_chunks,
    extract_block_contexts,
)
from services.token_count_service import TokenCountService


@dataclass(frozen=True)
class PreparedReindexResult:
    """Validated artifacts prepared to replace a document's indexed state."""

    document_id: int
    workspace_id: int
    filename: str
    file_path: str
    content_hash: str
    page_count: int
    chunk_count: int
    chunks: list[dict[str, Any]]
    embeddings: np.ndarray
    versions: dict[str, str]


def _validate_positive_int(value: int, field_name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{field_name} must be a positive integer")


def _validate_non_empty_str(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value.strip()


def _validate_embeddings(
    embeddings: Any,
    expected_chunk_count: int,
    expected_dimension: int,
) -> np.ndarray:
    """Convert and validate embeddings before they enter the vector store."""
    array = np.asarray(embeddings, dtype="float32")

    if array.ndim != 2:
        raise ValueError("Embeddings must be a 2D array")

    if array.shape[0] != expected_chunk_count:
        raise ValueError(
            "Number of embeddings must match number of chunks"
        )

    if array.shape[1] != expected_dimension:
        raise ValueError(
            f"Embedding dimension must be {expected_dimension}"
        )

    if not np.isfinite(array).all():
        raise ValueError("Embeddings contain non-finite values (NaN or Inf)")

    return array


def build_chunk_metadata(
    chunks,
    document_id: int,
    workspace_id: int,
    filename: str,
    versions: dict[str, str],
    content_hash: str | None = None,
) -> list[dict[str, Any]]:
    """
    Convert assembled Chunk objects into FAISS-compatible metadata dicts,
    stamped with document ownership, optional source hash, and versions.
    """
    metadata_chunks: list[dict[str, Any]] = []

    for chunk in chunks:
        metadata = chunk.metadata.copy()
        metadata.update({
            "document_id": document_id,
            "workspace_id": workspace_id,
            "filename": filename,
            "chunk_id": chunk.chunk_id,
            "page": chunk.page_start,
            "page_start": chunk.page_start,
            "page_end": chunk.page_end,
            "section_title": chunk.section_title,
            **versions,
        })

        if content_hash is not None:
            metadata["content_hash"] = content_hash

        metadata_chunks.append({
            "text": chunk.text,
            **metadata,
        })

    return metadata_chunks


def prepare_document_reindex(
    document_id: int,
    workspace_id: int,
    filename: str,
    file_path: str,
    *,
    pipeline: DocumentProcessingPipeline | None = None,
    token_service: TokenCountService | None = None,
    embedding_fn: Callable[[list[str]], Any] | None = None,
    expected_embedding_dimension: int = EMBEDDING_DIMENSION,
) -> PreparedReindexResult:
    """
    Re-process an existing PDF with the latest pipeline and prepare
    validated chunks, embeddings, and version metadata for replacement.

    This service intentionally does not touch the database or mutate the
    FAISS store so callers can complete all expensive work before acquiring
    the vector-store write lock.
    """
    _validate_positive_int(document_id, "document_id")
    _validate_positive_int(workspace_id, "workspace_id")
    _validate_positive_int(
        expected_embedding_dimension,
        "expected_embedding_dimension",
    )
    clean_filename = _validate_non_empty_str(filename, "filename")
    clean_file_path = _validate_non_empty_str(file_path, "file_path")

    source_path = Path(clean_file_path)
    if not source_path.is_file():
        raise FileNotFoundError(f"PDF file not found: {clean_file_path}")

    # Capture one version snapshot for both chunk metadata and DB updates.
    versions = get_current_processing_versions()

    # Compute the source file fingerprint for traceability.
    content_hash = calculate_file_hash(str(source_path))

    active_pipeline = (
        pipeline
        if pipeline is not None
        else create_default_document_processing_pipeline()
    )
    active_token_service = (
        token_service if token_service is not None else TokenCountService()
    )
    active_embedding_fn = (
        embedding_fn if embedding_fn is not None else generate_embeddings
    )

    normalized_document = active_pipeline.process(str(source_path))
    pages = (
        normalized_document.get("pages")
        if isinstance(normalized_document, dict)
        else None
    )
    if not isinstance(pages, list):
        raise DocumentProcessingValidationError(
            "Document processing did not return valid pages"
        )

    block_contexts = extract_block_contexts(normalized_document)
    raw_chunks = assemble_chunks(
        contexts=block_contexts,
        token_service=active_token_service,
        document_id=document_id,
    )

    if not raw_chunks:
        raise DocumentProcessingValidationError(
            "No text could be extracted from the PDF"
        )

    chunk_metadata = build_chunk_metadata(
        chunks=raw_chunks,
        document_id=document_id,
        workspace_id=workspace_id,
        filename=clean_filename,
        versions=versions,
        content_hash=content_hash,
    )

    texts = [chunk["text"] for chunk in chunk_metadata]
    raw_embeddings = active_embedding_fn(texts)
    embeddings = _validate_embeddings(
        raw_embeddings,
        expected_chunk_count=len(chunk_metadata),
        expected_dimension=expected_embedding_dimension,
    )

    return PreparedReindexResult(
        document_id=document_id,
        workspace_id=workspace_id,
        filename=clean_filename,
        file_path=str(source_path),
        content_hash=content_hash,
        page_count=len(pages),
        chunk_count=len(chunk_metadata),
        chunks=chunk_metadata,
        embeddings=embeddings,
        versions=versions,
    )
