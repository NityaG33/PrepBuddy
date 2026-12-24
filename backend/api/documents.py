import os

from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy.orm import Session

from core.config import (
    UPLOAD_DIR,
    MAX_PDF_UPLOAD_BYTES,
    UPLOAD_READ_CHUNK_BYTES,
)
from db.database import get_db
from db.models import Document, Workspace
from services.intelligent_chunking_service import (
    extract_block_contexts,
    assemble_chunks,
)
from services.token_count_service import TokenCountService
from services.document_processing.pipeline import (
    create_default_document_processing_pipeline,
)
from services.document_processing.errors import (
    DocumentProcessingValidationError,
)
from services.embedding_service import generate_embeddings
from services.upload_validation import (
    UploadValidationError,
    save_pdf_upload,
)
from services.duplicate_service import find_duplicate_document
from vectorstore.store import vector_store_write
from services.hash_service import calculate_file_hash
from core.index_config import INDEX_VERSION
from services.document_version_service import (
    get_document_version_status,
)
from core.processing_versions import (
    PROCESSOR_VERSION,
    NORMALIZER_VERSION,
    CHUNKER_VERSION,
    EMBEDDING_VERSION,
)


router = APIRouter(
    prefix="/documents",
    tags=["Documents"],
)

token_count_service = TokenCountService()

document_processing_pipeline = (
    create_default_document_processing_pipeline()
)


def convert_chunks_to_metadata(
    chunks,
    document_id: int,
    workspace_id: int,
    filename: str,
) -> list[dict]:
    metadata_chunks = []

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
            "processor_version": PROCESSOR_VERSION,
            "normalizer_version": NORMALIZER_VERSION,
            "chunker_version": CHUNKER_VERSION,
            "embedding_version": EMBEDDING_VERSION,
            "index_version": INDEX_VERSION,
        })

        metadata_chunks.append({
            "text": chunk.text,
            **metadata,
        })

    return metadata_chunks


@router.post("/upload")
async def upload_document(
    file: UploadFile = File(...),
    workspace_id: int | None = Form(default=None),
    db: Session = Depends(get_db),
):
    # 1. Find the requested workspace or create a default one
    if workspace_id is not None:
        workspace = db.get(Workspace, workspace_id)

        if workspace is None:
            raise HTTPException(
                status_code=404,
                detail="Workspace not found",
            )
    else:
        workspace = db.query(Workspace).first()

        if workspace is None:
            workspace = Workspace(name="Default Workspace")
            db.add(workspace)
            db.commit()
            db.refresh(workspace)

    # 2. Create the document record before validation so failures remain visible.
    original_filename = Path(file.filename or "upload").name
    stored_filename = f"{uuid4().hex}_{original_filename}"
    file_path = UPLOAD_DIR / stored_filename

    document = Document(
        workspace_id=workspace.id,
        filename=original_filename,
        file_path=str(file_path),
        status="uploaded",
    )
    db.add(document)
    db.commit()
    db.refresh(document)

    try:
        if not file.filename or not file.filename.lower().endswith(".pdf"):
            await file.close()
            raise UploadValidationError("Only PDF files are supported")

        # 3. Save the uploaded PDF persistently using bounded reads.
        await save_pdf_upload(
            file,
            file_path,
            max_upload_bytes=MAX_PDF_UPLOAD_BYTES,
            read_chunk_bytes=UPLOAD_READ_CHUNK_BYTES,
        )

        # 4. Calculate and store the document content hash.
        document.content_hash = calculate_file_hash(str(file_path))

        # 5. Check for duplicate content within the same workspace.
        duplicate = find_duplicate_document(
            db=db,
            workspace_id=workspace.id,
            content_hash=document.content_hash,
            exclude_document_id=document.id,
        )

        if duplicate is not None:
            document.status = "failed"
            document.error_message = (
                "Duplicate document detected in this workspace"
            )
            db.commit()

            raise HTTPException(
                status_code=409,
                detail={
                    "message": "Duplicate document detected in this workspace",
                    "duplicate_document_id": duplicate.id,
                    "duplicate_filename": duplicate.filename,
                },
            )

        document.status = "processing"
        db.commit()

        # 6. Extract structured PDF content.
        normalized_document = document_processing_pipeline.process(
            str(file_path)
        )

        # Extract normalized document information.
        pages = normalized_document["pages"]

        # 7. Extract structured block context.
        block_contexts = extract_block_contexts(normalized_document)

        # 8. Create intelligent chunks.
        chunks = assemble_chunks(
            contexts=block_contexts,
            token_service=token_count_service,
            document_id=document.id,
        )

        # Convert intelligent chunks into FAISS-compatible dictionaries.
        chunks = convert_chunks_to_metadata(
            chunks=chunks,
            document_id=document.id,
            workspace_id=workspace.id,
            filename=document.filename,
        )

        if not chunks:
            raise DocumentProcessingValidationError(
                "No text could be extracted from the PDF"
            )

        # 9. Generate embeddings.
        texts = [chunk["text"] for chunk in chunks]
        embeddings = generate_embeddings(texts)

        
        # 10. Safely update the latest FAISS generation.
        with vector_store_write() as vector_store:

            # Add vectors and metadata to the latest index.
            vector_store.add(embeddings, chunks)


        # 11. Mark the document as indexed and persist
        # the exact processing configuration used.

        document.status = "indexed"
        document.page_count = len(pages)
        document.chunk_count = len(chunks)

        document.processor_version = PROCESSOR_VERSION
        document.normalizer_version = NORMALIZER_VERSION
        document.chunker_version = CHUNKER_VERSION
        document.embedding_version = EMBEDDING_VERSION

        document.index_version = INDEX_VERSION
        document.error_message = None

        db.commit()
        db.refresh(document)

        return {
            "document_id": document.id,
            "workspace_id": workspace.id,
            "filename": document.filename,
            "status": document.status,
            "total_pages": document.page_count,
            "total_chunks": document.chunk_count,
            "message": "Document indexed successfully",
        }

    except UploadValidationError as exc:
        document.status = "failed"
        document.error_message = str(exc)[:2000]
        db.commit()

        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except DocumentProcessingValidationError as exc:
        document.status = "failed"
        document.error_message = str(exc)[:2000]
        db.commit()

        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    except HTTPException:
        raise

    except Exception as exc:
        # Any other exception is unexpected: database, vector-store,
        # embedding-service, or programming failures.
        document.status = "failed"
        document.error_message = str(exc)[:2000]
        db.commit()

        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred while processing the document",
        ) from exc


@router.get("/workspace/{workspace_id}")
def list_workspace_documents(
    workspace_id: int,
    db: Session = Depends(get_db),
):
    # Check that the workspace exists
    workspace = (
        db.query(Workspace)
        .filter(Workspace.id == workspace_id)
        .first()
    )

    if workspace is None:
        raise HTTPException(
            status_code=404,
            detail="Workspace not found",
        )

    # Get documents belonging to this workspace
    documents = (
        db.query(Document)
        .filter(Document.workspace_id == workspace_id)
        .order_by(Document.created_at.desc())
        .all()
    )

    document_results = []

    for document in documents:

        # Version comparison is relevant only for indexed documents.
        if document.status == "indexed":

            version_info = get_document_version_status(document)

            version_status = (
                "outdated"
                if version_info["is_stale"]
                else "current"
            )

        else:
            # Uploaded, processing, or failed documents
            # have no completed index to evaluate.
            version_status = "not_applicable"

            version_info = {
                "is_stale": False,
                "outdated_components": [],
            }

        document_results.append({
            "id": document.id,
            "filename": document.filename,
            "status": document.status,
            "page_count": document.page_count,
            "chunk_count": document.chunk_count,
            "error_message": document.error_message,
            "created_at": document.created_at,

            # Version information
            "version_status": version_status,
            "is_stale": version_info["is_stale"],
            "outdated_components": version_info["outdated_components"],
        })

    return {
        "workspace_id": workspace_id,
        "documents": document_results,
    }



@router.delete("/{document_id}")
def delete_document(
    document_id: int,
    db: Session = Depends(get_db),
):
    # Find the document record
    document = (
        db.query(Document)
        .filter(Document.id == document_id)
        .first()
    )

    if document is None:
        raise HTTPException(
            status_code=404,
            detail="Document not found",
        )

    file_path = document.file_path

    # Remove its chunks from the latest persisted FAISS generation.
    with vector_store_write() as vector_store:
        removed_chunks = vector_store.remove_document(document_id)

    # Delete the database record after the index update succeeds.
    db.delete(document)
    db.commit()

    # Delete the uploaded PDF from disk
    if file_path and os.path.exists(file_path):
        os.remove(file_path)

    return {
        "message": "Document deleted successfully",
        "document_id": document_id,
        "removed_chunks": removed_chunks,
    }



