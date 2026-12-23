from services.document_processing.pipeline import (
    create_default_document_processing_pipeline,
)
from services.intelligent_chunking_service import (
    assemble_chunks,
    extract_block_contexts,
)
from services.embedding_service import generate_embeddings
from services.token_count_service import TokenCountService
from vectorstore.faiss_store import FAISSStore


def index_pdf(file_path: str):
    """
    Process one PDF with structure-aware chunking and return an isolated
    FAISS store with its chunks.

    This helper does not persist the store globally.
    """
    document_processing_pipeline = (
        create_default_document_processing_pipeline()
    )

    normalized_document = document_processing_pipeline.process(file_path)

    contexts = extract_block_contexts(normalized_document)
    chunks = assemble_chunks(
        contexts=contexts,
        token_service=TokenCountService(),
    )

    if not chunks:
        raise ValueError("No text could be extracted from the PDF")

    chunk_metadata = [
        {
            "text": chunk.text,
            **chunk.metadata,
            "chunk_id": chunk.chunk_id,
            "page": chunk.page_start,
            "page_start": chunk.page_start,
            "page_end": chunk.page_end,
            "section_title": chunk.section_title,
        }
        for chunk in chunks
    ]
    texts = [chunk["text"] for chunk in chunk_metadata]
    embeddings = generate_embeddings(texts)

    store = FAISSStore(embeddings.shape[1])
    store.add(embeddings, chunk_metadata)

    return store, chunk_metadata
