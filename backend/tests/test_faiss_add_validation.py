import numpy as np
import pytest

from vectorstore.faiss_store import FAISSStore


def test_add_rejects_mismatched_embedding_and_document_counts():
    store = FAISSStore(dimension=3)

    embeddings = np.array(
        [
            [0.1, 0.2, 0.3],
            [0.4, 0.5, 0.6],
        ],
        dtype="float32",
    )

    documents = [
        {"document_id": 1, "text": "Chunk 1"}
    ]

    with pytest.raises(
        ValueError,
        match="Number of embeddings must match number of documents",
    ):
        store.add(embeddings, documents)

    assert store.index.ntotal == 0
    assert len(store.documents) == 0


def test_add_rejects_1d_embeddings():
    store = FAISSStore(dimension=3)

    embeddings = np.array(
        [0.1, 0.2, 0.3],
        dtype="float32",
    )

    documents = [
        {"document_id": 1, "text": "Chunk 1"}
    ]

    with pytest.raises(
        ValueError,
        match="Embeddings must be a 2D array",
    ):
        store.add(embeddings, documents)

    assert store.index.ntotal == 0
    assert len(store.documents) == 0


def test_add_rejects_wrong_embedding_dimension():
    store = FAISSStore(dimension=3)

    embeddings = np.array(
        [
            [0.1, 0.2],
            [0.3, 0.4],
        ],
        dtype="float32",
    )

    documents = [
        {"document_id": 1, "text": "Chunk 1"},
        {"document_id": 1, "text": "Chunk 2"},
    ]

    with pytest.raises(
        ValueError,
        match="Embedding dimension must be 3",
    ):
        store.add(embeddings, documents)

    assert store.index.ntotal == 0
    assert len(store.documents) == 0