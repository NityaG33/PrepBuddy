
import numpy as np
import pytest

from vectorstore.faiss_store import FAISSStore


def test_replace_document_replaces_only_target_document():

    store = FAISSStore(dimension=3)

    store.add(
        np.array([
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ], dtype="float32"),
        [
            {"document_id": 1, "text": "Old chunk 1"},
            {"document_id": 1, "text": "Old chunk 2"},
            {"document_id": 2, "text": "Other document"},
        ],
    )

    removed = store.replace_document(
        document_id=1,
        embeddings=np.array([
            [0.5, 0.5, 0.0],
            [0.0, 0.5, 0.5],
        ], dtype="float32"),
        documents=[
            {"document_id": 1, "text": "New chunk 1"},
            {"document_id": 1, "text": "New chunk 2"},
        ],
    )

    assert removed == 2
    assert store.index.ntotal == 3

    texts = [doc["text"] for doc in store.documents]

    assert texts == [
        "Other document",
        "New chunk 1",
        "New chunk 2",
    ]


def test_replace_document_rejects_wrong_embedding_dimension():

    store = FAISSStore(dimension=3)

    store.add(
        np.array([[1.0, 0.0, 0.0]], dtype="float32"),
        [{"document_id": 1, "text": "Original chunk"}],
    )

    with pytest.raises(ValueError, match="Embedding dimension"):
        store.replace_document(
            document_id=1,
            embeddings=np.array([[1.0, 0.0]], dtype="float32"),
            documents=[{"document_id": 1, "text": "New chunk"}],
        )

    assert store.index.ntotal == 1
    assert store.documents[0]["text"] == "Original chunk"


def test_replace_document_rejects_mismatched_counts():

    store = FAISSStore(dimension=3)

    store.add(
        np.array([[1.0, 0.0, 0.0]], dtype="float32"),
        [{"document_id": 1, "text": "Original chunk"}],
    )

    with pytest.raises(ValueError, match="Number of embeddings"):
        store.replace_document(
            document_id=1,
            embeddings=np.array([
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ], dtype="float32"),
            documents=[
                {"document_id": 1, "text": "New chunk"}
            ],
        )

    assert store.index.ntotal == 1
    assert store.documents[0]["text"] == "Original chunk"


def test_replace_document_rejects_wrong_document_id():

    store = FAISSStore(dimension=3)

    store.add(
        np.array([[1.0, 0.0, 0.0]], dtype="float32"),
        [{"document_id": 1, "text": "Original chunk"}],
    )

    with pytest.raises(ValueError, match="must belong"):
        store.replace_document(
            document_id=1,
            embeddings=np.array([[0.0, 1.0, 0.0]], dtype="float32"),
            documents=[
                {"document_id": 2, "text": "Wrong document"}
            ],
        )

    assert store.index.ntotal == 1
    assert store.documents[0]["text"] == "Original chunk"


def test_replace_document_can_replace_with_zero_chunks():

    store = FAISSStore(dimension=3)

    store.add(
        np.array([[1.0, 0.0, 0.0]], dtype="float32"),
        [{"document_id": 1, "text": "Original chunk"}],
    )

    removed = store.replace_document(
        document_id=1,
        embeddings=np.empty((0, 3), dtype="float32"),
        documents=[],
    )

    assert removed == 1
    assert store.index.ntotal == 0
    assert store.documents == []
