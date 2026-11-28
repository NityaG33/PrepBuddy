import numpy as np
import pytest
from vectorstore.faiss_store import FAISSStore


def test_faiss_store_save_load_round_trip(tmp_path):

    store = FAISSStore(dimension=3)

    embeddings = np.array(
        [
            [0.1, 0.2, 0.3],
            [0.4, 0.5, 0.6],
        ],
        dtype="float32",
    )

    documents = [
        {
            "document_id": 1,
            "text": "First chunk",
            "workspace_id": 1,
        },
        {
            "document_id": 1,
            "text": "Second chunk",
            "workspace_id": 1,
        },
    ]

    store.add(embeddings, documents)

    index_path = str(tmp_path / "faiss.index")
    metadata_path = str(tmp_path / "metadata.npy")

    store.save(index_path, metadata_path)

    assert not (tmp_path / "faiss.index.tmp").exists()
    assert not (tmp_path / "metadata.npy.tmp.npy").exists()

    loaded_store = FAISSStore.load(
        index_path,
        metadata_path,
    )

    assert loaded_store.index.ntotal == 2
    assert len(loaded_store.documents) == 2

    assert loaded_store.documents == documents

    for i in range(2):
        original_vector = store.index.reconstruct(i)
        loaded_vector = loaded_store.index.reconstruct(i)

        np.testing.assert_array_equal(
            original_vector,
            loaded_vector,
        )


def test_failed_metadata_save_preserves_previous_store(
    tmp_path,
    monkeypatch,
):
    store = FAISSStore(dimension=3)

    original_embeddings = np.array(
        [[0.1, 0.2, 0.3]],
        dtype="float32",
    )

    original_documents = [
        {
            "document_id": 1,
            "text": "Original chunk",
            "workspace_id": 1,
        }
    ]

    store.add(original_embeddings, original_documents)

    index_path = str(tmp_path / "faiss.index")
    metadata_path = str(tmp_path / "metadata.npy")

    # Save the original valid store.
    store.save(index_path, metadata_path)

    # Create an updated store that we will attempt to save.
    updated_store = FAISSStore(dimension=3)

    updated_embeddings = np.array(
        [[0.9, 0.8, 0.7]],
        dtype="float32",
    )

    updated_documents = [
        {
            "document_id": 2,
            "text": "Updated chunk",
            "workspace_id": 1,
        }
    ]

    updated_store.add(updated_embeddings, updated_documents)

    def fail_metadata_save(*args, **kwargs):
        raise OSError("Simulated metadata write failure")

    monkeypatch.setattr(np, "save", fail_metadata_save)

    import pytest

    with pytest.raises(
        OSError,
        match="Simulated metadata write failure",
    ):
        updated_store.save(index_path, metadata_path)

    # Load the previously persisted store.
    loaded_store = FAISSStore.load(
        index_path,
        metadata_path,
    )

    # The previous store should remain intact.
    assert loaded_store.documents == original_documents

    np.testing.assert_array_equal(
        loaded_store.index.reconstruct(0),
        original_embeddings[0],
    )


def test_failed_save_cleans_up_temporary_files(
    tmp_path,
    monkeypatch,
):
    import pytest

    store = FAISSStore(dimension=3)

    embeddings = np.array(
        [[0.1, 0.2, 0.3]],
        dtype="float32",
    )

    documents = [
        {
            "document_id": 1,
            "text": "Test chunk",
            "workspace_id": 1,
        }
    ]

    store.add(embeddings, documents)

    index_path = str(tmp_path / "faiss.index")
    metadata_path = str(tmp_path / "metadata.npy")

    def fail_metadata_save(*args, **kwargs):
        raise OSError("Simulated metadata write failure")

    monkeypatch.setattr(np, "save", fail_metadata_save)

    with pytest.raises(
        OSError,
        match="Simulated metadata write failure",
    ):
        store.save(index_path, metadata_path)

    assert not (tmp_path / "faiss.index.tmp").exists()
    assert not (tmp_path / "metadata.npy.tmp.npy").exists()


def test_load_rejects_modified_index(tmp_path):
    index_path = str(tmp_path / "faiss.index")
    metadata_path = str(tmp_path / "metadata.npy")

    store = FAISSStore(dimension=2)
    store.add(
        [[1.0, 0.0]],
        [{"document_id": 1, "workspace_id": 1, "text": "test"}],
    )
    store.save(index_path, metadata_path)

    with open(index_path, "ab") as file:
        file.write(b"corruption")

    with pytest.raises(
        ValueError,
        match="Vector store integrity verification failed",
    ):
        FAISSStore.load(index_path, metadata_path)


def test_load_rejects_modified_metadata(tmp_path):
    index_path = str(tmp_path / "faiss.index")
    metadata_path = str(tmp_path / "metadata.npy")

    store = FAISSStore(dimension=2)
    store.add(
        [[1.0, 0.0]],
        [{"document_id": 1, "workspace_id": 1, "text": "test"}],
    )
    store.save(index_path, metadata_path)

    with open(metadata_path, "ab") as file:
        file.write(b"corruption")

    with pytest.raises(
        ValueError,
        match="Vector store integrity verification failed",
    ):
        FAISSStore.load(index_path, metadata_path)


def test_load_rejects_missing_manifest(tmp_path):
    index_path = str(tmp_path / "faiss.index")
    metadata_path = str(tmp_path / "metadata.npy")

    store = FAISSStore(dimension=2)
    store.add(
        [[1.0, 0.0]],
        [{"document_id": 1, "workspace_id": 1, "text": "test"}],
    )
    store.save(index_path, metadata_path)

    manifest_path = index_path + ".manifest.json"
    import os
    os.remove(manifest_path)

    with pytest.raises(
        ValueError,
        match="Vector store integrity verification failed",
    ):
        FAISSStore.load(index_path, metadata_path)