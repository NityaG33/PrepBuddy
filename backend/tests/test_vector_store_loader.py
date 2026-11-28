import os

from vectorstore import store


def test_load_vector_store_when_both_files_exist(monkeypatch):
    monkeypatch.setattr(store, "INDEX_PATH", "fake_index")
    monkeypatch.setattr(store, "METADATA_PATH", "fake_metadata")

    monkeypatch.setattr(store.os.path, "exists", lambda path: True)

    fake_store = object()

    monkeypatch.setattr(
        store.FAISSStore,
        "load",
        lambda index_path, metadata_path: fake_store,
    )

    result = store.load_vector_store()

    assert result is fake_store
    assert store.get_vector_store() is fake_store


def test_load_vector_store_when_index_is_missing(monkeypatch):
    monkeypatch.setattr(store, "INDEX_PATH", "fake_index")
    monkeypatch.setattr(store, "METADATA_PATH", "fake_metadata")

    monkeypatch.setattr(
        store.os.path,
        "exists",
        lambda path: path == "fake_metadata",
    )

    store.set_vector_store(object())

    result = store.load_vector_store()

    assert result is None
    assert store.get_vector_store() is None


def test_load_vector_store_when_metadata_is_missing(monkeypatch):
    monkeypatch.setattr(store, "INDEX_PATH", "fake_index")
    monkeypatch.setattr(store, "METADATA_PATH", "fake_metadata")

    monkeypatch.setattr(
        store.os.path,
        "exists",
        lambda path: path == "fake_index",
    )

    store.set_vector_store(object())

    result = store.load_vector_store()

    assert result is None
    assert store.get_vector_store() is None


def test_load_vector_store_when_both_files_are_missing(monkeypatch):
    monkeypatch.setattr(store, "INDEX_PATH", "fake_index")
    monkeypatch.setattr(store, "METADATA_PATH", "fake_metadata")

    monkeypatch.setattr(store.os.path, "exists", lambda path: False)

    store.set_vector_store(object())

    result = store.load_vector_store()

    assert result is None
    assert store.get_vector_store() is None


def test_load_vector_store_when_integrity_verification_fails(monkeypatch):
    monkeypatch.setattr(store, "INDEX_PATH", "fake_index")
    monkeypatch.setattr(store, "METADATA_PATH", "fake_metadata")

    monkeypatch.setattr(store.os.path, "exists", lambda path: True)

    store.set_vector_store(object())

    def raise_integrity_error(index_path, metadata_path):
        raise ValueError("Vector store integrity verification failed")

    monkeypatch.setattr(
        store.FAISSStore,
        "load",
        raise_integrity_error,
    )

    result = store.load_vector_store()

    assert result is None
    assert store.get_vector_store() is None