from contextlib import nullcontext
import pytest
import vectorstore.store as store_module
from vectorstore.generation_manager import VectorStoreRecoveryError
from core.index_config import EMBEDDING_DIMENSION

@pytest.fixture(autouse=True)
def reset_store_state():
    store_module.vector_store = None
    store_module.loaded_generation_id = None

    yield

    store_module.vector_store = None
    store_module.loaded_generation_id = None


def test_vector_store_write_loads_latest_and_saves(monkeypatch):
    fake_store = object()
    saved = {}

    monkeypatch.setattr(
        store_module,
        "generation_write_lock",
        nullcontext,
    )

    monkeypatch.setattr(
        store_module,
        "load_current_generation",
        lambda: fake_store,
    )

    def fake_save_generation(store):
        saved["store"] = store
        return "gen_new"

    monkeypatch.setattr(
        store_module,
        "save_generation",
        fake_save_generation,
    )

    with store_module.vector_store_write() as active_store:
        assert active_store is fake_store

    assert saved["store"] is fake_store
    assert store_module.vector_store is fake_store
    assert store_module.loaded_generation_id == "gen_new"


def test_vector_store_write_does_not_save_on_exception(monkeypatch):
    fake_store = object()
    save_called = False

    monkeypatch.setattr(
        store_module,
        "generation_write_lock",
        nullcontext,
    )

    monkeypatch.setattr(
        store_module,
        "load_current_generation",
        lambda: fake_store,
    )

    def fake_save_generation(store):
        nonlocal save_called
        save_called = True

    monkeypatch.setattr(
        store_module,
        "save_generation",
        fake_save_generation,
    )

    with pytest.raises(ValueError):
        with store_module.vector_store_write():
            raise ValueError("Simulated indexing failure")

    assert save_called is False
    assert store_module.vector_store is None
    assert store_module.loaded_generation_id is None


def test_vector_store_write_creates_empty_store(monkeypatch):
    created = {}

    class FakeFAISSStore:
        def __init__(self, dimension):
            created["dimension"] = dimension

    monkeypatch.setattr(
        store_module,
        "generation_write_lock",
        nullcontext,
    )

    monkeypatch.setattr(
        store_module,
        "load_current_generation",
        lambda: None,
    )

    monkeypatch.setattr(
        store_module,
        "FAISSStore",
        FakeFAISSStore,
    )

    monkeypatch.setattr(
        store_module,
        "save_generation",
        lambda store: "gen_first",
    )

    with store_module.vector_store_write() as active_store:
        assert isinstance(active_store, FakeFAISSStore)

    assert created["dimension"] == EMBEDDING_DIMENSION
    assert store_module.loaded_generation_id == "gen_first"


def test_vector_store_write_does_not_create_empty_store_on_recovery_failure(
    monkeypatch,
):
    def mock_load_current_generation():
        raise VectorStoreRecoveryError(
            "Existing vector store generations could not be recovered"
        )

    monkeypatch.setattr(
        store_module,
        "load_current_generation",
        mock_load_current_generation,
    )

    def unexpected_faiss_creation(*args, **kwargs):
        pytest.fail(
            "An empty FAISS store must not be created after recovery failure"
        )

    monkeypatch.setattr(
        store_module,
        "FAISSStore",
        unexpected_faiss_creation,
    )

    def unexpected_save(*args, **kwargs):
        pytest.fail(
            "A new generation must not be saved after recovery failure"
        )

    monkeypatch.setattr(
        store_module,
        "save_generation",
        unexpected_save,
    )

    with pytest.raises(VectorStoreRecoveryError):
        with store_module.vector_store_write():
            pass