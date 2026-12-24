
import pytest

import vectorstore.store as store_module


@pytest.fixture(autouse=True)
def reset_store_state():
    with store_module._IN_MEMORY_STATE_LOCK:
        store_module.vector_store = None
        store_module.loaded_generation_id = None

    yield

    with store_module._IN_MEMORY_STATE_LOCK:
        store_module.vector_store = None
        store_module.loaded_generation_id = None


def test_refresh_loads_new_generation(monkeypatch):
    old_store = object()
    new_store = object()

    store_module.set_vector_store(old_store)

    with store_module._IN_MEMORY_STATE_LOCK:
        store_module.loaded_generation_id = "gen_001"

    monkeypatch.setattr(
        store_module,
        "get_current_generation",
        lambda: "gen_002",
    )

    monkeypatch.setattr(
        store_module,
        "load_current_generation_snapshot",
        lambda: (new_store, "gen_002"),
    )

    refreshed_store = store_module.refresh_vector_store()

    assert refreshed_store is new_store
    assert store_module.get_vector_store() is new_store
    assert store_module.loaded_generation_id == "gen_002"


def test_refresh_reuses_existing_generation(monkeypatch):
    existing_store = object()

    store_module.set_vector_store(existing_store)

    with store_module._IN_MEMORY_STATE_LOCK:
        store_module.loaded_generation_id = "gen_001"

    monkeypatch.setattr(
        store_module,
        "get_current_generation",
        lambda: "gen_001",
    )

    def unexpected_load():
        raise AssertionError("Snapshot should not be loaded")

    monkeypatch.setattr(
        store_module,
        "load_current_generation_snapshot",
        unexpected_load,
    )

    refreshed_store = store_module.refresh_vector_store()

    assert refreshed_store is existing_store
    assert store_module.loaded_generation_id == "gen_001"


def test_refresh_preserves_existing_store_on_failure(monkeypatch):
    existing_store = object()

    store_module.set_vector_store(existing_store)

    with store_module._IN_MEMORY_STATE_LOCK:
        store_module.loaded_generation_id = "gen_001"

    def fail_load():
        raise ValueError("Generation integrity failure")

    monkeypatch.setattr(
        store_module,
        "load_current_generation_snapshot",
        fail_load,
    )

    with pytest.raises(ValueError):
        store_module.refresh_vector_store()

    assert store_module.get_vector_store() is existing_store
    assert store_module.loaded_generation_id == "gen_001"


def test_refresh_does_not_replace_store_when_no_generation_exists(
    monkeypatch,
):
    existing_store = object()

    store_module.set_vector_store(existing_store)

    with store_module._IN_MEMORY_STATE_LOCK:
        store_module.loaded_generation_id = "gen_001"

    monkeypatch.setattr(
        store_module,
        "load_current_generation_snapshot",
        lambda: (None, None),
    )

    refreshed_store = store_module.refresh_vector_store()

    assert refreshed_store is None
    assert store_module.get_vector_store() is None
    assert store_module.loaded_generation_id is None
