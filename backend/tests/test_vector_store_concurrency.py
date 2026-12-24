import threading
from concurrent.futures import ThreadPoolExecutor

import vectorstore.store as store_module


def test_concurrent_refresh_loads_generation_only_once(monkeypatch):
    old_store = object()
    new_store = object()

    # Start with an older generation in memory.
    store_module.set_vector_store(old_store)

    with store_module._IN_MEMORY_STATE_LOCK:
        store_module.loaded_generation_id = "gen_001"

    # Both threads will see the same latest generation.
    monkeypatch.setattr(
        store_module,
        "get_current_generation",
        lambda: "gen_002",
    )

    snapshot_started = threading.Event()
    allow_snapshot_to_finish = threading.Event()

    snapshot_calls = 0

    def fake_load_snapshot():
        nonlocal snapshot_calls

        snapshot_calls += 1
        snapshot_started.set()

        # Keep the first refresh busy temporarily.
        assert allow_snapshot_to_finish.wait(timeout=5)

        return new_store, "gen_002"

    monkeypatch.setattr(
        store_module,
        "load_current_generation_snapshot",
        fake_load_snapshot,
    )

    with ThreadPoolExecutor(max_workers=2) as executor:

        # First worker starts refreshing.
        first = executor.submit(store_module.refresh_vector_store)

        assert snapshot_started.wait(timeout=5)

        # Second worker tries to refresh while the first is busy.
        second = executor.submit(store_module.refresh_vector_store)

        # Allow the first refresh to finish.
        allow_snapshot_to_finish.set()

        first_result = first.result(timeout=5)
        second_result = second.result(timeout=5)

    # Both workers should receive the same updated store.
    assert first_result is new_store
    assert second_result is new_store

    # Only one disk snapshot load should have occurred.
    assert snapshot_calls == 1

    assert store_module.get_vector_store() is new_store
    assert store_module.loaded_generation_id == "gen_002"