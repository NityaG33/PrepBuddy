import vectorstore.store as store_module



def test_load_vector_store_successfully(monkeypatch):
    fake_store = object()

    monkeypatch.setattr(
        store_module,
        "load_current_generation_snapshot",
        lambda: (fake_store, "gen_001"),
    )

    result = store_module.load_vector_store()

    assert result is fake_store
    assert store_module.get_vector_store() is fake_store
    assert store_module.loaded_generation_id == "gen_001"



def test_load_vector_store_when_no_generation_exists(monkeypatch):
    monkeypatch.setattr(
        store_module,
        "load_current_generation_snapshot",
        lambda: (None, None),
    )

    result = store_module.load_vector_store()

    assert result is None
    assert store_module.get_vector_store() is None
    assert store_module.loaded_generation_id is None
    

def test_load_vector_store_when_integrity_verification_fails(
    monkeypatch,
):
    def fail_load():
        raise ValueError("Integrity verification failed")

    monkeypatch.setattr(
        store_module,
        "load_current_generation",
        fail_load,
    )

    result = store_module.load_vector_store()

    assert result is None
    assert store_module.get_vector_store() is None


def test_load_vector_store_when_filesystem_error_occurs(
    monkeypatch,
):
    def fail_load():
        raise OSError("Filesystem failure")

    monkeypatch.setattr(
        store_module,
        "load_current_generation",
        fail_load,
    )

    result = store_module.load_vector_store()

    assert result is None
    assert store_module.get_vector_store() is None


def test_load_failure_resets_global_store(monkeypatch):
    store_module.set_vector_store(object())

    def fail_load():
        raise ValueError("Integrity failure")

    monkeypatch.setattr(
        store_module,
        "load_current_generation",
        fail_load,
    )

    result = store_module.load_vector_store()

    assert result is None
    assert store_module.get_vector_store() is None