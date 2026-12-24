
import numpy as np
import pytest
import multiprocessing
from filelock import FileLock

import vectorstore.generation_manager as gm
import vectorstore.generation_manager as gm
from vectorstore.faiss_store import FAISSStore


@pytest.fixture
def isolated_generation_manager(tmp_path, monkeypatch):
    """
    Gives each test an isolated vector-store directory.
    """

    vector_store_root = tmp_path / "vector_store"
    generations_dir = vector_store_root / "generations"

    monkeypatch.setattr(
        gm,
        "VECTOR_STORE_ROOT",
        vector_store_root,
    )

    monkeypatch.setattr(
        gm,
        "GENERATIONS_DIR",
        generations_dir,
    )

    monkeypatch.setattr(
        gm,
        "CURRENT_FILE",
        vector_store_root / "CURRENT",
    )

    monkeypatch.setattr(
        gm,
        "PREVIOUS_FILE",
        vector_store_root / "PREVIOUS",
    )

    monkeypatch.setattr(
        gm,
        "_GENERATION_FILE_LOCK",
        FileLock(str(vector_store_root / ".generation.lock")),
    )

    return vector_store_root


@pytest.fixture
def configured_paths(tmp_path, monkeypatch):
    root = tmp_path / "vector_store"

    monkeypatch.setattr(gm, "VECTOR_STORE_ROOT", root)
    monkeypatch.setattr(gm, "GENERATIONS_DIR", root / "generations")
    monkeypatch.setattr(gm, "CURRENT_FILE", root / "CURRENT")
    monkeypatch.setattr(gm, "PREVIOUS_FILE", root / "PREVIOUS")

    monkeypatch.setattr(
        gm,
        "_GENERATION_FILE_LOCK",
        FileLock(str(root / ".generation.lock")),
    )

    return root


def create_test_store():
    store = FAISSStore(dimension=2)

    embeddings = np.array(
        [[1.0, 0.0], [0.0, 1.0]],
        dtype=np.float32,
    )

    documents = [
        {"text": "Document one", "workspace_id": 1},
        {"text": "Document two", "workspace_id": 1},
    ]

    store.add(embeddings, documents)

    return store


def test_save_generation_creates_and_activates_generation(
    configured_paths,
):
    store = create_test_store()

    generation_id = gm.save_generation(store)

    assert generation_id.startswith("gen_")
    assert gm.get_current_generation() == generation_id

    paths = gm.get_generation_paths(generation_id)

    assert paths["index"].exists()
    assert paths["metadata"].exists()
    assert paths["manifest"].exists()


def test_load_current_generation(configured_paths):
    original_store = create_test_store()

    gm.save_generation(original_store)

    loaded_store = gm.load_current_generation()

    assert loaded_store is not None
    assert loaded_store.index.ntotal == 2
    assert len(loaded_store.documents) == 2



def test_load_current_generation_snapshot_returns_matching_id(
    configured_paths,
):
    original_store = create_test_store()

    generation_id = gm.save_generation(original_store)

    loaded_store, loaded_generation_id = (
        gm.load_current_generation_snapshot()
    )

    assert loaded_store is not None
    assert loaded_generation_id == generation_id

    assert loaded_store.index.ntotal == 2
    assert len(loaded_store.documents) == 2



def test_snapshot_returns_recovered_generation_id(
    configured_paths,
):
    first_generation = gm.save_generation(
        create_test_store()
    )

    second_generation = gm.save_generation(
        create_test_store()
    )

    # Corrupt the currently active generation.
    second_paths = gm.get_generation_paths(
        second_generation
    )

    second_paths["metadata"].write_bytes(b"corrupted")

    recovered_store, recovered_generation_id = (
        gm.load_current_generation_snapshot()
    )

    assert recovered_store is not None

    assert recovered_generation_id == first_generation

    assert gm.get_current_generation() == first_generation



def test_snapshot_returns_none_when_no_generation_exists(
    configured_paths,
):
    loaded_store, generation_id = (
        gm.load_current_generation_snapshot()
    )

    assert loaded_store is None
    assert generation_id is None


def test_failed_save_does_not_change_current_generation(
    configured_paths,
    monkeypatch,
):
    original_store = create_test_store()

    original_generation = gm.save_generation(original_store)

    broken_store = create_test_store()

    def fail_save(*args, **kwargs):
        raise OSError("Simulated save failure")

    monkeypatch.setattr(broken_store, "save", fail_save)

    with pytest.raises(OSError):
        gm.save_generation(broken_store)

    assert gm.get_current_generation() == original_generation

    loaded_store = gm.load_current_generation()

    assert loaded_store is not None
    assert loaded_store.index.ntotal == 2


def test_invalid_current_generation_raises_recovery_error(
    configured_paths,
):
    gm.VECTOR_STORE_ROOT.mkdir(parents=True, exist_ok=True)

    gm.CURRENT_FILE.write_text(
        "../outside",
        encoding="utf-8",
    )

    with pytest.raises(gm.VectorStoreRecoveryError):
        gm.load_current_generation()


def test_corrupted_active_generation_raises_recovery_error(
    configured_paths,
):
    store = create_test_store()

    generation_id = gm.save_generation(store)
    paths = gm.get_generation_paths(generation_id)

    paths["metadata"].write_bytes(b"corrupted metadata")

    with pytest.raises(gm.VectorStoreRecoveryError):
        gm.load_current_generation()
    

def test_recovers_previous_generation_when_current_is_corrupted(
    configured_paths,
):
    first_store = create_test_store()
    first_generation = gm.save_generation(first_store)

    second_store = create_test_store()
    second_generation = gm.save_generation(second_store)

    assert gm.get_current_generation() == second_generation
    assert gm.get_previous_generation() == first_generation

    current_paths = gm.get_generation_paths(second_generation)
    current_paths["metadata"].write_bytes(b"corrupted")

    recovered_store = gm.load_current_generation()

    assert recovered_store is not None
    assert recovered_store.index.ntotal == 2
    assert gm.get_current_generation() == first_generation


def test_raises_when_current_and_previous_are_corrupted(
    configured_paths,
):
    first_generation = gm.save_generation(create_test_store())
    second_generation = gm.save_generation(create_test_store())

    first_paths = gm.get_generation_paths(first_generation)
    second_paths = gm.get_generation_paths(second_generation)

    first_paths["metadata"].write_bytes(b"corrupted")
    second_paths["metadata"].write_bytes(b"corrupted")

    with pytest.raises(gm.VectorStoreRecoveryError):
        gm.load_current_generation()


def test_recovery_does_not_overwrite_previous_pointer(
    configured_paths,
):
    first_generation = gm.save_generation(create_test_store())
    second_generation = gm.save_generation(create_test_store())

    second_paths = gm.get_generation_paths(second_generation)
    second_paths["metadata"].write_bytes(b"corrupted")

    recovered_store = gm.load_current_generation()

    assert recovered_store is not None
    assert gm.get_current_generation() == first_generation
    assert gm.get_previous_generation() == first_generation



def test_cleanup_preserves_current_generation(configured_paths):
    current_generation = gm.save_generation(create_test_store())
    orphan_generation = gm.create_generation_id()

    orphan_paths = gm.get_generation_paths(orphan_generation)
    orphan_paths["directory"].mkdir(parents=True)

    # Make the orphan old enough for cleanup.
    import os
    import time

    old_time = time.time() - 3600
    os.utime(orphan_paths["directory"], (old_time, old_time))

    gm.cleanup_orphan_generations(grace_period_seconds=60)

    assert gm.get_current_generation() == current_generation
    assert gm.get_generation_paths(current_generation)["directory"].exists()


def test_cleanup_preserves_previous_generation(configured_paths):
    first_generation = gm.save_generation(create_test_store())
    second_generation = gm.save_generation(create_test_store())

    orphan_generation = gm.create_generation_id()
    orphan_paths = gm.get_generation_paths(orphan_generation)
    orphan_paths["directory"].mkdir(parents=True)

    import os
    import time

    old_time = time.time() - 3600
    os.utime(orphan_paths["directory"], (old_time, old_time))

    gm.cleanup_orphan_generations(grace_period_seconds=60)

    assert gm.get_previous_generation() == first_generation
    assert gm.get_generation_paths(first_generation)["directory"].exists()
    assert gm.get_generation_paths(second_generation)["directory"].exists()


def test_cleanup_removes_old_orphan_generation(configured_paths):
    orphan_generation = gm.create_generation_id()
    orphan_paths = gm.get_generation_paths(orphan_generation)
    orphan_paths["directory"].mkdir(parents=True)

    import os
    import time

    old_time = time.time() - 3600
    os.utime(orphan_paths["directory"], (old_time, old_time))

    gm.cleanup_orphan_generations(grace_period_seconds=60)

    assert not orphan_paths["directory"].exists()


def test_cleanup_preserves_recent_orphan_generation(configured_paths):
    orphan_generation = gm.create_generation_id()
    orphan_paths = gm.get_generation_paths(orphan_generation)
    orphan_paths["directory"].mkdir(parents=True)

    gm.cleanup_orphan_generations(grace_period_seconds=3600)

    assert orphan_paths["directory"].exists()


def test_cleanup_ignores_invalid_generation_directory(configured_paths):
    invalid_directory = gm.GENERATIONS_DIR / "invalid_directory"
    invalid_directory.mkdir(parents=True)

    gm.cleanup_orphan_generations(grace_period_seconds=0)

    assert invalid_directory.exists()


def test_cleanup_does_nothing_when_generation_directory_missing(
    configured_paths,
):
    assert not gm.GENERATIONS_DIR.exists()

    gm.cleanup_orphan_generations()

    assert not gm.GENERATIONS_DIR.exists()


def test_cleanup_does_not_delete_when_pointer_is_invalid(
    configured_paths,
):
    gm.GENERATIONS_DIR.mkdir(parents=True)

    orphan_generation = gm.create_generation_id()
    orphan_paths = gm.get_generation_paths(orphan_generation)
    orphan_paths["directory"].mkdir(parents=True)

    import os
    import time

    old_time = time.time() - 3600
    os.utime(orphan_paths["directory"], (old_time, old_time))

    gm.VECTOR_STORE_ROOT.mkdir(parents=True, exist_ok=True)
    gm.CURRENT_FILE.write_text("../outside", encoding="utf-8")

    gm.cleanup_orphan_generations(grace_period_seconds=60)

    assert orphan_paths["directory"].exists()


def acquire_file_lock(lock_path, attempting, acquired):
    lock = FileLock(lock_path)

    attempting.set()

    with lock:
        acquired.set()


def test_generation_file_lock_blocks_other_process(
    configured_paths,
):
    context = multiprocessing.get_context("spawn")

    attempting = context.Event()
    acquired = context.Event()

    lock_path = str(
        configured_paths / ".generation.lock"
    )

    process = context.Process(
        target=acquire_file_lock,
        args=(lock_path, attempting, acquired),
    )

    try:
        with gm._generation_lock():
            process.start()

            assert attempting.wait(timeout=5)

            # Child must remain blocked while parent owns the lock.
            assert not acquired.wait(timeout=0.5)

        # Parent released the lock. Child should now acquire it.
        assert acquired.wait(timeout=10)

        # Wait for the child to finish normally.
        process.join(timeout=10)

        assert not process.is_alive()
        assert process.exitcode == 0

    finally:
        if process.is_alive():
            process.terminate()
            process.join(timeout=5)


def test_load_current_generation_returns_none_for_fresh_installation(
    isolated_generation_manager,
):
    result = gm.load_current_generation()

    assert result is None


def test_load_current_generation_recovers_previous_generation(
    isolated_generation_manager,
    monkeypatch,
):
    gm.VECTOR_STORE_ROOT.mkdir(parents=True, exist_ok=True)

    gm.CURRENT_FILE.write_text(
        "gen_current",
        encoding="utf-8",
    )

    gm.PREVIOUS_FILE.write_text(
        "gen_previous",
        encoding="utf-8",
    )

    expected_store = object()

    def mock_load_generation(generation_id):
        if generation_id == "gen_current":
            raise ValueError("Current generation is corrupted")

        if generation_id == "gen_previous":
            return expected_store

        raise ValueError("Unknown generation")

    monkeypatch.setattr(
        gm,
        "_load_generation",
        mock_load_generation,
    )

    result = gm.load_current_generation()

    assert result is expected_store

    assert gm.CURRENT_FILE.read_text(
        encoding="utf-8"
    ) == "gen_previous"

    assert gm.PREVIOUS_FILE.read_text(
        encoding="utf-8"
    ) == "gen_previous"


def test_load_current_generation_raises_when_both_generations_are_corrupted(
    isolated_generation_manager,
    monkeypatch,
):
    gm.VECTOR_STORE_ROOT.mkdir(parents=True, exist_ok=True)

    gm.CURRENT_FILE.write_text(
        "gen_current",
        encoding="utf-8",
    )

    gm.PREVIOUS_FILE.write_text(
        "gen_previous",
        encoding="utf-8",
    )

    def mock_load_generation(generation_id):
        raise ValueError("Generation is corrupted")

    monkeypatch.setattr(
        gm,
        "_load_generation",
        mock_load_generation,
    )

    with pytest.raises(gm.VectorStoreRecoveryError):
        gm.load_current_generation()


def test_load_current_generation_raises_when_orphan_generation_exists(
    isolated_generation_manager,
):
    gm.GENERATIONS_DIR.mkdir(parents=True, exist_ok=True)

    orphan_generation = gm.GENERATIONS_DIR / "gen_orphan"
    orphan_generation.mkdir()

    with pytest.raises(gm.VectorStoreRecoveryError):
        gm.load_current_generation()