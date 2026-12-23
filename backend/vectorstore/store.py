from contextlib import contextmanager
from core.index_config import EMBEDDING_DIMENSION
from vectorstore.faiss_store import FAISSStore
from vectorstore.generation_manager import (
    save_generation,
    load_current_generation,
    get_current_generation,
    generation_write_lock,
)

vector_store = None
loaded_generation_id = None


def get_vector_store():
    return vector_store


def set_vector_store(store):
    global vector_store, loaded_generation_id

    vector_store = store
    loaded_generation_id = None


def load_vector_store():
    global vector_store, loaded_generation_id

    vector_store = None
    loaded_generation_id = None

    try:
        loaded_store = load_current_generation()
        current_generation = get_current_generation()

        vector_store = loaded_store

        if loaded_store is not None:
            loaded_generation_id = current_generation

    except (ValueError, OSError):
        vector_store = None
        loaded_generation_id = None

    return vector_store


def refresh_vector_store():
    global vector_store, loaded_generation_id

    try:
        current_generation = get_current_generation()

        if current_generation == loaded_generation_id:
            return vector_store

        latest_store = load_current_generation()

        if latest_store is None:
            return vector_store

        vector_store = latest_store
        loaded_generation_id = get_current_generation()

    except (ValueError, OSError):
        pass

    return vector_store


def save_vector_store():
    global loaded_generation_id

    if vector_store is None:
        return None

    generation_id = save_generation(vector_store)
    loaded_generation_id = generation_id

    return generation_id


@contextmanager
def vector_store_write():
    """
    Safely modify the shared FAISS index.

    Acquires the cross-process generation lock, loads the
    latest persisted index, yields it for modification,
    and saves a new generation after successful modification.
    """
    global vector_store, loaded_generation_id

    with generation_write_lock():

        # Always start from the latest persisted generation.
        latest_store = load_current_generation()

        if latest_store is None:
            latest_store = FAISSStore(
                dimension=EMBEDDING_DIMENSION
            )

        # Yield the latest store to the caller.
        yield latest_store

        # Save only if the caller completed successfully.
        generation_id = save_generation(latest_store)

        # Synchronize this worker's in-memory reference.
        vector_store = latest_store
        loaded_generation_id = generation_id
