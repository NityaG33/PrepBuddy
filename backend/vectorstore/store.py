import threading

from contextlib import contextmanager

from core.index_config import EMBEDDING_DIMENSION
from vectorstore.faiss_store import FAISSStore

from vectorstore.generation_manager import (
    save_generation,
    load_current_generation,
    load_current_generation_snapshot,
    generation_write_lock,
    get_current_generation,
    rollback_to_generation,
)



vector_store = None
loaded_generation_id = None

# Protects the in-memory vector store and its generation ID.
_IN_MEMORY_STATE_LOCK = threading.RLock()

# Prevents multiple refresh operations within the same worker.
_REFRESH_LOCK = threading.Lock()




def get_vector_store():
    """
    Returns a consistent snapshot of the active in-memory store.
    """

    with _IN_MEMORY_STATE_LOCK:
        return vector_store


def set_vector_store(store):
    """
    Updates the in-memory store.

    The generation ID is reset because the supplied store
    may not correspond to a persisted generation.
    """

    global vector_store, loaded_generation_id

    with _IN_MEMORY_STATE_LOCK:
        vector_store = store
        loaded_generation_id = None




def load_vector_store():
    """
    Loads the current persisted vector-store generation
    during application startup.

    The store and generation ID are activated together.

    If loading fails, the in-memory state remains empty.
    """

    global vector_store, loaded_generation_id

    try:
        with generation_write_lock():
            loaded_store, generation_id = (
                load_current_generation_snapshot()
            )

            with _IN_MEMORY_STATE_LOCK:
                vector_store = loaded_store
                loaded_generation_id = generation_id

    except (ValueError, OSError):
        with _IN_MEMORY_STATE_LOCK:
            vector_store = None
            loaded_generation_id = None

    return get_vector_store()



def refresh_vector_store():
    global vector_store, loaded_generation_id

    with _REFRESH_LOCK:
        # Prevent another process from changing the generation
        # while we check and potentially load it.
        with generation_write_lock():

            try:
                current_generation_id = get_current_generation()

            except (ValueError, OSError):
                # The CURRENT pointer may be corrupted.
                # Let the snapshot loader attempt recovery.
                current_generation_id = None
                pointer_read_failed = True

            else:
                pointer_read_failed = False

            with _IN_MEMORY_STATE_LOCK:
                current_store = vector_store
                loaded_id = loaded_generation_id

            # Fast path: reuse the existing store if its
            # generation is already the active generation.
            if (
                not pointer_read_failed
                and current_generation_id == loaded_id
            ):
                return current_store

            # A new generation is available, or recovery is needed.
            latest_store, latest_generation_id = (
                load_current_generation_snapshot()
            )

            # Publish the store and generation ID together.
            with _IN_MEMORY_STATE_LOCK:
                vector_store = latest_store
                loaded_generation_id = latest_generation_id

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
        # Synchronize the in-memory state atomically.
        with _IN_MEMORY_STATE_LOCK:
            vector_store = latest_store
            loaded_generation_id = generation_id


def rollback_vector_store(generation_id: str | None):
    """
    Roll back the active persisted generation and synchronize this
    worker's in-memory vector store snapshot.
    """
    global vector_store, loaded_generation_id

    with generation_write_lock():
        rollback_to_generation(generation_id)

        if generation_id is None:
            restored_store, restored_id = None, None
        else:
            restored_store, restored_id = load_current_generation_snapshot()

        with _IN_MEMORY_STATE_LOCK:
            vector_store = restored_store
            loaded_generation_id = restored_id
